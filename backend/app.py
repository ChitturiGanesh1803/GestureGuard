import csv
import io
import os
import secrets
import sqlite3
import threading
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import cv2
import mediapipe as mp
import pyautogui
from flask import Flask, Response, jsonify, redirect, render_template, request, session, send_file, url_for, stream_with_context
from werkzeug.security import check_password_hash, generate_password_hash

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
DB_PATH = ROOT / "gestureguard.db"

app = Flask(__name__, template_folder=str(FRONTEND))
app.secret_key = os.environ.get("GESTUREGUARD_SECRET") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
ADMIN_USERNAME = os.environ.get("GESTUREGUARD_ADMIN_USER", "siteadmin")
ADMIN_PASSWORD = os.environ.get("GESTUREGUARD_ADMIN_PASSWORD", "Set-A-Strong-Admin-Password-2026!")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01
SCREEN_W, SCREEN_H = pyautogui.size()

GESTURES = [
    {"key": "OPEN_PALM", "label": "Open palm", "hint": "Show all five fingers"},
    {"key": "FIST", "label": "Closed fist", "hint": "Curl your fingers into a fist"},
    {"key": "PEACE", "label": "Peace sign", "hint": "Raise index and middle fingers"},
    {"key": "THUMB", "label": "Thumbs up", "hint": "Raise your thumb"},
]
AUTH_HOLD_SECONDS = 0.65
state_lock = threading.Lock()
state = {
    "phase": "logged_out", "message": "Log in to begin.", "running": False,
    "camera_ok": False, "authenticated": False, "auth_sequence": [],
    "auth_step": 0, "last_gesture": "None", "error": "", "mouse_paused": False, "scroll_delta": 0,
}
latest_jpeg = None
stop_event = threading.Event()
camera_thread = None


def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db_connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            event TEXT NOT NULL,
            detail TEXT,
            created_at TEXT NOT NULL
        )""")
        # A convenience first-run account; change its password after first login.
        row = db.execute("SELECT id FROM users WHERE username = ?", ("admin",)).fetchone()
        if row is None:
            now = utc_now()
            db.execute("INSERT INTO users(username,password_hash,created_at,updated_at) VALUES(?,?,?,?)",
                       ("admin", generate_password_hash("ChangeMe123!"), now, now))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_event(username, event, detail=""):
    try:
        with db_connect() as db:
            db.execute("INSERT INTO audit_log(username,event,detail,created_at) VALUES(?,?,?,?)",
                       (username, event, detail[:500], utc_now()))
    except sqlite3.Error:
        pass


def current_user():
    return session.get("username")


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not current_user():
            if request.path.startswith("/api/"):
                return jsonify(ok=False, message="Please log in first."), 401
            return redirect(url_for("index"))
        return fn(*args, **kwargs)
    return wrapper


def get_state():
    with state_lock:
        result = dict(state)
    result["expected_gesture"] = (
        result["auth_sequence"][result["auth_step"]]
        if result["auth_step"] < len(result["auth_sequence"]) else None
    )
    result["auth_sequence_labels"] = [gesture_label(g) for g in result["auth_sequence"]]
    result["expected_label"] = gesture_label(result["expected_gesture"]) if result["expected_gesture"] else None
    return result


def update_state(**kwargs):
    with state_lock:
        state.update(kwargs)


def gesture_label(key):
    return next((g["label"] for g in GESTURES if g["key"] == key), key or "None")


def detect_gesture(hand):
    lm = hand.landmark
    # Finger extension heuristic for a palm facing the camera.
    index = lm[8].y < lm[6].y
    middle = lm[12].y < lm[10].y
    ring = lm[16].y < lm[14].y
    pinky = lm[20].y < lm[18].y
    thumb = abs(lm[4].x - lm[2].x) > 0.065
    if index and middle and ring and pinky:
        return "OPEN_PALM"
    if not any((index, middle, ring, pinky)):
        return "FIST"
    if index and middle and not ring and not pinky:
        return "PEACE"
    if thumb and not any((index, middle, ring, pinky)):
        return "THUMB"
    # Pinch is for clicking in mouse mode.
    pinch = ((lm[4].x-lm[8].x)**2 + (lm[4].y-lm[8].y)**2) ** 0.5
    if pinch < 0.045:
        return "PINCH"
    return "OTHER"


def camera_worker(username):
    global latest_jpeg
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cap.isOpened():
        update_state(phase="error", running=False, camera_ok=False,
                     error="Could not open webcam. Check camera permissions and close other apps using it.",
                     message="Webcam could not be opened.")
        log_event(username, "WEBCAM_ERROR", "Could not open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    tracker = mp_hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0,
                             min_detection_confidence=0.65, min_tracking_confidence=0.60)
    last_accepted = 0.0
    last_click = 0.0
    smooth_x = smooth_y = None
    previous_scroll_y = None
    paused = False
    update_state(camera_ok=True, running=True)
    log_event(username, "CAMERA_STARTED", "Embedded webcam stream started")
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.04)
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = tracker.process(rgb)
            rgb.flags.writeable = True
            s = get_state()
            gesture = "None"
            if result.multi_hand_landmarks:
                hand = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                gesture = detect_gesture(hand)
                update_state(last_gesture=gesture)
                now = time.time()
                if s["phase"] == "hand_auth":
                    expected = s["expected_gesture"]
                    if gesture == expected and now - last_accepted >= AUTH_HOLD_SECONDS:
                        last_accepted = now
                        new_step = s["auth_step"] + 1
                        if new_step >= len(s["auth_sequence"]):
                            update_state(authenticated=True, phase="mouse", auth_step=new_step,
                                         message="Hand verification successful. Use your hand to control the cursor.")
                            log_event(username, "HAND_AUTH_SUCCESS", "Random gesture challenge passed")
                        else:
                            update_state(auth_step=new_step,
                                         message=f"Correct. Next gesture: {gesture_label(s['auth_sequence'][new_step])}.")
                    elif gesture != expected:
                        update_state(message=f"Please show: {gesture_label(expected)}")
                elif s["phase"] == "mouse" and s["authenticated"]:
                    if gesture == "FIST":
                        paused = True
                        previous_scroll_y = None
                    elif gesture == "OPEN_PALM":
                        paused = False
                        previous_scroll_y = None
                    update_state(mouse_paused=paused)
                    if not paused:
                        # Peace sign is the dedicated scroll mode. Move the two raised
                        # fingers vertically: upward hand movement scrolls up, downward
                        # movement scrolls down. Keep the cursor still while scrolling.
                        if gesture == "PEACE":
                            scroll_y = hand.landmark[9].y
                            scroll_delta_px = 0
                            if previous_scroll_y is not None:
                                delta = previous_scroll_y - scroll_y
                                # Higher sensitivity with a small dead zone prevents jitter
                                # while making intentional vertical hand movement responsive.
                                if abs(delta) >= 0.004:
                                    scroll_delta_px = int(max(-34, min(34, delta * 1500)))
                                    if scroll_delta_px == 0:
                                        scroll_delta_px = 1 if delta > 0 else -1
                                    # Keep desktop scrolling for other applications too.
                                    try:
                                        pyautogui.scroll(max(-12, min(12, int(delta * 500))))
                                    except Exception:
                                        pass
                            update_state(scroll_delta=scroll_delta_px)
                            previous_scroll_y = scroll_y
                        else:
                            previous_scroll_y = None
                            update_state(scroll_delta=0)
                            tip = hand.landmark[8]
                            tx = int(max(0, min(1, (tip.x - 0.08) / 0.84)) * SCREEN_W)
                            ty = int(max(0, min(1, (tip.y - 0.08) / 0.84)) * SCREEN_H)
                            smooth_x = tx if smooth_x is None else int(0.30*tx + 0.70*smooth_x)
                            smooth_y = ty if smooth_y is None else int(0.30*ty + 0.70*smooth_y)
                            try:
                                pyautogui.moveTo(smooth_x, smooth_y, duration=0)
                            except pyautogui.FailSafeException:
                                paused = True
                                update_state(mouse_paused=True, message="Safety pause triggered. Move hand away from screen corner.")
                            # Pinch-to-click with debounce
                            if gesture == "PINCH" and now - last_click > 0.8:
                                pyautogui.click()
                                last_click = now
            else:
                update_state(last_gesture="None", scroll_delta=0)
                smooth_x = smooth_y = None
                previous_scroll_y = None

            s = get_state()
            cv2.rectangle(frame, (8, 8), (632, 72), (250, 252, 255), -1)
            cv2.putText(frame, "GestureGuard | " + s["phase"].upper(), (20, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (45, 70, 95), 2, cv2.LINE_AA)
            cv2.putText(frame, s["message"][:72], (20, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (45, 70, 95), 1, cv2.LINE_AA)
            ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok:
                with state_lock:
                    latest_jpeg = jpg.tobytes()
    except Exception as exc:
        update_state(phase="error", running=False, error=str(exc), message="Camera processing failed.")
        log_event(username, "RUNTIME_ERROR", str(exc))
    finally:
        cap.release()
        tracker.close()
        with state_lock:
            state["camera_ok"] = False
            state["running"] = False
            latest_jpeg = None


def stop_camera():
    stop_event.set()
    update_state(running=False, camera_ok=False, authenticated=False, phase="stopped",
                 mouse_paused=True, message="Camera stopped. Start again to get a new random hand challenge.")
    try:
        pyautogui.mouseUp()
    except Exception:
        pass


@app.get("/")
def index():
    return render_template("index.html", username=current_user())


@app.get("/api/status")
@login_required
def api_status():
    s = get_state()
    s["username"] = current_user()
    return jsonify(s)


@app.post("/api/login")
def api_login():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    with db_connect() as db:
        user = db.execute("SELECT username,password_hash FROM users WHERE username=?", (username,)).fetchone()
    if not user or not check_password_hash(user["password_hash"], password):
        log_event(username or None, "LOGIN_FAILED", "Invalid username or password")
        return jsonify(ok=False, message="Incorrect username or password."), 401
    session.clear()
    session["username"] = user["username"]
    sequence = [g["key"] for g in secrets.SystemRandom().sample(GESTURES[:3], k=3)]
    # Shuffle all three supported verification gestures for a fresh order each login attempt.
    update_state(phase="logged_in", authenticated=False, auth_sequence=sequence, auth_step=0,
                 message="Login successful. Start the webcam and follow your random gesture challenge.",
                 last_gesture="None", error="", mouse_paused=False)
    log_event(username, "LOGIN_SUCCESS", "Website login succeeded; new random hand challenge created")
    return jsonify(ok=True, message="Login successful. A new random hand challenge is ready.",
                   challenge=[{"label": gesture_label(g), "hint": next(x["hint"] for x in GESTURES if x["key"] == g)} for g in sequence])


@app.post("/api/start")
@login_required
def api_start():
    if get_state()["running"]:
        return jsonify(ok=True, message="Webcam is already running.")
    s = get_state()
    if not s["auth_sequence"]:
        sequence = [g["key"] for g in secrets.SystemRandom().sample(GESTURES[:3], k=3)]
        update_state(auth_sequence=sequence, auth_step=0)
    stop_event.clear()
    update_state(phase="hand_auth", authenticated=False, auth_step=0, error="",
                 message=f"Show {gesture_label(get_state()['auth_sequence'][0])} to begin.", running=True)
    global camera_thread
    camera_thread = threading.Thread(target=camera_worker, args=(current_user(),), daemon=True)
    camera_thread.start()
    return jsonify(ok=True, message="Webcam started inside the dashboard.")


@app.post("/api/stop")
@login_required
def api_stop():
    log_event(current_user(), "CAMERA_STOPPED", "User stopped camera")
    stop_camera()
    return jsonify(ok=True, message="Camera stopped.")


@app.post("/api/logout")
@login_required
def api_logout():
    username = current_user()
    stop_camera()
    log_event(username, "LOGOUT", "User logged out")
    session.clear()
    update_state(phase="logged_out", auth_sequence=[], auth_step=0, message="Log in to begin.")
    return jsonify(ok=True, message="Logged out.")


@app.post("/api/change-password")
@login_required
def change_password():
    data = request.get_json(silent=True) or {}
    old = str(data.get("current_password", ""))
    new = str(data.get("new_password", ""))
    if len(new) < 10:
        return jsonify(ok=False, message="New password must contain at least 10 characters."), 400
    username = current_user()
    with db_connect() as db:
        row = db.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
        if not row or not check_password_hash(row["password_hash"], old):
            return jsonify(ok=False, message="Current password is incorrect."), 400
        db.execute("UPDATE users SET password_hash=?,updated_at=? WHERE username=?",
                   (generate_password_hash(new), utc_now(), username))
    log_event(username, "PASSWORD_CHANGED", "User changed password")
    return jsonify(ok=True, message="Password changed successfully.")


@app.get("/mouse")
@login_required
def mouse_page():
    s = get_state()
    if s["phase"] != "mouse" or not s["authenticated"]:
        return redirect(url_for("index"))
    return render_template("mouse.html", username=current_user())


@app.get("/admin")
def admin_page():
    return render_template("admin.html")


@app.post("/api/admin/login")
def admin_login():
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", ""))
    password = str(data.get("password", ""))
    if not secrets.compare_digest(username, ADMIN_USERNAME) or not secrets.compare_digest(password, ADMIN_PASSWORD):
        log_event("ADMIN", "ADMIN_LOGIN_FAILED", "Invalid admin credentials")
        return jsonify(ok=False, message="Invalid admin username or password."), 401
    session["admin_authenticated"] = True
    log_event("ADMIN", "ADMIN_LOGIN_SUCCESS", "Administrator signed in")
    return jsonify(ok=True, message="Admin sign-in successful.")


def admin_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("admin_authenticated"):
            return jsonify(ok=False, message="Admin sign-in required."), 401
        return fn(*args, **kwargs)
    return wrapper


@app.post("/api/admin/logout")
def admin_logout():
    if session.get("admin_authenticated"):
        log_event("ADMIN", "ADMIN_LOGOUT", "Administrator signed out")
    session.pop("admin_authenticated", None)
    return jsonify(ok=True)


@app.get("/api/admin/summary")
@admin_required
def admin_summary():
    with db_connect() as db:
        users = db.execute("SELECT username,created_at,updated_at FROM users ORDER BY created_at DESC").fetchall()
        events = db.execute("SELECT username,event,detail,created_at FROM audit_log ORDER BY id DESC LIMIT 500").fetchall()
        counts = db.execute("SELECT event,COUNT(*) AS total FROM audit_log GROUP BY event ORDER BY total DESC").fetchall()
    return jsonify(ok=True,
        users=[dict(r) for r in users],
        events=[dict(r) for r in events],
        counts=[dict(r) for r in counts])


@app.get("/api/admin/report.csv")
@admin_required
def admin_report_csv():
    with db_connect() as db:
        rows = db.execute("""SELECT a.created_at,a.username,a.event,a.detail
                             FROM audit_log a ORDER BY a.id DESC""").fetchall()
        users = db.execute("SELECT username,created_at,updated_at FROM users ORDER BY username").fetchall()
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Record type", "Timestamp (UTC)", "Username", "Event", "Details", "Account created", "Account updated"])
    for user in users:
        writer.writerow(["USER_ACCOUNT", "", user["username"], "REGISTERED_USER", "Registered user account", user["created_at"], user["updated_at"]])
    for row in rows:
        writer.writerow(["ACTIVITY", row["created_at"], row["username"], row["event"], row["detail"], "", ""])
    payload = io.BytesIO(out.getvalue().encode("utf-8-sig"))
    payload.seek(0)
    return send_file(payload, mimetype="text/csv", as_attachment=True,
                     download_name="gestureguard_aggregate_activity_report.csv")


@app.get("/video_feed")
@login_required
def video_feed():
    # Capture authorization during the request; the generator may run after
    # the original view function has returned.
    def generate():
        while not stop_event.is_set():
            with state_lock:
                frame = latest_jpeg
            if frame is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\\r\\n"
                    b"Cache-Control: no-cache\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
            else:
                time.sleep(0.05)

    return Response(
        stream_with_context(generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate",
                 "Pragma": "no-cache", "X-Accel-Buffering": "no"},
    )


init_db()

if __name__ == "__main__":
    print("GestureGuard: http://127.0.0.1:5000")
    print("Demo user login: admin / ChangeMe123! (change it after signing in).")
    print("Separate admin page: http://127.0.0.1:5000/admin")
    print("Admin username: " + ADMIN_USERNAME)
    print("Set GESTUREGUARD_ADMIN_PASSWORD in your terminal environment to change the admin password.")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
