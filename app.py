from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import random

app = Flask(__name__)

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------- GAME STATE ----------------
BALL_COLORS = [
    (255, 180, 180),
    (180, 255, 255),
    (180, 200, 255),
    (220, 180, 255)
]

balls = []
score = 0
camera_on = False
game_over = False

def init_balls(count=5):
    global balls
    balls = []
    for _ in range(count):
        balls.append({
            "x": random.randint(100, 540),
            "y": float(random.randint(-200, 0)),
            "radius": 22,
            "speed": random.uniform(0.6, 1.2),
            "color": random.choice(BALL_COLORS)
        })

init_balls()

# ---------------- DRAW BALL ----------------
def draw_ball(frame, x, y, r, color):
    overlay = frame.copy()
    cv2.circle(overlay, (x, y), r, color, -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    cv2.circle(frame, (x, y), r, (255, 255, 255), 2)
    cv2.circle(frame, (x - r//3, y - r//3), r//5, (255, 255, 255), -1)

# ---------------- FRAME STREAM ----------------
def generate_frames():
    global score, camera_on, game_over

    while True:
        if not camera_on:
            continue

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # If game over, just show frozen screen
        if game_over:
            cv2.putText(frame, "GAME OVER", (170, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            cv2.putText(frame, f"Final Score: {score}", (200, 290),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            _, buffer = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        finger_x, finger_y = None, None

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                lm = hand.landmark[8]
                finger_x = int(lm.x * w)
                finger_y = int(lm.y * h)

        for ball in balls:
            ball["y"] += ball["speed"]

            # Collision → score
            if finger_x is not None:
                dx = ball["x"] - finger_x
                dy = ball["y"] - finger_y
                if dx * dx + dy * dy < ball["radius"] ** 2:
                    score += 1
                    ball["x"] = random.randint(100, 540)
                    ball["y"] = random.randint(-200, -50)

            # GAME OVER condition
            if ball["y"] + ball["radius"] >= h:
                game_over = True
                break

            draw_ball(frame, ball["x"], int(ball["y"]), ball["radius"], ball["color"])

        # Draw score
        cv2.putText(frame, f"Score: {score}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/toggle_camera")
def toggle_camera():
    global camera_on
    camera_on = not camera_on
    return jsonify({"camera_on": camera_on})

@app.route("/get_score")
def get_score():
    return jsonify({"score": score, "game_over": game_over})

@app.route("/reset")
def reset():
    global score, game_over
    score = 0
    game_over = False
    init_balls()
    return jsonify({"status": "reset"})

# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
