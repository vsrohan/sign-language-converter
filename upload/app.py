import cv2
import mediapipe as mp
import pyttsx3
from collections import deque

# ---------------- VOICE SETUP ----------------
engine = pyttsx3.init()
engine.setProperty("rate", 150)

last_spoken = ""
gesture_buffer = deque(maxlen=15)  # stability check

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------------- SIMPLE RULE-BASED GESTURES ----------------
def detect_gesture(landmarks):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb
    fingers.append(landmarks[4].x < landmarks[3].x)

    # Other fingers
    for tip in tips[1:]:
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)

    count = fingers.count(True)

    if count == 5:
        return "HELLO"
    elif count == 0:
        return "STOP"
    elif count == 1:
        return "YES"
    else:
        return "UNKNOWN"

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    gesture = "NONE"

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        gesture = detect_gesture(hand.landmark)

    # ---------------- STABILITY CHECK ----------------
    gesture_buffer.append(gesture)

    if gesture_buffer.count(gesture) > 12 and gesture != last_spoken and gesture != "UNKNOWN":
        engine.say(gesture)
        engine.runAndWait()
        last_spoken = gesture

    # ---------------- DISPLAY ----------------
    cv2.putText(frame, f"Gesture: {gesture}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()












