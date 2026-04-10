import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque
import winsound  # Standard on Windows for alert sounds

# ---------------- INIT ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)

# Landmarks for Eyes and Iris
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Thresholds
BLINK_EAR = 0.23        # Eye Aspect Ratio threshold
DROWSY_TIME = 1.2       # Seconds eyes closed for Drowsy
SLEEP_TIME = 2.5        # Seconds eyes closed for Sleeping
FATIGUE_BLINK_RATE = 25 # Blinks per minute for Tired status
TIRED_RECOVERY_TIME = 5 # Seconds to stay "Normal" before resetting Tired status

# Variables
blink_times = deque()
eye_closed_start = None
tired_start = None
gaze_x = deque(maxlen=20)
gaze_y = deque(maxlen=20)

def eye_aspect_ratio(eye):
    # Vertical distances
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    # Horizontal distance
    C = math.dist(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1) # Mirror view
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    
    current_status = "NORMAL"
    now = time.time()

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0]

        # Get coordinates
        left_eye_pts = np.array([(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) for i in LEFT_EYE])
        right_eye_pts = np.array([(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) for i in RIGHT_EYE])
        left_iris_pts = np.array([(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) for i in LEFT_IRIS])
        right_iris_pts = np.array([(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) for i in RIGHT_IRIS])

        # Calculate EAR
        ear = (eye_aspect_ratio(left_eye_pts) + eye_aspect_ratio(right_eye_pts)) / 2.0

        # 1. Check Eye Closure (Priority 1)
        if ear < BLINK_EAR:
            if eye_closed_start is None:
                eye_closed_start = now
            else:
                closed_duration = now - eye_closed_start
                if closed_duration > SLEEP_TIME:
                    current_status = "SLEEPING"
                    winsound.Beep(1000, 200) # Frequency, Duration
                elif closed_duration > DROWSY_TIME:
                    current_status = "DROWSY"
        else:
            if eye_closed_start is not None:
                # If eyes were closed briefly, count as a blink
                if (now - eye_closed_start) < 0.4:
                    blink_times.append(now)
            eye_closed_start = None

        # 2. Calculate Blink Rate (per minute)
        while blink_times and now - blink_times[0] > 60:
            blink_times.popleft()
        blink_rate = len(blink_times)

        # 3. Tired/Fatigue Logic (Priority 2)
        if blink_rate > FATIGUE_BLINK_RATE:
            if tired_start is None:
                tired_start = now
            elif now - tired_start > 3:
                current_status = "TIRED"
        else:
            # Only reset Tired status if blink rate stays low for recovery period
            if tired_start is not None and (now - tired_start) > TIRED_RECOVERY_TIME:
                tired_start = None

        # 4. Gaze/Attention Logic (Priority 3)
        gaze_center = (np.mean(left_iris_pts, axis=0) + np.mean(right_iris_pts, axis=0)) / 2
        gaze_x.append(gaze_center[0])
        gaze_y.append(gaze_center[1])
        gaze_variance = np.var(gaze_x) + np.var(gaze_y)

        if current_status == "NORMAL" and gaze_variance > 180:
            current_status = "NOT CONCENTRATED"

        # ---------------- DRAW UI ----------------
        # Background Header
        cv2.rectangle(frame, (0, 0), (w, 100), (50, 50, 50), -1)
        
        # Define Color based on status
        color = (0, 255, 0) # Green for Normal
        if current_status in ["DROWSY", "TIRED"]: color = (0, 255, 255) # Yellow
        if current_status in ["SLEEPING", "NOT CONCENTRATED"]: color = (0, 0, 255) # Red

        cv2.putText(frame, f"STATUS: {current_status}", (20, 40), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
        cv2.putText(frame, f"Blinks/Min: {blink_rate}", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(frame, f"EAR: {round(ear, 2)}", (w-150, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(frame, f"Gaze Var: {int(gaze_variance)}", (w-150, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    cv2.imshow("B.Tech Real-Time Attention System", frame)
    
    if cv2.waitKey(1) & 0xFF == 27: # Press 'ESC' to quit
        break

cap.release()
cv2.destroyAllWindows()

