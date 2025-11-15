import cv2
import mediapipe as mp
import time
import math

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_hip_y = None
fall_detected = False
fall_time = 0

# Thresholds
vertical_speed_threshold = 0.15      # sudden drop
body_angle_threshold = 50            # degree (horizontal = fall)
lying_threshold = 0.75               # hip near bottom

def calculate_angle(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    ab = (ax-bx, ay-by)
    cb = (cx-bx, cy-by)
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    mag1 = math.sqrt(ab[0]**2 + ab[1]**2)
    mag2 = math.sqrt(cb[0]**2 + cb[1]**2)
    if mag1*mag2 == 0:
        return 0
    return math.degrees(math.acos(dot/(mag1*mag2)))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        # HIP, SHOULDER, KNEE
        hip = (lm[mp_pose.PoseLandmark.LEFT_HIP].x,
               lm[mp_pose.PoseLandmark.LEFT_HIP].y)

        shoulder = (lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                    lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y)

        knee = (lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
                lm[mp_pose.PoseLandmark.LEFT_KNEE].y)

        # Calculate body angle
        body_angle = calculate_angle(shoulder, hip, knee)

        # Calculate vertical speed
        if prev_hip_y is not None:
            vertical_speed = hip[1] - prev_hip_y
        else:
            vertical_speed = 0

        prev_hip_y = hip[1]

        # Fall detection logic
        sudden_drop = vertical_speed > vertical_speed_threshold
        horizontal_body = body_angle < body_angle_threshold
        lying_position = hip[1] > lying_threshold

        if sudden_drop and horizontal_body:
            fall_detected = True
            fall_time = time.time()

        if fall_detected and lying_position:
            status = "FALL DETECTED"
        else:
            status = "Safe"

    else:
        status = "No Person"

    # Drawing
    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255) if status == "FALL DETECTED" else (0, 255, 0), 3)

    cv2.imshow("Fall Detection (No Dataset)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
