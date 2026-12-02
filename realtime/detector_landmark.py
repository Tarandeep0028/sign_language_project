
import cv2
import mediapipe as mp
import numpy as np
import joblib

# Config
MODEL_PATH = 'models/saved_models/landmark_model.pkl'
ENCODER_PATH = 'models/saved_models/label_encoder_landmark.pkl'

IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.65

# Load model and encoder
model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    roi = frame[100:100+IMAGE_SIZE, 100:100+IMAGE_SIZE].copy()

    image_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    letter = ""
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

            if landmarks:
                proba = model.predict_proba([landmarks])[0]
                max_prob = np.max(proba)
                if max_prob > CONFIDENCE_THRESHOLD:
                    idx = np.argmax(proba)
                    letter = label_encoder.inverse_transform([idx])[0]

    # Draw ROI and Prediction
    cv2.rectangle(frame, (100, 100), (100+IMAGE_SIZE, 100+IMAGE_SIZE), (0, 255, 0), 2)
    if letter:
        cv2.putText(frame, letter, (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 2)

    cv2.imshow("Sign Language Detector - Landmarks", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

hands.close()
cap.release()
cv2.destroyAllWindows()
