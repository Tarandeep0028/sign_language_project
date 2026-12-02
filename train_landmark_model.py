
import os
import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Config
IMAGE_SIZE = 224
DATASET_PATH = 'gptkeleya'  # <-- your folder with A/B/C/Blank subfolders
MODEL_SAVE_PATH = 'models/saved_models/landmark_model.pkl'
LABEL_ENCODER_PATH = 'models/saved_models/label_encoder_landmark.pkl'

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_hand_landmarks(image, hands):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)
    if result.multi_hand_landmarks:
        landmarks = result.multi_hand_landmarks[0]
        coords = []
        for lm in landmarks.landmark:
            coords.extend([lm.x, lm.y])  # Use only x and y
        return coords
    return None

def load_dataset():
    X, y = [], []
    hands = mp_hands.Hands(static_image_mode=True)
    for label in os.listdir(DATASET_PATH):
        folder = os.path.join(DATASET_PATH, label)
        if not os.path.isdir(folder):
            continue
        print(f"Loading {label}...")
        for img_file in tqdm(os.listdir(folder)):
            if not img_file.lower().endswith(('.jpg', '.png')):
                continue
            path = os.path.join(folder, img_file)
            image = cv2.imread(path)
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
            landmarks = extract_hand_landmarks(image, hands)
            if landmarks:
                X.append(landmarks)
                y.append(label)
    hands.close()
    return np.array(X), np.array(y)

def train_model():
    X, y = load_dataset()
    print(f"Samples loaded: {len(X)}")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    model = SVC(kernel='rbf', probability=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    print("✅ Model and encoder saved.")

if __name__ == "__main__":
    train_model()
