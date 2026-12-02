# # realtime/detector.py
# import cv2
# import joblib
# import numpy as np
# from config import *
# from preprocessing.feature_extraction import extract_hog_features

# model = joblib.load(MODEL_SAVE_PATH)
# label_encoder = joblib.load(LABEL_ENCODER_PATH)

# cap = cv2.VideoCapture(0)
# while True:
#     ret, frame = cap.read()
#     # roi = frame[100:300, 100:300]
#     roi = frame[50:350, 50:350]
#     gray = cv2.cvtColor(cv2.resize(roi, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2GRAY)
#     gray = gray / 255.0

#     feature = extract_hog_features([gray])[0]
#     prediction = model.predict([feature])[0]
#     label = label_encoder.inverse_transform([prediction])[0]

#     cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)
#     cv2.putText(frame, label, (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 2)
#     cv2.imshow("Sign Language Detector", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
# cap.release()
# cv2.destroyAllWindows()
# realtime/detector.py
import cv2
import joblib
import numpy as np
from config import *
from preprocessing.feature_extraction import extract_hog_features

def main():
    # Load model and label encoder
    model = joblib.load(MODEL_SAVE_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Define Region of Interest (ROI)
        roi = frame[80:320, 80:320]  # instead of 100:100+224

        gray = cv2.cvtColor(cv2.resize(roi, (IMAGE_SIZE, IMAGE_SIZE)), cv2.COLOR_BGR2GRAY)
        gray = gray / 255.0

        # Extract features
        hog_feat = extract_hog_features([gray])[0]

        # Predict with probabilities
        proba = model.predict_proba([hog_feat])[0]
        max_prob = max(proba)
        predicted_class = np.argmax(proba)

        if max_prob > 0.8:  # Set confidence threshold here
            letter = label_encoder.inverse_transform([predicted_class])[0]
        else:
            letter = ""  # No confident prediction

        # Draw ROI box
        cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)

        # Show prediction if available
        if letter != "":
            cv2.putText(frame, letter, (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 2)

        cv2.imshow("Sign Language Detector", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
