# # models/train_model.py
# import os
# import numpy as np
# import joblib
# from config import *
# from utils.image_utils import load_images_from_folder
# from utils.helpers import encode_labels
# from preprocessing.feature_extraction import extract_hog_features
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score

# X, y = [], []

# for category in os.listdir(DATASET_PATH):
#     imgs, lbls = load_images_from_folder(os.path.join(DATASET_PATH, category), category, IMAGE_SIZE)
#     X.extend(imgs)
#     y.extend(lbls)

# X = np.array(X) / 255.0
# X_encoded, le = encode_labels(y)
# features = extract_hog_features(X)

# X_train, X_test, y_train, y_test = train_test_split(features, X_encoded, test_size=0.2)

# model = SVC()
# model.fit(X_train, y_train)
# print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# joblib.dump(model, MODEL_SAVE_PATH)
# joblib.dump(le, LABEL_ENCODER_PATH)

# models/train_model.py
import os
import numpy as np
import joblib
from config import *
from utils.image_utils import load_images_from_folder
from utils.helpers import encode_labels
from preprocessing.feature_extraction import extract_hog_features
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load Data
X, y = [], []
for category in os.listdir(DATASET_PATH):
    imgs, lbls = load_images_from_folder(os.path.join(DATASET_PATH, category), category, IMAGE_SIZE)
    X.extend(imgs)
    y.extend(lbls)

X = np.array(X) / 255.0
X_encoded, label_encoder = encode_labels(y)
features = extract_hog_features(X)

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(features, X_encoded, test_size=0.2, random_state=42)

# 3. Define Models
models = {
    "SVM": SVC(probability=True),
    "RandomForest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier()
}

# 4. Train and Evaluate Models
best_accuracy = 0
best_model = None
best_model_name = ""

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model
        best_model_name = name

# 5. Save Best Model
print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
joblib.dump(best_model, MODEL_SAVE_PATH)
joblib.dump(label_encoder, LABEL_ENCODER_PATH)
print("\nModel and Label Encoder saved successfully!")
