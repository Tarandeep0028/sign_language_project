🤟 Real-Time Sign Language Detection

A Python-based computer vision project that recognizes American Sign Language (ASL) hand gestures in real time using machine learning.

The project aims to bridge communication gaps by converting hand gestures into readable text through a webcam.

✨ Features

* Real-time hand gesture recognition
* Hand landmark detection using MediaPipe
* Gesture classification using SVM
* Live prediction through a webcam
* Image preprocessing and data augmentation
* Modular and organized Python code

🛠️ Tech Stack

* Python — Core programming language
* OpenCV — Real-time video processing
* MediaPipe — Hand landmark detection
* Scikit-learn — Machine learning and classification
* NumPy — Numerical operations
* SVM — Gesture classification algorithm

⚙️ How It Works

1. Captures live video through the webcam.
2. Detects hand landmarks using MediaPipe.
3. Extracts relevant features from the detected hand.
4. Classifies the gesture using a trained SVM model.
5. Displays the predicted sign on the screen.

## 🚀 Getting Started

### 1.Install the required dependencies:
```bash
pip install -r requirements.txt
```
### 2.Run the application:
```bash
python main.py
```
Make sure your webcam is connected and accessible.

📂 Project Components

* models/ — Trained machine learning models
* preprocessing/ — Data preprocessing and feature extraction
* realtime/ — Real-time gesture detection
* utils/ — Utility functions
* main.py — Application entry point
* config.py — Project configuration

📊 Dataset

The original training dataset is not included in this repository due to its large size. The trained models are included.

🔮 Future Improvements

* Support for more ASL gestures
* Improved prediction accuracy
* Sentence formation from detected gestures
* Text-to-speech integration

👨‍💻 Developer

Tarandeep Singh

Computer Science Engineering
Thapar Institute of Engineering & Technology

⸻

Making communication more accessible through computer vision and machine learning.
