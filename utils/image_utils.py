# utils/image_utils.py
import cv2
import os
import numpy as np

def load_images_from_folder(folder_path, label, img_size):
    images = []
    labels = []
    for img_name in os.listdir(folder_path)[:500]:  # Limit for speed
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(img)
            labels.append(label)
    return images, labels
