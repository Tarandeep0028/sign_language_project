
import cv2
import os
import numpy as np
from tqdm import tqdm

def augment_image(image):
    rows, cols = image.shape[:2]
    aug_images = []

    # Flip
    aug_images.append(cv2.flip(image, 1))

    # Rotate +10
    M1 = cv2.getRotationMatrix2D((cols/2, rows/2), 10, 1)
    aug_images.append(cv2.warpAffine(image, M1, (cols, rows)))

    # Rotate -10
    M2 = cv2.getRotationMatrix2D((cols/2, rows/2), -10, 1)
    aug_images.append(cv2.warpAffine(image, M2, (cols, rows)))

    # Brightness Increase
    bright = cv2.convertScaleAbs(image, alpha=1.2, beta=30)
    aug_images.append(bright)

    # Brightness Decrease
    dark = cv2.convertScaleAbs(image, alpha=0.8, beta=-30)
    aug_images.append(dark)

    return aug_images

def augment_folder(folder_path):
    images = [img for img in os.listdir(folder_path) if img.endswith(('.jpg', '.png'))]
    start_idx = len(images)
    
    for i, filename in enumerate(tqdm(images, desc=f"Augmenting {os.path.basename(folder_path)}")):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        aug_images = augment_image(img)

        for j, aug in enumerate(aug_images):
            save_name = f"aug_{i}_{j}.jpg"
            save_path = os.path.join(folder_path, save_name)
            cv2.imwrite(save_path, aug)

def run_augmentation(dataset_path):
    for subfolder in os.listdir(dataset_path):
        subfolder_path = os.path.join(dataset_path, subfolder)
        if os.path.isdir(subfolder_path):
            augment_folder(subfolder_path)

if __name__ == "__main__":
    dataset_dir = "gptkeleya"  # Change this if your folder name is different
    run_augmentation(dataset_dir)
    print("\n✅ Augmentation completed!")
