# preprocessing/feature_extraction.py
from skimage.feature import hog 

def extract_hog_features(image_list):
    features = []
    for img in image_list:
        feat = hog(img, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm='L2-Hys')
        features.append(feat)
    return features
