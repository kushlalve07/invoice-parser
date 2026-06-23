import cv2
import numpy as np
from PIL import Image

def preprocess_image(image_path: str, save_path: str = None) -> str:
    """
    Enhances image quality for better OCR.
    Returns path to the preprocessed image.
    """
    img = cv2.imread(image_path)
    
    # Step 1: Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Step 2: Increase contrast using CLAHE
    # (handles uneven lighting — common in phone photos of invoices)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Step 3: Denoise
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
    
    # Step 4: Adaptive threshold
    # (handles light coloured text, shadows, faded receipts)
    thresh = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Save preprocessed image
    save_path = save_path or image_path.replace(".", "_preprocessed.")
    cv2.imwrite(save_path, thresh)
    
    return save_path


def get_image_quality_score(image_path: str) -> float:
    """
    Returns a 0-1 score of image quality.
    Uses Laplacian variance — low variance = blurry image.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    variance = cv2.Laplacian(img, cv2.CV_64F).var()
    
    # Normalize — variance > 500 is generally sharp enough
    score = min(variance / 500.0, 1.0)
    return round(score, 2)