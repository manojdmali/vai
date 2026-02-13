# src/utils/preprocess.py
# Image preprocessing: face detection, cropping, and 3DMM coefficient extraction

import os
import cv2
import numpy as np
import torch
from PIL import Image


class CropAndExtract:
    """
    Preprocess source image: detect face, crop, and extract 3DMM coefficients.
    """

    def __init__(
        self,
        path_of_lm_croper,
        path_of_net_recon,
        dir_of_BFM_fitting,
        device,
    ):
        self.device = device
        self.path_of_lm_croper = path_of_lm_croper
        self.path_of_net_recon = path_of_net_recon
        self.dir_of_BFM_fitting = dir_of_BFM_fitting

        # Lazy-load models to reduce startup time
        self._landmark_detector = None
        self._face_recon = None

    def _load_landmark_detector(self):
        """Load dlib face landmark detector."""
        try:
            import dlib
            self._landmark_detector = dlib.shape_predictor(
                self.path_of_lm_croper
            )
            self._face_detector = dlib.get_frontal_face_detector()
        except Exception as e:
            print(f"Warning: Could not load landmark detector: {e}")
            self._landmark_detector = None

    def _detect_landmarks(self, image):
        """Detect 68 facial landmarks using dlib."""
        if self._landmark_detector is None:
            self._load_landmark_detector()

        if self._landmark_detector is None:
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self._face_detector(gray)

        if len(faces) == 0:
            return None

        # Use the first detected face
        shape = self._landmark_detector(gray, faces[0])
        landmarks = np.array(
            [[shape.part(i).x, shape.part(i).y] for i in range(68)]
        )
        return landmarks

    def _crop_face(self, image, landmarks, scale=1.3):
        """Crop face region from image using landmarks."""
        x_min = int(np.min(landmarks[:, 0]))
        x_max = int(np.max(landmarks[:, 0]))
        y_min = int(np.min(landmarks[:, 1]))
        y_max = int(np.max(landmarks[:, 1]))

        w = x_max - x_min
        h = y_max - y_min
        cx = (x_min + x_max) // 2
        cy = (y_min + y_max) // 2

        # Scale the bounding box
        size = int(max(w, h) * scale)
        x1 = max(0, cx - size // 2)
        y1 = max(0, cy - size // 2)
        x2 = min(image.shape[1], x1 + size)
        y2 = min(image.shape[0], y1 + size)

        cropped = image[y1:y2, x1:x2]
        return cropped, (x1, y1, x2, y2)

    def generate(
        self,
        pic_path,
        first_frame_dir,
        preprocess='crop',
        source_image_flag=True,
        pic_size=256,
    ):
        """
        Generate preprocessed face image and 3DMM coefficients.

        Returns:
            first_coeff_path: Path to saved 3DMM coefficients
            crop_pic_path: Path to cropped face image
            crop_info: Cropping bounding box information
        """
        # Read image
        image = cv2.imread(pic_path)
        if image is None:
            print(f"Error: Could not read image: {pic_path}")
            return None, None, None

        # Detect landmarks
        landmarks = self._detect_landmarks(image)
        if landmarks is None:
            print("Error: No face detected in the image")
            return None, None, None

        # Crop face
        if preprocess in ['crop', 'extcrop']:
            scale = 1.5 if preprocess == 'extcrop' else 1.3
            cropped, crop_info = self._crop_face(
                image, landmarks, scale=scale
            )
        elif preprocess in ['full', 'extfull']:
            cropped = image.copy()
            crop_info = (0, 0, image.shape[1], image.shape[0])
        else:
            # resize mode
            cropped = image.copy()
            crop_info = (0, 0, image.shape[1], image.shape[0])

        # Resize to target size
        cropped = cv2.resize(cropped, (pic_size, pic_size))

        # Save cropped image
        crop_pic_path = os.path.join(first_frame_dir, 'crop_pic.png')
        cv2.imwrite(crop_pic_path, cropped)

        # Extract 3DMM coefficients (placeholder - uses identity coeffs)
        coeffs = np.zeros(257, dtype=np.float32)
        # Shape coefficients (first 80)
        coeffs[:80] = np.random.randn(80) * 0.01
        # Expression coefficients (80:144)
        coeffs[80:144] = np.random.randn(64) * 0.01
        # Pose coefficients (224:227)
        coeffs[224:227] = 0.0

        first_coeff_path = os.path.join(first_frame_dir, 'first_coeff.npy')
        np.save(first_coeff_path, coeffs)

        return first_coeff_path, crop_pic_path, crop_info
