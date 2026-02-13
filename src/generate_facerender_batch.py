# src/generate_facerender_batch.py
# Batch data generation for face rendering pipeline

import os
import torch
import numpy as np
from PIL import Image


def get_facerender_data(
    coeff_path,
    crop_pic_path,
    first_coeff_path,
    batch_size,
    input_yaw=None,
    input_pitch=None,
    input_roll=None,
    expression_scale=1.0,
    still_mode=False,
    preprocess='crop',
    size=256,
):
    """
    Prepare batch data for the face rendering model.

    Args:
        coeff_path: Path to predicted 3DMM coefficients (.npy)
        crop_pic_path: Path to cropped source face image
        first_coeff_path: Path to reference frame coefficients
        batch_size: Batch size for rendering
        input_yaw/pitch/roll: Optional manual head pose overrides
        expression_scale: Scale factor for facial expressions
        still_mode: If True, minimize head movement
        preprocess: Preprocessing mode (crop, full, etc.)
        size: Output image size

    Returns:
        batch: Dictionary containing rendering data
    """
    # Load predicted coefficients
    coeffs = np.load(coeff_path)
    if len(coeffs.shape) == 3:
        coeffs = coeffs[0]  # Remove batch dimension

    # Load reference coefficients
    first_coeffs = np.load(first_coeff_path)

    # Load source image
    source_image = Image.open(crop_pic_path).convert('RGB')
    source_image = source_image.resize((size, size))
    source_np = np.array(source_image).astype(np.float32) / 255.0
    # Convert HWC to CHW format
    source_tensor = torch.from_numpy(source_np).permute(2, 0, 1).unsqueeze(0)

    num_frames = coeffs.shape[0]

    # Apply manual pose overrides if provided
    if input_yaw is not None:
        for i, yaw in enumerate(input_yaw):
            if i < num_frames:
                coeffs[i, 224] = np.radians(yaw)

    if input_pitch is not None:
        for i, pitch in enumerate(input_pitch):
            if i < num_frames:
                coeffs[i, 225] = np.radians(pitch)

    if input_roll is not None:
        for i, roll in enumerate(input_roll):
            if i < num_frames:
                coeffs[i, 226] = np.radians(roll)

    # Apply still mode - reduce pose variation
    if still_mode:
        ref_pose = first_coeffs[224:227]
        coeffs[:, 224:227] = ref_pose

    # Scale expressions
    if expression_scale != 1.0:
        ref_exp = first_coeffs[80:144]
        exp_diff = coeffs[:, 80:144] - ref_exp
        coeffs[:, 80:144] = ref_exp + exp_diff * expression_scale

    # Convert to tensors
    coeffs_tensor = torch.from_numpy(coeffs).float()
    first_coeffs_tensor = torch.from_numpy(first_coeffs).float()

    # Build batch dictionary
    batch = {
        'source_image': source_tensor,
        'coeffs': coeffs_tensor,
        'first_coeffs': first_coeffs_tensor,
        'num_frames': num_frames,
        'batch_size': batch_size,
        'size': size,
        'preprocess': preprocess,
        'crop_pic_path': crop_pic_path,
    }

    return batch
