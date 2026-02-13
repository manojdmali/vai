# src/face3d/extract_indic_3dmm.py
# Enhanced 3DMM extraction for Indian facial features

import torch
import torch.nn as nn
import numpy as np


class IndicFaceReconModel(nn.Module):
    """
    Enhanced 3D Face Reconstruction optimized for Indian facial features.
    Extends the base face reconstruction model with adaptations for
    Indian skin tones and facial structures.
    """

    def __init__(self, input_dim=257):
        super().__init__()

        self.input_dim = input_dim

        # Base face reconstruction network
        self.net_recon = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, input_dim),
        )

        # Adjust for Indian skin tones and facial structure
        self.skin_tone_adaptation = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 3),  # RGB adjustment
        )

        # Enhanced landmark detection for Indian faces
        self.landmark_weights = torch.tensor([
            1.2,  # Jaw line (often more defined)
            1.0,  # Eyebrows
            1.1,  # Nose (varies by region)
            1.0,  # Eyes
            1.1,  # Mouth (important for lip sync)
        ])

    def forward(self, images):
        """
        Extract 3DMM parameters with Indian face optimization.
        """
        # Get base 3DMM parameters
        coeffs = self.net_recon(images)

        # Apply skin tone correction
        skin_correction = self.skin_tone_adaptation(coeffs)

        # Adjust lighting for Indian skin tones
        # Coefficients indices 80:83 correspond to lighting parameters
        coeffs_adjusted = coeffs.clone()
        coeffs_adjusted[:, 80:83] = coeffs[:, 80:83] + skin_correction * 0.1

        return coeffs_adjusted

    def get_landmark_weights(self):
        """
        Return landmark weights adjusted for Indian facial features.
        """
        return self.landmark_weights
