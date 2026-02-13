# src/facerender/animate.py
# Face animation: render video frames from 3DMM coefficients

import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image


class AnimateFromCoeff:
    """
    Animate a source face image driven by 3DMM coefficients.
    Uses a generator network to render each frame.
    """

    def __init__(
        self,
        free_view_checkpoint,
        mappingnet_checkpoint,
        facerender_yaml,
        device,
    ):
        self.device = device
        self.free_view_checkpoint = free_view_checkpoint
        self.mappingnet_checkpoint = mappingnet_checkpoint

        # Initialize generator and mapping networks
        self.generator = FaceGenerator(device=device)
        self.mapping_net = MappingNetwork(device=device)

        # Load checkpoints if available
        self._load_checkpoints()

    def _load_checkpoints(self):
        """Load model checkpoints."""
        if os.path.exists(self.free_view_checkpoint):
            try:
                state = torch.load(
                    self.free_view_checkpoint, map_location=self.device
                )
                self.generator.load_state_dict(state, strict=False)
                print(f"Loaded generator checkpoint")
            except Exception as e:
                print(f"Warning: Could not load generator checkpoint: {e}")

        if os.path.exists(self.mappingnet_checkpoint):
            try:
                state = torch.load(
                    self.mappingnet_checkpoint, map_location=self.device
                )
                self.mapping_net.load_state_dict(state, strict=False)
                print(f"Loaded mapping network checkpoint")
            except Exception as e:
                print(
                    f"Warning: Could not load mapping net checkpoint: {e}"
                )

    def generate(
        self,
        batch,
        result_dir,
        file_name,
        preprocess,
        size,
        fps=25,
    ):
        """
        Generate face animation video.

        Args:
            batch: Dictionary with source image and driving coefficients
            result_dir: Output directory
            file_name: Output file name (without extension)
            preprocess: Preprocessing mode
            size: Output frame size
            fps: Video frame rate
        """
        os.makedirs(result_dir, exist_ok=True)

        source_image = batch['source_image'].to(self.device)
        coeffs = batch['coeffs'].to(self.device)
        num_frames = batch['num_frames']

        frames = []

        with torch.no_grad():
            for i in range(num_frames):
                # Get coefficients for this frame
                if len(coeffs.shape) == 2:
                    frame_coeffs = coeffs[i:i + 1]
                else:
                    frame_coeffs = coeffs[:, i:i + 1]

                # Map coefficients to motion features
                motion = self.mapping_net(frame_coeffs)

                # Generate frame
                generated = self.generator(source_image, motion)

                # Convert to numpy image
                frame = generated.squeeze(0).permute(1, 2, 0)
                frame = frame.cpu().numpy()
                frame = np.clip(frame * 255, 0, 255).astype(np.uint8)
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                frame = cv2.resize(frame, (size, size))
                frames.append(frame)

        # Write video
        output_path = os.path.join(result_dir, f"{file_name}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (size, size))

        for frame in frames:
            writer.write(frame)

        writer.release()
        print(f"Video saved: {output_path} ({num_frames} frames at {fps}fps)")

        return output_path


class FaceGenerator(nn.Module):
    """
    Neural face generator: source image + motion -> animated frame.
    """

    def __init__(self, num_channels=64, device='cuda'):
        super().__init__()
        self.device = device

        # Encoder: extract source appearance features
        self.encoder = nn.Sequential(
            nn.Conv2d(3, num_channels, 7, padding=3),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_channels, num_channels * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(num_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                num_channels * 2, num_channels * 4, 4, stride=2, padding=1
            ),
            nn.BatchNorm2d(num_channels * 4),
            nn.ReLU(inplace=True),
        )

        # Motion integration
        self.motion_fc = nn.Sequential(
            nn.Linear(257, num_channels * 4),
            nn.ReLU(inplace=True),
        )

        # Decoder: generate output frame
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                num_channels * 4, num_channels * 2,
                4, stride=2, padding=1,
            ),
            nn.BatchNorm2d(num_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                num_channels * 2, num_channels,
                4, stride=2, padding=1,
            ),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_channels, 3, 7, padding=3),
            nn.Sigmoid(),
        )

        self.to(device)

    def forward(self, source_image, motion):
        """
        Generate animated face frame.

        Args:
            source_image: [B, 3, H, W] source face
            motion: [B, 257] motion/expression vector

        Returns:
            output: [B, 3, H, W] generated frame
        """
        # Encode source appearance
        features = self.encoder(source_image)

        # Integrate motion signal
        b, c, h, w = features.shape
        motion_feat = self.motion_fc(motion)
        motion_feat = motion_feat.view(b, c, 1, 1).expand_as(features)
        features = features + motion_feat * 0.1

        # Decode to output frame
        output = self.decoder(features)
        return output


class MappingNetwork(nn.Module):
    """
    Maps 3DMM coefficients to motion features for the generator.
    """

    def __init__(self, input_dim=257, output_dim=257, device='cuda'):
        super().__init__()
        self.device = device

        self.mapping = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, output_dim),
        )

        self.to(device)

    def forward(self, coeffs):
        """Map 3DMM coefficients to motion features."""
        if len(coeffs.shape) == 3:
            coeffs = coeffs.squeeze(1)
        return self.mapping(coeffs)
