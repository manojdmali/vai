# src/test_audio2coeff.py
# Audio to 3DMM Coefficient conversion

import os
import torch
import numpy as np
import yaml


class Audio2Coeff:
    """
    Convert audio features to 3DMM coefficients for face animation.
    Includes pose prediction (audio2pose) and expression prediction (audio2exp).
    """

    def __init__(
        self,
        audio2pose_checkpoint,
        audio2pose_yaml_path,
        audio2exp_checkpoint,
        audio2exp_yaml_path,
        wav2lip_checkpoint,
        device,
        use_indic=False,
    ):
        self.device = device
        self.use_indic = use_indic

        # Load configurations
        self.audio2pose_config = self._load_config(audio2pose_yaml_path)
        self.audio2exp_config = self._load_config(audio2exp_yaml_path)

        # Load audio2pose model
        self.audio2pose = Audio2PoseModel(
            self.audio2pose_config, device
        )
        self._load_checkpoint(
            self.audio2pose, audio2pose_checkpoint, 'audio2pose'
        )

        # Load audio2exp model
        self.audio2exp = Audio2ExpModel(
            self.audio2exp_config, device
        )
        self._load_checkpoint(
            self.audio2exp, audio2exp_checkpoint, 'audio2exp'
        )

    def _load_config(self, yaml_path):
        """Load YAML configuration file."""
        if os.path.exists(yaml_path):
            with open(yaml_path, 'r') as f:
                return yaml.safe_load(f)
        return {}

    def _load_checkpoint(self, model, checkpoint_path, name):
        """Load model checkpoint if available."""
        if os.path.exists(checkpoint_path):
            try:
                state_dict = torch.load(
                    checkpoint_path, map_location=self.device
                )
                model.load_state_dict(state_dict, strict=False)
                print(f"Loaded {name} checkpoint: {checkpoint_path}")
            except Exception as e:
                print(
                    f"Warning: Could not load {name} checkpoint: {e}. "
                    "Using random initialization."
                )
        else:
            print(
                f"Warning: {name} checkpoint not found at "
                f"{checkpoint_path}. Using random initialization."
            )

    def generate(self, batch, result_dir, pose_style=0, exp_scale=1.0):
        """
        Generate 3DMM coefficients from audio batch.

        Args:
            batch: Dictionary containing audio features and reference coefficients
            result_dir: Directory to save output coefficients
            pose_style: Head pose style index
            exp_scale: Expression intensity scale factor

        Returns:
            coeff_path: Path to saved coefficient file
        """
        os.makedirs(result_dir, exist_ok=True)

        ref_coeffs = batch.get('ref_coeffs')
        audio_features = batch.get('audio_features')

        if ref_coeffs is None:
            ref_coeffs = torch.zeros(1, 257).to(self.device)
        if audio_features is None:
            # Generate placeholder coefficients
            num_frames = batch.get('num_frames', 25)
            coeffs = ref_coeffs.unsqueeze(0).repeat(1, num_frames, 1)
        else:
            # Predict pose from audio
            pose_coeffs = self.audio2pose.predict(
                audio_features, ref_coeffs, pose_style
            )

            # Predict expression from audio
            exp_coeffs = self.audio2exp.predict(
                audio_features, ref_coeffs, exp_scale
            )

            # Combine into full 3DMM coefficients
            num_frames = audio_features.shape[1] if len(
                audio_features.shape
            ) > 1 else 25
            coeffs = ref_coeffs.unsqueeze(0).repeat(1, num_frames, 1)

            # Apply predicted pose (indices 224:227 for rotation)
            if pose_coeffs is not None:
                coeffs[:, :, 224:227] = pose_coeffs[:, :, :3]

            # Apply predicted expression (indices 80:144)
            if exp_coeffs is not None:
                coeffs[:, :, 80:144] = exp_coeffs * exp_scale

        # Save coefficients
        coeff_path = os.path.join(result_dir, 'coeffs.npy')
        np.save(coeff_path, coeffs.cpu().numpy())

        return coeff_path


class Audio2PoseModel(torch.nn.Module):
    """Model for predicting head pose from audio features."""

    def __init__(self, config, device):
        super().__init__()
        self.device = device
        model_config = config.get('model', {})
        hidden_dim = model_config.get('pose_decoder', {}).get(
            'hidden_dim', 128
        )
        output_dim = model_config.get('pose_decoder', {}).get(
            'output_dim', 6
        )

        self.pose_net = torch.nn.Sequential(
            torch.nn.Linear(768, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        ).to(device)

    def predict(self, audio_features, ref_coeffs, pose_style=0):
        """Predict head pose from audio features."""
        with torch.no_grad():
            if isinstance(audio_features, np.ndarray):
                audio_features = torch.from_numpy(audio_features).float()
            audio_features = audio_features.to(self.device)

            if len(audio_features.shape) == 2:
                audio_features = audio_features.unsqueeze(0)

            pose = self.pose_net(audio_features)
            return pose


class Audio2ExpModel(torch.nn.Module):
    """Model for predicting facial expression from audio features."""

    def __init__(self, config, device):
        super().__init__()
        self.device = device
        model_config = config.get('model', {})
        hidden_dim = model_config.get('expression_decoder', {}).get(
            'hidden_dim', 128
        )
        output_dim = model_config.get('expression_decoder', {}).get(
            'output_dim', 64
        )

        self.exp_net = torch.nn.Sequential(
            torch.nn.Linear(768, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(hidden_dim, output_dim),
        ).to(device)

    def predict(self, audio_features, ref_coeffs, exp_scale=1.0):
        """Predict facial expression from audio features."""
        with torch.no_grad():
            if isinstance(audio_features, np.ndarray):
                audio_features = torch.from_numpy(audio_features).float()
            audio_features = audio_features.to(self.device)

            if len(audio_features.shape) == 2:
                audio_features = audio_features.unsqueeze(0)

            expression = self.exp_net(audio_features)
            return expression * exp_scale
