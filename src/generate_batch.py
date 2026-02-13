# src/generate_batch.py
# Batch data generation for audio-to-coefficient pipeline

import os
import torch
import numpy as np
import librosa


def get_data(
    first_coeff_path,
    audio_path,
    device,
    ref_eyeblink_coeff_path=None,
    still=False,
    idlemode=False,
    length_of_audio=0,
    use_blink=True,
):
    """
    Prepare batch data for the audio-to-coefficient model.

    Args:
        first_coeff_path: Path to reference 3DMM coefficients (.npy)
        audio_path: Path to the driving audio file
        device: torch device (cuda/cpu)
        ref_eyeblink_coeff_path: Optional path to eye blink reference
        still: If True, minimize head movement
        idlemode: If True, generate idle animation
        length_of_audio: Max audio length to process (0 = full)
        use_blink: Whether to add natural eye blinking

    Returns:
        batch: Dictionary containing processed audio and reference data
    """
    # Load reference coefficients
    ref_coeffs = np.load(first_coeff_path)
    ref_coeffs = torch.from_numpy(ref_coeffs).float().to(device)

    # Load and process audio
    audio, sr = librosa.load(audio_path, sr=16000)

    # Trim audio length if specified
    if length_of_audio > 0:
        max_samples = length_of_audio * 16000
        audio = audio[:max_samples]

    # Calculate number of frames at 25 fps
    duration = len(audio) / 16000.0
    num_frames = int(duration * 25)

    # Extract mel spectrogram features
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=16000,
        n_mels=80,
        n_fft=1024,
        hop_length=640,  # ~25fps alignment
        win_length=1024,
    )
    mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec = torch.from_numpy(mel_spec).float().to(device)

    # Create audio feature tensor (project mel to 768-dim for wav2vec compat)
    audio_features = torch.zeros(num_frames, 768).to(device)
    mel_frames = mel_spec.shape[1]
    for i in range(min(num_frames, mel_frames)):
        # Repeat mel features to fill 768-dim vector
        mel_frame = mel_spec[:, i]  # 80-dim
        audio_features[i, :80] = mel_frame
        # Tile remaining dimensions
        repeats = 768 // 80
        for r in range(1, repeats):
            end = min((r + 1) * 80, 768)
            audio_features[i, r * 80:end] = mel_frame[:end - r * 80]

    # Handle eye blink reference
    blink_coeffs = None
    if use_blink and ref_eyeblink_coeff_path is not None:
        blink_coeffs = np.load(ref_eyeblink_coeff_path)
        blink_coeffs = torch.from_numpy(blink_coeffs).float().to(device)

    # Build batch dictionary
    batch = {
        'ref_coeffs': ref_coeffs,
        'audio_features': audio_features,
        'num_frames': num_frames,
        'audio_path': audio_path,
        'still': still,
        'idlemode': idlemode,
        'use_blink': use_blink,
        'blink_coeffs': blink_coeffs,
    }

    return batch
