# src/audio2pose_models/audio_encoder_indic.py
# Optimized Audio Encoder for Indian Languages

import torch
import torch.nn as nn
import torch.nn.functional as F
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import soundfile as sf


class IndicAudioEncoder(nn.Module):
    """
    Enhanced Audio Encoder optimized for Indian languages.
    Supports: Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada,
              Malayalam, Punjabi, Odia, Assamese, Urdu, Sanskrit
    """

    def __init__(self, device='cuda', use_indic_wav2vec=True):
        super(IndicAudioEncoder, self).__init__()
        self.device = device
        self.sample_rate = 16000

        # Use Indic Wav2Vec 2.0 for better phoneme recognition
        if use_indic_wav2vec:
            # AI4Bharat's Indic Wav2Vec model for Indian languages
            self.processor = Wav2Vec2Processor.from_pretrained(
                "ai4bharat/indic-wav2vec-v1"
            )
            self.wav2vec = Wav2Vec2ForCTC.from_pretrained(
                "ai4bharat/indic-wav2vec-v1"
            )
        else:
            # Fallback to standard Wav2Vec
            self.processor = Wav2Vec2Processor.from_pretrained(
                "facebook/wav2vec2-base-960h"
            )
            self.wav2vec = Wav2Vec2ForCTC.from_pretrained(
                "facebook/wav2vec2-base-960h"
            )

        self.wav2vec.to(device)
        self.wav2vec.eval()

        # Enhanced convolutional layers for Indian language phonetics
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(768, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Conv1d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 8, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(8),
            nn.ReLU(inplace=True),
        )

        # Language-specific feature extraction
        self.language_classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 13),  # 13 Indian languages
        )

    def preprocess_audio(self, audio_path, noise_reduction=True):
        """
        Preprocess audio with Indian language optimizations.
        """
        # Load audio
        speech, sr = sf.read(audio_path)

        # Convert to mono if stereo
        if len(speech.shape) > 1:
            speech = np.mean(speech, axis=1)

        # Resample to 16kHz
        if sr != self.sample_rate:
            speech = librosa.resample(
                speech, orig_sr=sr, target_sr=self.sample_rate
            )

        # Noise reduction for Indian language audio
        if noise_reduction:
            speech = self._reduce_noise(speech)

        # Normalize
        speech = (speech - np.mean(speech)) / (np.std(speech) + 1e-8)

        return speech

    def _reduce_noise(self, audio, n_fft=2048, win_length=2048, hop_length=512):
        """
        Spectral noise reduction optimized for Indian languages.
        """
        # Compute STFT
        stft = librosa.stft(
            audio, n_fft=n_fft, win_length=win_length, hop_length=hop_length
        )
        magnitude, phase = librosa.magphase(stft)

        # Estimate noise profile from first 0.5 seconds
        noise_frames = int(
            0.5 * len(magnitude[0]) / (len(audio) / self.sample_rate)
        )
        noise_profile = np.mean(
            magnitude[:, :noise_frames], axis=1, keepdims=True
        )

        # Spectral subtraction
        mask = np.maximum(magnitude - 1.5 * noise_profile, 0)
        mask = mask / (magnitude + 1e-8)

        # Apply mask
        denoised_stft = stft * mask

        # Inverse STFT
        denoised_audio = librosa.istft(
            denoised_stft,
            win_length=win_length,
            hop_length=hop_length,
            length=len(audio),
        )

        return denoised_audio

    def forward(self, audio_path, language_code=None):
        """
        Process audio and extract features optimized for Indian languages.
        """
        # Preprocess
        speech = self.preprocess_audio(audio_path)

        # Prepare for Wav2Vec
        input_values = self.processor(
            speech, sampling_rate=self.sample_rate, return_tensors="pt"
        ).input_values
        input_values = input_values.to(self.device)

        # Extract features
        with torch.no_grad():
            outputs = self.wav2vec(input_values)
            features = outputs.logits  # [batch, time, features]

            # Transpose for convolution [batch, features, time]
            features = features.transpose(1, 2)

            # Language detection if not provided
            if language_code is None:
                lang_features = torch.mean(features, dim=2)
                language_pred = self.language_classifier(lang_features)
                language_code = torch.argmax(language_pred, dim=1)

        # Apply convolutional encoder
        encoded_features = self.audio_encoder(features)

        return encoded_features, language_code
