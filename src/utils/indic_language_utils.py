# src/utils/indic_language_utils.py
# Utilities for Indian Language Processing

import torch
import numpy as np
from phonemizer import phonemize
from indicnlp.tokenize import indic_tokenize
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory


class IndicLanguageProcessor:
    """
    Processor for Indian languages with phoneme extraction.
    """

    SUPPORTED_LANGUAGES = {
        'hi': 'Hindi',
        'ta': 'Tamil',
        'te': 'Telugu',
        'bn': 'Bengali',
        'mr': 'Marathi',
        'gu': 'Gujarati',
        'kn': 'Kannada',
        'ml': 'Malayalam',
        'pa': 'Punjabi',
        'or': 'Odia',
        'as': 'Assamese',
        'ur': 'Urdu',
        'sa': 'Sanskrit',
    }

    PHONEME_MAPPINGS = {
        # Devanagari-based languages (Hindi, Marathi, Sanskrit)
        'hi': 'hi',
        'mr': 'hi',  # Marathi uses similar phonemes
        'sa': 'hi',
        # Dravidian languages
        'ta': 'ta',
        'te': 'te',
        'kn': 'kn',
        'ml': 'ml',
        # Other scripts
        'bn': 'bn',
        'gu': 'gu',
        'pa': 'pa',
        'or': 'or',
        'as': 'as',
        'ur': 'ur',
    }

    def __init__(self):
        self.normalizer_factory = IndicNormalizerFactory()
        self.normalizers = {}

    def normalize_text(self, text, lang_code):
        """
        Normalize Indian language text.
        """
        if lang_code not in self.normalizers:
            self.normalizers[lang_code] = (
                self.normalizer_factory.get_normalizer(lang_code)
            )

        normalized = self.normalizers[lang_code].normalize(text)
        return normalized

    def extract_phonemes(self, text, lang_code):
        """
        Extract phonemes for Indian languages.
        """
        if lang_code in ['hi', 'mr', 'sa']:
            # Use espeak-ng for Devanagari
            phonemes = phonemize(text, language='hi', backend='espeak')
        elif lang_code == 'ta':
            phonemes = phonemize(text, language='ta', backend='espeak')
        elif lang_code == 'te':
            phonemes = phonemize(text, language='te', backend='espeak')
        elif lang_code == 'bn':
            phonemes = phonemize(text, language='bn', backend='espeak')
        else:
            # Fallback to generic processing
            phonemes = phonemize(text, backend='espeak')

        return phonemes

    def get_viseme_sequence(self, phonemes):
        """
        Convert phonemes to viseme sequence for lip sync.
        """
        # Map phonemes to visemes (simplified mapping)
        viseme_map = {
            # Vowels
            'a': 'A', 'aa': 'A', 'i': 'E', 'ii': 'E',
            'u': 'U', 'uu': 'U', 'e': 'E', 'ee': 'E',
            'o': 'O', 'oo': 'O', 'ai': 'A', 'au': 'O',
            # Consonants
            'k': 'CD', 'kh': 'CD', 'g': 'CD', 'gh': 'CD',
            'ch': 'CH', 'chh': 'CH', 'j': 'CH', 'jh': 'CH',
            't': 'T', 'th': 'T', 'd': 'T', 'dh': 'T',
            'n': 'N', 'p': 'P', 'ph': 'P', 'b': 'P', 'bh': 'P',
            'm': 'P', 'y': 'Y', 'r': 'R', 'l': 'L',
            'v': 'V', 'sh': 'SH', 's': 'S', 'h': 'H',
            'silent': 'SIL',
        }

        visemes = []
        for phoneme in phonemes.split():
            viseme = viseme_map.get(phoneme.lower(), 'SIL')
            visemes.append(viseme)

        return visemes
