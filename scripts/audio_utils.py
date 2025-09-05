import numpy as np
from scipy.io import wavfile
import os
from scripts.config import FS  # Import sample rate from config


def load_audio_files(file_paths=None, verify_fs=True):
    """
    Load multiple audio files and return as multi-channel numpy array.

    Args:
        file_paths: List of paths to audio files. If None, loads Tr1.wav to Tr6.wav from data/
        verify_fs: Whether to verify sample rate matches config.FS

    Returns:
        audio_data: numpy array of shape (num_channels, num_samples)
        fs: sample rate
    """
    if file_paths is None:
        # Default behavior: load Tr1.wav to Tr6.wav from data/
        file_paths = [os.path.join("data", f"Tr{i}.wav") for i in range(1, 7)]

    audio = []
    min_length = float('inf')
    actual_fs = None

    for path in file_paths:
        fs, data = wavfile.read(path)

        # Verify sample rate consistency
        if verify_fs and actual_fs is None:
            actual_fs = fs
        if verify_fs and fs != actual_fs:
            raise ValueError(f"Sample rate mismatch in {path}: {fs}Hz vs {actual_fs}Hz")

        # Convert to float32 if needed
        if data.dtype != np.float32:
            data = data.astype(np.float32) / np.iinfo(data.dtype).max

        audio.append(data)
        min_length = min(min_length, len(data))

    # Trim all to same length and stack
    audio_array = np.array([x[:min_length] for x in audio])

    # Verify against config.FS if requested
    if verify_fs and FS is not None and actual_fs != FS:
        raise ValueError(f"Audio sample rate {actual_fs}Hz doesn't match config.FS {FS}Hz")

    return audio_array, actual_fs if actual_fs is not None else FS


def normalize_audio(audio):
    """Normalize audio to [-1, 1] range"""
    max_val = np.max(np.abs(audio))
    return audio / max_val if max_val > 0 else audio


def save_multiwav(output_path, audio, fs):
    """Save multi-channel audio to WAV file"""
    audio = np.asarray(audio)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    audio = (audio * np.iinfo(np.int16).max).astype(np.int16)
    wavfile.write(output_path, fs, audio.T)  # scipy expects (samples, channels)