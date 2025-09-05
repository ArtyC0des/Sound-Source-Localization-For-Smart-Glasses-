import numpy as np

# Linear array geometry (6 mics, 0.1m spacing - ADAPT THIS)
MIC_POSITIONS = np.array([
    [i * 0.1, 0, 0] for i in range(6)  # [x, y, z]
]).T  # Shape: (3, 6)

FS = 48000  # Sample rate (match your .wav file)