import numpy as np

# Physical array configuration
MIC_SPACING = 0.04  # 4cm between microphones (double-check this measurement)
FS = 44100  # Sample rate (must match your recording equipment)

# Microphone positions (3x6 array: [x,y,z] coordinates for each mic)
# Format: Each column represents a microphone [x, y, z].T
MIC_POSITIONS = np.array([
    [i * MIC_SPACING for i in range(6)],  # x positions (0.00, 0.04, 0.08, 0.12, 0.16, 0.20)
    [0.0] * 6,                            # y positions (all zero for horizontal array)
    [0.0] * 6                             # z positions (all zero for same plane)
])

# Array geometry verification
ARRAY_LENGTH = MIC_POSITIONS[0,-1] - MIC_POSITIONS[0,0]  # 0.20m for 6 mics at 4cm spacing