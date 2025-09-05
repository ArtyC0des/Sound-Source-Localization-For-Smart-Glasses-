import numpy as np
import pyroomacoustics as pra
import matplotlib.pyplot as plt
from scripts.audio_utils import load_audio_files
from scripts.config import MIC_POSITIONS


def track_source_srp(file_paths):
    """Track sound source using SRP-PHAT algorithm"""
    # Load audio data
    audio, fs = load_audio_files(file_paths)

    # Usage example (test on first mic's first chunk)
    debug_fft_two_sided(audio[0, :1023], 44100, "Mic 1, First Chunk")

    # Create SRP-PHAT DOA object
    doa = pra.doa.SRP(
        MIC_POSITIONS,
        fs,
        nfft=1024,
        num_src=1,
        azimuth=np.linspace(-90, 90, 181),  # Horizontal plane only
        mode='far',  # Far-field assumption
        r=None  # No distance estimation
    )

    # Processing parameters
    chunk_size = 1024  # Larger chunks better for SRP-PHAT
    hop_size = 256  # Overlap for smoother tracking
    angles = []
    times = []

    # Process audio in chunks
    for i in range(0, audio.shape[1] - chunk_size, hop_size):
        chunk = audio[:, i:i + chunk_size]
        doa.locate_sources(chunk)
        if len(doa.azimuth_recon) > 0:
            angles.append(doa.azimuth_recon[0])
            times.append(i / fs)

    # Smooth results (moving median)
    if len(angles) > 0:
        angles = np.array(angles)
        angles = pra.median_filter(angles, 7)

    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(times, angles, linewidth=2, color='purple')

    # Add interpretation guides
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.fill_between(times, -90, 0, where=(angles < 0),
                     color='red', alpha=0.1, label='Left')
    plt.fill_between(times, 0, 90, where=(angles > 0),
                     color='blue', alpha=0.1, label='Right')

    plt.title("Voice Source Tracking (SRP-PHAT)\nFront → Left → Right", pad=20)
    plt.xlabel("Time (s)")
    plt.ylabel("Azimuth Angle (degrees)")
    plt.ylim(-90, 90)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Save and show
    plt.savefig('results/doa_tracking.png', dpi=300)
    plt.show()

    return times, angles


def debug_fft_two_sided(data, fs, title=""):
    """
    MATLAB-style full two-sided FFT analysis
    Args:
        data: 1D audio chunk
        fs: sample rate
        title: plot title
    """
    N = len(data)

    # Compute FFT and shift DC to center (like MATLAB's fftshift)
    fft_result = np.fft.fft(data)
    fft_shifted = np.fft.fftshift(fft_result)

    # Frequency axis (centered at 0, like MATLAB)
    freqs = np.linspace(-fs / 2, fs / 2, N, endpoint=False)

    # Magnitude (no *2 scaling)
    magnitude = np.abs(fft_shifted) / N

    # Plot
    plt.figure(figsize=(12, 4))
    plt.plot(freqs, magnitude, 'b', linewidth=1)
    plt.title(f"Two-Sided FFT: {title}\nFS={fs} Hz, N={N}")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.xlim(-5000, 5000)  # Focus on ±5kHz for voice
    plt.grid()
    plt.show()



def main():
    """Main execution function"""
    # List your audio files in order (Mic1 to Mic6)
    file_paths = [f"data/Tr{i}.WAV" for i in range(1, 7)]

    print("Starting sound source tracking...")
    print(f"Processing {len(file_paths)} audio files")

    try:
        times, angles = track_source_srp(file_paths)
        print("\nTracking completed successfully!")
        print(f"Processed {len(angles)} angle estimates")

        # Calculate and display some stats
        if len(angles) > 0:
            print(f"\nAngle range: {np.min(angles):.1f}° to {np.max(angles):.1f}°")
            print(f"Average absolute angle: {np.mean(np.abs(angles)):.1f}°")

    except Exception as e:
        print(f"\nError during processing: {str(e)}")
        return


if __name__ == "__main__":
    main()