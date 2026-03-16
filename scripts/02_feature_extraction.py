"""
Audio Feature Extraction Module
Extracts MFCC, Spectrogram, and other audio features for genre classification
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import pickle
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns


class AudioFeatureExtractor:
    """Extract audio features from music files"""

    # Standard configuration
    SR = 22050  # Sample rate (Hz)
    N_MFCC = 13  # Number of MFCC coefficients
    N_FFT = 2048  # FFT window size
    HOP_LENGTH = 512  # Number of samples between successive frames
    N_MELS = 128  # Number of mel bands

    def __init__(self, sr=SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def load_audio(self, file_path, sr=None):
        """Load audio file with librosa"""
        try:
            y, sr = librosa.load(str(file_path), sr=sr or self.sr)
            return y, sr
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None, None

    def extract_mfcc(self, y, sr):
        """Extract MFCC features"""
        if y is None:
            return None

        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length
        )
        return mfcc

    def extract_spectrogram(self, y, sr):
        """Extract mel-spectrogram"""
        if y is None:
            return None

        S = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=128
        )
        S_db = librosa.power_to_db(S, ref=np.max)
        return S_db

    def extract_zero_crossing_rate(self, y):
        """Extract zero crossing rate"""
        if y is None:
            return None
        return librosa.feature.zero_crossing_rate(y, hop_length=self.hop_length)

    def extract_spectral_centroid(self, y, sr):
        """Extract spectral centroid"""
        if y is None:
            return None
        return librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=self.hop_length)

    def extract_rms_energy(self, y):
        """Extract RMS energy"""
        if y is None:
            return None
        return librosa.feature.rms(y=y, hop_length=self.hop_length)

    def extract_all_features(self, file_path):
        """Extract all features from an audio file"""
        y, sr = self.load_audio(file_path)

        if y is None:
            return None

        features = {
            "mfcc": self.extract_mfcc(y, sr),
            "spectrogram": self.extract_spectrogram(y, sr),
            "zcr": self.extract_zero_crossing_rate(y),
            "spectral_centroid": self.extract_spectral_centroid(y, sr),
            "rms": self.extract_rms_energy(y),
            "duration": librosa.get_duration(y=y, sr=sr),
            "sample_rate": sr,
        }

        return features

    def aggregate_features(self, features):
        """
        Aggregate temporal features into fixed-size vectors
        This is crucial for feeding into neural networks
        """
        if features is None:
            return None

        aggregated = {}

        # MFCC: compute mean and std for each coefficient
        mfcc = features["mfcc"]
        aggregated["mfcc_mean"] = np.mean(mfcc, axis=1)
        aggregated["mfcc_std"] = np.std(mfcc, axis=1)

        # Spectrogram: compute mean and std for each mel band
        spec = features["spectrogram"]
        aggregated["spec_mean"] = np.mean(spec, axis=1)
        aggregated["spec_std"] = np.std(spec, axis=1)

        # Other features: mean and std
        aggregated["zcr_mean"] = np.mean(features["zcr"])
        aggregated["zcr_std"] = np.std(features["zcr"])

        aggregated["sc_mean"] = np.mean(features["spectral_centroid"])
        aggregated["sc_std"] = np.std(features["spectral_centroid"])

        aggregated["rms_mean"] = np.mean(features["rms"])
        aggregated["rms_std"] = np.std(features["rms"])

        # Combine all features
        feature_vector = np.concatenate(
            [
                aggregated["mfcc_mean"],
                aggregated["mfcc_std"],
                aggregated["spec_mean"],
                aggregated["spec_std"],
                [aggregated["zcr_mean"], aggregated["zcr_std"]],
                [aggregated["sc_mean"], aggregated["sc_std"]],
                [aggregated["rms_mean"], aggregated["rms_std"]],
            ]
        )

        return feature_vector, aggregated

    def visualize_features(self, file_path, output_path="results/sample_features.png"):
        """Visualize extracted features"""
        features = self.extract_all_features(file_path)

        if features is None:
            print(f"Could not extract features from {file_path}")
            return

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(
            f"Extracted Features from {Path(file_path).name}",
            fontsize=16,
            fontweight="bold",
        )

        # MFCC
        ax = axes[0, 0]
        librosa.display.specshow(
            features["mfcc"],
            sr=self.sr,
            hop_length=self.hop_length,
            x_axis="time",
            ax=ax,
            cmap="viridis",
        )
        ax.set_ylabel("MFCC")
        ax.set_title("MFCC Coefficients")

        # Spectrogram
        ax = axes[0, 1]
        librosa.display.specshow(
            features["spectrogram"],
            sr=self.sr,
            hop_length=self.hop_length,
            x_axis="time",
            y_axis="mel",
            ax=ax,
            cmap="magma",
        )
        ax.set_title("Mel Spectrogram")

        # Zero Crossing Rate
        ax = axes[0, 2]
        ax.plot(features["zcr"][0], label="ZCR")
        ax.set_title("Zero Crossing Rate")
        ax.set_ylabel("ZCR")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Spectral Centroid
        ax = axes[1, 0]
        frames = range(len(features["spectral_centroid"][0]))
        t = librosa.frames_to_time(frames, sr=self.sr, hop_length=self.hop_length)
        ax.plot(t, features["spectral_centroid"][0], label="Spectral Centroid")
        ax.set_title("Spectral Centroid")
        ax.set_ylabel("Hz")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # RMS Energy
        ax = axes[1, 1]
        ax.plot(features["rms"][0], label="RMS Energy")
        ax.set_title("RMS Energy")
        ax.set_ylabel("Energy")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Waveform
        ax = axes[1, 2]
        y, sr = self.load_audio(file_path)
        time = np.linspace(0, librosa.get_duration(y=y, sr=sr), len(y))
        ax.plot(time, y, alpha=0.7)
        ax.set_title("Audio Waveform")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()


class FeatureDatasetBuilder:
    """Build a complete feature dataset from audio files"""

    def __init__(self, extractor=None):
        self.extractor = extractor or AudioFeatureExtractor()

    def build_dataset(
        self, genre_files, output_dir="data/processed", use_aggregated=True
    ):
        """
        Build feature dataset from genre files

        Args:
            genre_files: dict mapping genre names to list of audio file paths
            output_dir: directory to save features
            use_aggregated: whether to use aggregated features or raw temporal features
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        all_features = []
        all_labels = []
        metadata = []

        genre_to_idx = {
            genre: idx for idx, genre in enumerate(sorted(genre_files.keys()))
        }

        print("Extracting features from all audio files...")

        for genre, files in sorted(genre_files.items()):
            print(f"\nProcessing {genre}...")

            for file_path in tqdm(files):
                try:
                    features = self.extractor.extract_all_features(file_path)

                    if features is None:
                        continue

                    if use_aggregated:
                        feature_vector, agg = self.extractor.aggregate_features(
                            features
                        )
                    else:
                        # For CNN: use raw MFCC and spectrogram
                        feature_vector = features["mfcc"]

                    all_features.append(feature_vector)
                    all_labels.append(genre_to_idx[genre])
                    metadata.append(
                        {
                            "file": str(file_path),
                            "genre": genre,
                            "duration": features["duration"],
                        }
                    )

                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

        # Convert to numpy arrays
        X = np.array(all_features)
        y = np.array(all_labels)

        print(f"\n✅ Extracted features from {len(X)} audio files")
        print(f"Feature shape: {X.shape}")
        print(f"Number of classes: {len(genre_to_idx)}")

        # Save dataset
        np.save(output_dir / "X_features.npy", X)
        np.save(output_dir / "y_labels.npy", y)

        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        with open(output_dir / "genre_mapping.json", "w") as f:
            json.dump(genre_to_idx, f, indent=2)

        print(f"Saved features to {output_dir}")

        return X, y, genre_to_idx, metadata


def main():
    """Example usage"""
    print("🎵 Audio Feature Extraction\n")

    # Create feature extractor
    extractor = AudioFeatureExtractor()

    # Example: visualize features from a sample file
    # You would run this after downloading the dataset
    print("Feature extractor configured and ready to use!")
    print(f"Sample rate: {extractor.sr} Hz")
    print(f"MFCC coefficients: {extractor.n_mfcc}")
    print(f"FFT size: {extractor.n_fft}")


if __name__ == "__main__":
    main()
