"""
Data Acquisition and Exploration Module
Downloads and explores the GTZAN music genre dataset
"""

import os
import urllib.request
import tarfile
import json
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


class GTZANDatasetManager:
    """Manages GTZAN dataset download and exploration"""

    GTZAN_URL = "http://marsyas.info/download/datasets/music_speech/genres.tar.gz"
    GENRES = [
        "blues",
        "classical",
        "country",
        "disco",
        "hiphop",
        "jazz",
        "metal",
        "pop",
        "reggae",
        "rock",
    ]

    def __init__(self, data_dir="data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.gtzan_dir = self.data_dir / "genres"

    def download_dataset(self):
        """Download GTZAN dataset"""
        tar_path = self.data_dir / "genres.tar.gz"

        if self.gtzan_dir.exists():
            print("GTZAN dataset already exists. Skipping download.")
            return

        print("Downloading GTZAN dataset... This may take a few minutes.")
        try:
            urllib.request.urlretrieve(self.GTZAN_URL, tar_path)
            print(f"Downloaded to {tar_path}")

            print("Extracting dataset...")
            with tarfile.open(tar_path, "r:gz") as tar:
                tar.extractall(self.data_dir)

            print("Dataset extraction complete!")

            # Clean up tar file
            tar_path.unlink()

        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print(
                "Note: You can manually download from: http://marsyas.info/download/datasets/"
            )

    def get_audio_files_by_genre(self):
        """Get audio files organized by genre"""
        genre_files = {}

        for genre in self.GENRES:
            genre_path = self.gtzan_dir / genre
            if genre_path.exists():
                audio_files = sorted(genre_path.glob("*.au"))
                genre_files[genre] = audio_files

        return genre_files

    def explore_dataset(self):
        """Explore and visualize dataset statistics"""
        genre_files = self.get_audio_files_by_genre()

        print("\n" + "=" * 60)
        print("GTZAN DATASET STATISTICS")
        print("=" * 60)

        stats = []
        total_files = 0

        for genre, files in sorted(genre_files.items()):
            count = len(files)
            total_files += count
            stats.append({"Genre": genre, "Count": count})
            print(f"{genre:12s}: {count:3d} files")

        print("-" * 60)
        print(f"{'Total':12s}: {total_files:3d} files")
        print("=" * 60 + "\n")

        return pd.DataFrame(stats)

    def analyze_audio_properties(self, sample_size=50):
        """Analyze audio properties of sample files"""
        print("\nAnalyzing audio properties...")

        genre_files = self.get_audio_files_by_genre()
        properties = []

        for genre, files in genre_files.items():
            # Sample files from each genre
            sample_files = files[:sample_size] if len(files) >= sample_size else files

            for audio_file in tqdm(sample_files, desc=f"Processing {genre}"):
                try:
                    y, sr = librosa.load(str(audio_file), sr=None)
                    duration = librosa.get_duration(y=y, sr=sr)

                    properties.append(
                        {
                            "genre": genre,
                            "duration": duration,
                            "sample_rate": sr,
                            "file": audio_file.name,
                        }
                    )
                except Exception as e:
                    print(f"Error loading {audio_file}: {e}")

        df = pd.DataFrame(properties)

        print("\nAudio Properties Summary:")
        print(
            df.groupby("genre")
            .agg(
                {
                    "duration": ["mean", "std", "min", "max"],
                    "sample_rate": ["min", "max", "unique"],
                }
            )
            .round(2)
        )

        return df

    def visualize_dataset_distribution(self):
        """Visualize genre distribution"""
        genre_files = self.get_audio_files_by_genre()

        genres = list(genre_files.keys())
        counts = [len(files) for files in genre_files.values()]

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.bar(genres, counts, color="steelblue")
        plt.xlabel("Genre", fontsize=12)
        plt.ylabel("Number of Files", fontsize=12)
        plt.title("GTZAN Dataset - Genre Distribution", fontsize=14, fontweight="bold")
        plt.xticks(rotation=45)
        plt.grid(axis="y", alpha=0.3)

        # Pie chart
        plt.subplot(1, 2, 2)
        plt.pie(counts, labels=genres, autopct="%1.1f%%", startangle=90)
        plt.title("Genre Distribution (Percentage)", fontsize=14, fontweight="bold")

        plt.tight_layout()
        plt.savefig("results/dataset_distribution.png", dpi=300, bbox_inches="tight")
        print("Saved: results/dataset_distribution.png")
        plt.show()


def main():
    """Main execution"""
    print("🎵 GTZAN Music Genre Dataset Manager\n")

    # Initialize manager
    manager = GTZANDatasetManager()

    # Download dataset
    manager.download_dataset()

    # Explore dataset
    stats_df = manager.explore_dataset()

    # Analyze audio properties
    props_df = manager.analyze_audio_properties(sample_size=10)

    # Visualize
    manager.visualize_dataset_distribution()

    print("\n✅ Dataset exploration complete!")


if __name__ == "__main__":
    main()
