"""
Data Preprocessing and Pipeline Module
Handles data splitting, normalization, and augmentation
"""

import numpy as np
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle


class DataPreprocessor:
    """Preprocess and normalize features"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X):
        """Fit the scaler on training data"""
        self.scaler.fit(X)
        self.is_fitted = True
        return self

    def transform(self, X):
        """Normalize features"""
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit() first.")
        return self.scaler.transform(X)

    def fit_transform(self, X):
        """Fit and transform in one step"""
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X):
        """Inverse normalization"""
        return self.scaler.inverse_transform(X)

    def save(self, path):
        """Save scaler to disk"""
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)

    def load(self, path):
        """Load scaler from disk"""
        with open(path, "rb") as f:
            self.scaler = pickle.load(f)
        self.is_fitted = True


class DataSplitter:
    """Split data into train, validation, and test sets"""

    @staticmethod
    def stratified_split(
        X, y, train_size=0.7, val_size=0.15, test_size=0.15, random_state=42
    ):
        """
        Create stratified train/val/test splits

        Args:
            X: features array
            y: labels array
            train_size: proportion for training
            val_size: proportion for validation
            test_size: proportion for testing
            random_state: reproducibility seed

        Returns:
            Dictionaries with split indices and data
        """
        assert abs(train_size + val_size + test_size - 1.0) < 1e-6, (
            "Sizes must sum to 1"
        )

        # First split: train vs (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, train_size=train_size, stratify=y, random_state=random_state
        )

        # Second split: val vs test
        val_ratio = val_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            train_size=val_ratio,
            stratify=y_temp,
            random_state=random_state,
        )

        split_info = {
            "train": {"X": X_train, "y": y_train, "size": len(X_train)},
            "val": {"X": X_val, "y": y_val, "size": len(X_val)},
            "test": {"X": X_test, "y": y_test, "size": len(X_test)},
        }

        return split_info

    @staticmethod
    def print_split_info(split_info, num_classes):
        """Print information about data splits"""
        print("\n" + "=" * 60)
        print("DATA SPLIT INFORMATION")
        print("=" * 60)

        for split_name, split_data in split_info.items():
            print(f"\n{split_name.upper()}:")
            print(f"  Samples: {split_data['size']}")
            print(f"  Feature shape: {split_data['X'].shape}")
            print(f"  Label distribution:")

            unique, counts = np.unique(split_data["y"], return_counts=True)
            for label, count in zip(unique, counts):
                percentage = (count / len(split_data["y"])) * 100
                print(f"    Class {label}: {count:4d} ({percentage:5.1f}%)")

        total = sum(s["size"] for s in split_info.values())
        print(f"\nTotal: {total}")
        print("=" * 60 + "\n")


class DataAugmentation:
    """Data augmentation techniques for audio features"""

    @staticmethod
    def time_shift_augmentation(X, shift_factor=0.1):
        """
        Shift features along time axis
        Simulates temporal variations in music
        """
        X_augmented = X.copy()

        if X.ndim == 2:  # (n_features, time_steps)
            shift = int(X.shape[1] * shift_factor)
            if shift > 0:
                X_augmented = np.roll(X, shift, axis=1)

        return X_augmented

    @staticmethod
    def feature_scaling_augmentation(X, scale_range=(0.9, 1.1)):
        """
        Scale features to simulate different volumes
        """
        scale = np.random.uniform(*scale_range)
        return X * scale

    @staticmethod
    def gaussian_noise_augmentation(X, noise_factor=0.005):
        """
        Add Gaussian noise to features
        """
        noise = np.random.normal(0, noise_factor, X.shape)
        return X + noise

    @staticmethod
    def augment_dataset(X, y, augmentation_factor=1, seed=42):
        """
        Apply multiple augmentation techniques

        Args:
            X: features
            y: labels
            augmentation_factor: how many augmented copies per original
            seed: random seed

        Returns:
            Augmented X and y arrays
        """
        np.random.seed(seed)

        X_augmented = [X]
        y_augmented = [y]

        for _ in range(augmentation_factor):
            X_copy = X.copy()

            # Apply random augmentations
            if np.random.rand() > 0.5:
                X_copy = DataAugmentation.time_shift_augmentation(X_copy)

            if np.random.rand() > 0.5:
                X_copy = DataAugmentation.feature_scaling_augmentation(X_copy)

            if np.random.rand() > 0.5:
                X_copy = DataAugmentation.gaussian_noise_augmentation(X_copy)

            X_augmented.append(X_copy)
            y_augmented.append(y)

        return np.vstack(X_augmented), np.concatenate(y_augmented)


class DataPipeline:
    """Complete preprocessing pipeline"""

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.preprocessor = DataPreprocessor()
        self.split_info = None
        self.genre_mapping = None

    def prepare_data(
        self,
        X,
        y,
        genre_mapping,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        normalize=True,
        augment=False,
        augmentation_factor=1,
        output_dir="data/processed",
    ):
        """
        Complete pipeline: split, augment, normalize

        Args:
            X: features array
            y: labels array
            genre_mapping: dict mapping genre names to indices
            train_size, val_size, test_size: split proportions
            normalize: whether to normalize features
            augment: whether to apply data augmentation
            augmentation_factor: augmentation multiplier
            output_dir: where to save preprocessed data
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("🔄 Starting data preprocessing pipeline...\n")

        # Step 1: Split data
        print("Step 1: Splitting data into train/val/test...")
        split_info = DataSplitter.stratified_split(
            X,
            y,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_state=self.random_state,
        )
        DataSplitter.print_split_info(split_info, len(np.unique(y)))

        # Step 2: Data augmentation (on training set only)
        if augment and augmentation_factor > 1:
            print(
                f"Step 2: Applying data augmentation (factor: {augmentation_factor})..."
            )
            X_train_aug, y_train_aug = DataAugmentation.augment_dataset(
                split_info["train"]["X"],
                split_info["train"]["y"],
                augmentation_factor=augmentation_factor,
                seed=self.random_state,
            )
            print(
                f"  Training set expanded: {len(split_info['train']['y'])} → {len(y_train_aug)}"
            )
            split_info["train"]["X"] = X_train_aug
            split_info["train"]["y"] = y_train_aug
        else:
            print("Step 2: Data augmentation skipped")

        # Step 3: Normalization (fit on train, apply to all)
        if normalize:
            print("\nStep 3: Normalizing features...")
            self.preprocessor.fit(split_info["train"]["X"])

            split_info["train"]["X"] = self.preprocessor.transform(
                split_info["train"]["X"]
            )
            split_info["val"]["X"] = self.preprocessor.transform(split_info["val"]["X"])
            split_info["test"]["X"] = self.preprocessor.transform(
                split_info["test"]["X"]
            )

            print("  ✅ Features normalized (fitted on training set)")
        else:
            print("Step 3: Normalization skipped")

        # Step 4: Save preprocessed data
        print("\nStep 4: Saving preprocessed data...")
        self._save_split_data(split_info, output_dir)

        # Save preprocessing metadata
        metadata = {
            "train_size": train_size,
            "val_size": val_size,
            "test_size": test_size,
            "normalized": normalize,
            "augmented": augment,
            "augmentation_factor": augmentation_factor,
            "random_state": self.random_state,
            "genre_mapping": genre_mapping,
            "num_classes": len(genre_mapping),
        }

        with open(output_dir / "preprocessing_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"  ✅ Saved to {output_dir}")

        # Save scaler
        self.preprocessor.save(output_dir / "scaler.pkl")
        print(f"  ✅ Scaler saved to {output_dir / 'scaler.pkl'}")

        self.split_info = split_info
        self.genre_mapping = genre_mapping

        print("\n✅ Data preprocessing complete!\n")

        return split_info, metadata

    def _save_split_data(self, split_info, output_dir):
        """Save split data to disk"""
        for split_name, split_data in split_info.items():
            np.save(output_dir / f"X_{split_name}.npy", split_data["X"])
            np.save(output_dir / f"y_{split_name}.npy", split_data["y"])


def main():
    """Example usage"""
    print("📊 Data Preprocessing Module\n")

    # Example: Load processed features and prepare for modeling
    try:
        X = np.load("data/processed/X_features.npy")
        y = np.load("data/processed/y_labels.npy")

        with open("data/processed/genre_mapping.json", "r") as f:
            genre_mapping = json.load(f)

        # Create pipeline and prepare data
        pipeline = DataPipeline(random_state=42)
        split_info, metadata = pipeline.prepare_data(
            X, y, genre_mapping, normalize=True, augment=True, augmentation_factor=2
        )

        print("✅ Data preparation complete!")

    except FileNotFoundError:
        print("⚠️  Feature files not found. Run feature extraction first.")


if __name__ == "__main__":
    main()
