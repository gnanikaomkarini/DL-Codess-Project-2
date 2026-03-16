"""
Deep Learning Model Architecture
CNN-based genre classification model
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt


class GenreClassificationModel:
    """CNN model for music genre classification"""

    def __init__(self, input_shape, num_classes):
        """
        Initialize model

        Args:
            input_shape: tuple of input dimensions (features,)
            num_classes: number of genres
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None

    def build_cnn_1d(self, name="CNN_1D"):
        """
        Build 1D CNN model for feature vectors

        Args:
            name: model name

        Returns:
            Compiled keras model
        """
        model = models.Sequential(
            [
                # Input layer
                layers.Input(shape=self.input_shape),
                # Reshape to 3D for Conv1D
                layers.Reshape((self.input_shape[0], 1)),
                # Block 1
                layers.Conv1D(64, 3, padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),
                # Block 2
                layers.Conv1D(128, 3, padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),
                # Block 3
                layers.Conv1D(256, 3, padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling1D(2),
                layers.Dropout(0.3),
                # Global Average Pooling
                layers.GlobalAveragePooling1D(),
                # Dense layers
                layers.Dense(256, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                layers.Dense(128, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                # Output layer
                layers.Dense(self.num_classes, activation="softmax"),
            ],
            name=name,
        )

        return model

    def build_cnn_2d_for_spectrogram(
        self, spectrogram_shape, name="CNN_2D_Spectrogram"
    ):
        """
        Build 2D CNN model for spectrograms

        Args:
            spectrogram_shape: tuple of (height, width, channels)
            name: model name

        Returns:
            Compiled keras model
        """
        model = models.Sequential(
            [
                # Input layer
                layers.Input(shape=spectrogram_shape),
                # Block 1
                layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Block 2
                layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Block 3
                layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Block 4
                layers.Conv2D(512, (3, 3), padding="same", activation="relu"),
                layers.BatchNormalization(),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                # Global Average Pooling
                layers.GlobalAveragePooling2D(),
                # Dense layers
                layers.Dense(512, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(256, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                # Output layer
                layers.Dense(self.num_classes, activation="softmax"),
            ],
            name=name,
        )

        return model

    def build_hybrid_model(self, name="Hybrid_CNN"):
        """
        Build hybrid model combining dense feature input

        Args:
            name: model name

        Returns:
            Compiled keras model
        """
        model = models.Sequential(
            [
                # Input layer
                layers.Input(shape=self.input_shape),
                # Dense layers for feature processing
                layers.Dense(512, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(256, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(128, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(64, activation="relu"),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                # Output layer
                layers.Dense(self.num_classes, activation="softmax"),
            ],
            name=name,
        )

        return model

    def compile_model(
        self, optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
    ):
        """Compile the model"""
        self.model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

    def get_callbacks(self, model_dir="models", patience=15, reduce_lr_patience=5):
        """Create training callbacks"""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1,
            ),
            # Model checkpoint
            ModelCheckpoint(
                str(model_dir / "best_model.h5"),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
            # TensorBoard logging
            keras.callbacks.TensorBoard(
                log_dir=str(model_dir / "logs"), histogram_freq=1
            ),
        ]

        return callbacks

    def train(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=100,
        batch_size=32,
        callbacks=None,
        verbose=1,
    ):
        """
        Train the model

        Args:
            X_train, y_train: training data
            X_val, y_val: validation data
            epochs: number of epochs
            batch_size: batch size
            callbacks: list of callbacks
            verbose: verbosity level

        Returns:
            Training history
        """
        # Convert labels to one-hot encoding
        y_train_encoded = keras.utils.to_categorical(y_train, self.num_classes)
        y_val_encoded = keras.utils.to_categorical(y_val, self.num_classes)

        self.history = self.model.fit(
            X_train,
            y_train_encoded,
            validation_data=(X_val, y_val_encoded),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks or [],
            verbose=verbose,
        )

        return self.history

    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set

        Returns:
            Loss and accuracy
        """
        y_test_encoded = keras.utils.to_categorical(y_test, self.num_classes)
        loss, accuracy = self.model.evaluate(X_test, y_test_encoded, verbose=0)
        return loss, accuracy

    def predict(self, X):
        """
        Make predictions

        Args:
            X: input features

        Returns:
            Predicted class indices and probabilities
        """
        predictions = self.model.predict(X, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        return predicted_classes, predictions

    def save(self, path):
        """Save model"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
        print(f"Model saved to {path}")

    def load(self, path):
        """Load model"""
        self.model = keras.models.load_model(str(path))
        print(f"Model loaded from {path}")

    def summary(self):
        """Print model summary"""
        if self.model is None:
            print("Model not built yet!")
            return
        self.model.summary()

    def plot_architecture(self, output_path="results/model_architecture.png"):
        """Plot model architecture"""
        if self.model is None:
            print("Model not built yet!")
            return

        keras.utils.plot_model(
            self.model,
            to_file=output_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            dpi=100,
        )
        print(f"Architecture diagram saved to {output_path}")


class ModelTrainer:
    """Helper class to manage model training workflow"""

    def __init__(self, model, split_info, genre_mapping):
        self.model = model
        self.split_info = split_info
        self.genre_mapping = genre_mapping
        self.idx_to_genre = {v: k for k, v in genre_mapping.items()}

    def train_and_evaluate(self, epochs=100, batch_size=32, output_dir="models"):
        """
        Complete training and evaluation workflow

        Args:
            epochs: number of epochs
            batch_size: batch size
            output_dir: output directory

        Returns:
            Training history and evaluation results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Get callbacks
        callbacks = self.model.get_callbacks(model_dir=output_dir)

        # Training
        print("🚀 Starting model training...\n")
        history = self.model.train(
            self.split_info["train"]["X"],
            self.split_info["train"]["y"],
            self.split_info["val"]["X"],
            self.split_info["val"]["y"],
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
        )

        # Evaluation
        print("\n📊 Evaluating on test set...")
        test_loss, test_accuracy = self.model.evaluate(
            self.split_info["test"]["X"], self.split_info["test"]["y"]
        )

        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")

        # Save results
        results = {
            "test_loss": float(test_loss),
            "test_accuracy": float(test_accuracy),
            "epochs_trained": len(history.history["loss"]),
            "genre_mapping": self.genre_mapping,
        }

        with open(output_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

        return history, results


def main():
    """Example usage"""
    print("🎵 Genre Classification Model\n")

    # Example dimensions
    input_shape = (255,)  # 255 aggregated features
    num_classes = 10  # 10 genres

    # Create model
    model = GenreClassificationModel(input_shape, num_classes)
    model.build_hybrid_model()
    model.compile_model()
    model.summary()


if __name__ == "__main__":
    main()
