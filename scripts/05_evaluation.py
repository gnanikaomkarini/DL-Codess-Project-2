"""
Model Evaluation and Visualization Module
Comprehensive analysis of model performance
"""

import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


class ModelEvaluator:
    """Evaluate model performance"""

    def __init__(self, model, idx_to_genre):
        self.model = model
        self.idx_to_genre = idx_to_genre

    def evaluate_predictions(self, X_test, y_true):
        """
        Evaluate model predictions on test set

        Args:
            X_test: test features
            y_true: true labels

        Returns:
            Dictionary with evaluation metrics
        """
        y_pred, probabilities = self.model.predict(X_test)

        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "y_pred": y_pred,
            "probabilities": probabilities,
        }

        return metrics

    def get_confusion_matrix(self, y_true, y_pred):
        """Generate confusion matrix"""
        return confusion_matrix(y_true, y_pred)

    def get_classification_report(self, y_true, y_pred):
        """Get detailed classification report"""
        genre_names = [self.idx_to_genre[i] for i in sorted(self.idx_to_genre.keys())]
        return classification_report(y_true, y_pred, target_names=genre_names)

    def analyze_per_class_performance(self, y_true, y_pred):
        """
        Analyze performance per class

        Returns:
            DataFrame with per-class metrics
        """
        num_classes = len(self.idx_to_genre)
        per_class_metrics = []

        for class_idx in range(num_classes):
            mask = y_true == class_idx

            if mask.sum() == 0:
                continue

            class_pred = y_pred[mask]
            correct = (class_pred == class_idx).sum()
            total = mask.sum()
            accuracy = correct / total if total > 0 else 0

            per_class_metrics.append(
                {
                    "Genre": self.idx_to_genre[class_idx],
                    "Samples": total,
                    "Correct": correct,
                    "Accuracy": accuracy,
                    "Incorrect": total - correct,
                }
            )

        import pandas as pd

        return pd.DataFrame(per_class_metrics)

    def print_report(self, y_true, y_pred):
        """Print evaluation report"""
        print("\n" + "=" * 70)
        print("MODEL EVALUATION REPORT")
        print("=" * 70)

        print("\nClassification Report:")
        print("-" * 70)
        print(self.get_classification_report(y_true, y_pred))

        print("\nPer-Class Performance:")
        print("-" * 70)
        print(self.analyze_per_class_performance(y_true, y_pred))

        print("=" * 70 + "\n")


class VisualizationTools:
    """Visualization tools for model analysis"""

    @staticmethod
    def plot_training_history(history, output_path="results/training_history.png"):
        """
        Plot training and validation loss/accuracy

        Args:
            history: training history object
            output_path: where to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss
        axes[0].plot(history.history["loss"], label="Training Loss", linewidth=2)
        axes[0].plot(history.history["val_loss"], label="Validation Loss", linewidth=2)
        axes[0].set_xlabel("Epoch", fontsize=12)
        axes[0].set_ylabel("Loss", fontsize=12)
        axes[0].set_title(
            "Training and Validation Loss", fontsize=14, fontweight="bold"
        )
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(
            history.history["accuracy"], label="Training Accuracy", linewidth=2
        )
        axes[1].plot(
            history.history["val_accuracy"], label="Validation Accuracy", linewidth=2
        )
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_ylabel("Accuracy", fontsize=12)
        axes[1].set_title(
            "Training and Validation Accuracy", fontsize=14, fontweight="bold"
        )
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()

    @staticmethod
    def plot_confusion_matrix(
        cm, idx_to_genre, output_path="results/confusion_matrix.png"
    ):
        """
        Plot confusion matrix

        Args:
            cm: confusion matrix
            idx_to_genre: mapping from index to genre name
            output_path: where to save the plot
        """
        genre_names = [idx_to_genre[i] for i in sorted(idx_to_genre.keys())]

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=genre_names,
            yticklabels=genre_names,
            cbar_kws={"label": "Number of Predictions"},
        )
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.title(
            "Confusion Matrix - Genre Classification", fontsize=14, fontweight="bold"
        )
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()

    @staticmethod
    def plot_per_class_accuracy(
        per_class_df, output_path="results/per_class_accuracy.png"
    ):
        """
        Plot per-class accuracy

        Args:
            per_class_df: DataFrame with per-class metrics
            output_path: where to save the plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(per_class_df))
        width = 0.35

        bars1 = ax.bar(
            x - width / 2,
            per_class_df["Correct"],
            width,
            label="Correct",
            color="steelblue",
            alpha=0.8,
        )
        bars2 = ax.bar(
            x + width / 2,
            per_class_df["Incorrect"],
            width,
            label="Incorrect",
            color="coral",
            alpha=0.8,
        )

        ax.set_xlabel("Genre", fontsize=12)
        ax.set_ylabel("Number of Predictions", fontsize=12)
        ax.set_title("Per-Class Prediction Accuracy", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(per_class_df["Genre"], rotation=45, ha="right")
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        for bar in bars2:
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{int(height)}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()

    @staticmethod
    def plot_prediction_confidence(
        probabilities,
        y_true,
        y_pred,
        idx_to_genre,
        output_path="results/prediction_confidence.png",
    ):
        """
        Plot prediction confidence distribution

        Args:
            probabilities: model prediction probabilities
            y_true: true labels
            y_pred: predicted labels
            idx_to_genre: genre mapping
            output_path: where to save the plot
        """
        max_probs = np.max(probabilities, axis=1)
        correct_mask = y_true == y_pred

        plt.figure(figsize=(12, 6))

        plt.hist(
            max_probs[correct_mask],
            bins=30,
            alpha=0.7,
            label="Correct Predictions",
            color="green",
            edgecolor="black",
        )
        plt.hist(
            max_probs[~correct_mask],
            bins=30,
            alpha=0.7,
            label="Incorrect Predictions",
            color="red",
            edgecolor="black",
        )

        plt.xlabel("Prediction Confidence", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.title(
            "Distribution of Prediction Confidence", fontsize=14, fontweight="bold"
        )
        plt.legend(fontsize=11)
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()

    @staticmethod
    def plot_metrics_summary(metrics_dict, output_path="results/metrics_summary.png"):
        """
        Plot overall metrics summary

        Args:
            metrics_dict: dictionary with accuracy, precision, recall, f1
            output_path: where to save the plot
        """
        metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
        values = [
            metrics_dict["accuracy"],
            metrics_dict["precision"],
            metrics_dict["recall"],
            metrics_dict["f1_score"],
        ]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(
            metrics,
            values,
            color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"],
            alpha=0.8,
            edgecolor="black",
            linewidth=1.5,
        )

        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Model Performance Metrics", fontsize=14, fontweight="bold")
        ax.set_ylim([0, 1])
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
        plt.show()


def main():
    """Example usage"""
    print("📊 Model Evaluation Module\n")
    print("This module provides comprehensive evaluation and visualization tools.")


if __name__ == "__main__":
    main()
