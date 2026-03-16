"""
Main Training Pipeline
Complete workflow for training the genre classification model
"""

import sys
import numpy as np
import json
from pathlib import Path

# Import custom modules
from scripts.01_data_acquisition import GTZANDatasetManager
from scripts.02_feature_extraction import AudioFeatureExtractor, FeatureDatasetBuilder
from scripts.03_data_preprocessing import DataPipeline
from scripts.04_model import GenreClassificationModel, ModelTrainer
from scripts.05_evaluation import ModelEvaluator, VisualizationTools


def main():
    """
    Complete training pipeline
    """

    print("\n" + "=" * 70)
    print("🎵 MUSIC GENRE CLASSIFICATION - TRAINING PIPELINE")
    print("=" * 70 + "\n")

    # =========================================================================
    # STEP 1: DATA ACQUISITION
    # =========================================================================
    print("STEP 1: Acquiring GTZAN Dataset")
    print("-" * 70)

    dataset_manager = GTZANDatasetManager(data_dir="data/raw")
    dataset_manager.download_dataset()

    stats_df = dataset_manager.explore_dataset()
    genre_files = dataset_manager.get_audio_files_by_genre()

    print("✅ Dataset ready!\n")

    # =========================================================================
    # STEP 2: FEATURE EXTRACTION
    # =========================================================================
    print("STEP 2: Extracting Audio Features")
    print("-" * 70)

    extractor = AudioFeatureExtractor(sr=22050, n_mfcc=13)
    builder = FeatureDatasetBuilder(extractor)

    X, y, genre_mapping, metadata = builder.build_dataset(
        genre_files, output_dir="data/processed", use_aggregated=True
    )

    print("✅ Features extracted!\n")

    # =========================================================================
    # STEP 3: DATA PREPROCESSING
    # =========================================================================
    print("STEP 3: Preprocessing Data")
    print("-" * 70)

    pipeline = DataPipeline(random_state=42)
    split_info, prep_metadata = pipeline.prepare_data(
        X,
        y,
        genre_mapping,
        train_size=0.7,
        val_size=0.15,
        test_size=0.15,
        normalize=True,
        augment=True,
        augmentation_factor=2,
        output_dir="data/processed",
    )

    print("✅ Data preprocessed!\n")

    # =========================================================================
    # STEP 4: MODEL ARCHITECTURE
    # =========================================================================
    print("STEP 4: Building Model Architecture")
    print("-" * 70)

    num_classes = len(genre_mapping)
    input_shape = (split_info["train"]["X"].shape[1],)

    print(f"Input shape: {input_shape}")
    print(f"Number of classes: {num_classes}")

    model = GenreClassificationModel(input_shape, num_classes)
    model.build_hybrid_model(name="MusicGenreClassifier")
    model.compile_model(optimizer="adam", loss="categorical_crossentropy")

    model.summary()
    model.plot_architecture(output_path="results/model_architecture.png")

    print("✅ Model built!\n")

    # =========================================================================
    # STEP 5: MODEL TRAINING
    # =========================================================================
    print("STEP 5: Training Model")
    print("-" * 70)

    trainer = ModelTrainer(model, split_info, genre_mapping)
    history, results = trainer.train_and_evaluate(
        epochs=100, batch_size=32, output_dir="models"
    )

    # Save model
    model.save("models/genre_classifier_final.h5")

    print("✅ Model trained!\n")

    # =========================================================================
    # STEP 6: VISUALIZATION
    # =========================================================================
    print("STEP 6: Creating Visualizations")
    print("-" * 70)

    Path("results").mkdir(exist_ok=True)

    # Training history
    VisualizationTools.plot_training_history(
        history, output_path="results/training_history.png"
    )

    # Predictions
    y_pred, probabilities = model.predict(split_info["test"]["X"])

    # Confusion matrix
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(split_info["test"]["y"], y_pred)
    VisualizationTools.plot_confusion_matrix(
        cm,
        {v: k for k, v in genre_mapping.items()},
        output_path="results/confusion_matrix.png",
    )

    # Per-class accuracy
    evaluator = ModelEvaluator(model, {v: k for k, v in genre_mapping.items()})
    metrics = evaluator.evaluate_predictions(
        split_info["test"]["X"], split_info["test"]["y"]
    )

    per_class_df = evaluator.analyze_per_class_performance(
        split_info["test"]["y"], metrics["y_pred"]
    )

    VisualizationTools.plot_per_class_accuracy(
        per_class_df, output_path="results/per_class_accuracy.png"
    )

    # Prediction confidence
    VisualizationTools.plot_prediction_confidence(
        metrics["probabilities"],
        split_info["test"]["y"],
        metrics["y_pred"],
        {v: k for k, v in genre_mapping.items()},
        output_path="results/prediction_confidence.png",
    )

    # Metrics summary
    VisualizationTools.plot_metrics_summary(
        metrics, output_path="results/metrics_summary.png"
    )

    # Print evaluation report
    evaluator.print_report(split_info["test"]["y"], metrics["y_pred"])

    print("✅ Visualizations created!\n")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nResults Summary:")
    print(f"  Test Accuracy:  {results['test_accuracy']:.4f}")
    print(f"  Test Loss:      {results['test_loss']:.4f}")
    print(f"  Epochs Trained: {results['epochs_trained']}")

    print(f"\nGenres Learned: {num_classes}")
    for genre, idx in sorted(genre_mapping.items(), key=lambda x: x[1]):
        print(f"  {idx:2d}. {genre}")

    print(f"\nOutput Files:")
    print(f"  ✓ Model:              models/genre_classifier_final.h5")
    print(f"  ✓ Scaler:             data/processed/scaler.pkl")
    print(f"  ✓ Genre Mapping:      data/processed/genre_mapping.json")
    print(f"  ✓ Training History:   results/training_history.png")
    print(f"  ✓ Confusion Matrix:   results/confusion_matrix.png")
    print(f"  ✓ Per-Class Accuracy: results/per_class_accuracy.png")
    print(f"  ✓ Prediction Results: results/*.png")

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
