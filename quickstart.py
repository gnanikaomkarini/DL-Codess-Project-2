#!/usr/bin/env python3
"""
Quick Start Script - Run the complete training pipeline with one command

Usage:
    python quickstart.py [--skip-download] [--epochs 100] [--batch-size 32]

Options:
    --skip-download    Skip dataset download (use existing)
    --epochs          Number of training epochs (default: 100)
    --batch-size      Batch size for training (default: 32)
"""

import argparse
import sys
from pathlib import Path


def setup_directories():
    """Create necessary directories"""
    dirs = ["data/raw", "data/processed", "models", "results", "notebooks"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("✓ Directories created")


def check_dependencies():
    """Check if all required packages are installed"""
    required = [
        "tensorflow",
        "librosa",
        "numpy",
        "pandas",
        "sklearn",
        "matplotlib",
        "seaborn",
    ]

    missing = []
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print(f"Install with: pip install -r requirements.txt")
        return False

    print("✓ All dependencies installed")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Music Genre Classification - Quick Start",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quickstart.py                    # Run with defaults
  python quickstart.py --epochs 50        # Train for 50 epochs
  python quickstart.py --skip-download    # Skip downloading dataset
        """,
    )
    parser.add_argument(
        "--skip-download", action="store_true", help="Skip dataset download"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training (default: 32)",
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🎵 MUSIC GENRE CLASSIFICATION - QUICK START")
    print("=" * 70 + "\n")

    # Setup
    setup_directories()
    if not check_dependencies():
        sys.exit(1)

    print("\n" + "-" * 70)
    print("Starting training pipeline...")
    print("-" * 70 + "\n")

    # Import and run training
    try:
        from scripts.train import main as train_main

        train_main()
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Check results in 'results/' directory")
    print("2. View model performance in 'results/metrics_summary.png'")
    print("3. Use the model with: python predict.py <audio_file>")
    print("\n")


if __name__ == "__main__":
    main()
