#!/usr/bin/env python3
"""
Prediction Demo Script
Make genre predictions on audio files

Usage:
    python predict.py <audio_file>              # Single prediction
    python predict.py --batch <folder>          # Batch predictions
    python predict.py --demo                    # Run demo
"""

import argparse
import sys
from pathlib import Path


def single_prediction(audio_file):
    """Predict genre for a single file"""
    from scripts.06_inference import GenrePredictor
    
    # Check model exists
    model_path = Path('models/genre_classifier_final.h5')
    if not model_path.exists():
        print("❌ Model not found. Train the model first: python quickstart.py")
        return
    
    try:
        predictor = GenrePredictor(
            model_path='models/genre_classifier_final.h5',
            scaler_path='data/processed/scaler.pkl',
            genre_mapping_path='data/processed/genre_mapping.json'
        )
        
        result = predictor.predict_from_file(audio_file, return_top_k=5)
        
        if 'error' in result:
            print(f"❌ {result['error']}")
            return
        
        print("\n" + "="*70)
        print(f"File: {result['file']}")
        print(f"Duration: {result['duration']:.2f} seconds")
        print("="*70)
        print(f"\n✓ Predicted Genre: {result['predicted_genre'].upper()}")
        print(f"  Confidence: {result['confidence']:.2%}\n")
        
        print("Top 5 Predictions:")
        print("-" * 70)
        for i, pred in enumerate(result['top_k_predictions'], 1):
            bar_length = int(pred['confidence'] * 40)
            bar = '█' * bar_length + '░' * (40 - bar_length)
            print(f"{i}. {pred['genre']:12s} {bar} {pred['confidence']:.2%}")
        
        print("\n" + "="*70 + "\n")
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        import traceback
        traceback.print_exc()


def batch_predictions(folder):
    """Predict genres for all audio files in a folder"""
    from scripts.06_inference import GenrePredictor
    
    # Check model exists
    model_path = Path('models/genre_classifier_final.h5')
    if not model_path.exists():
        print("❌ Model not found. Train the model first: python quickstart.py")
        return
    
    try:
        predictor = GenrePredictor(
            model_path='models/genre_classifier_final.h5',
            scaler_path='data/processed/scaler.pkl',
            genre_mapping_path='data/processed/genre_mapping.json'
        )
        
        results = predictor.predict_batch(folder, pattern='*.au')
        
        # Summary
        successful = [r for r in results if 'error' not in r]
        genre_counts = {}
        
        for result in successful:
            genre = result['predicted_genre']
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        print("\n" + "="*70)
        print(f"Processed {len(successful)}/{len(results)} files successfully")
        print("="*70)
        
        print("\nGenre Distribution:")
        for genre in sorted(genre_counts.keys()):
            count = genre_counts[genre]
            percentage = (count / len(successful)) * 100
            bar_length = int(percentage / 2)
            bar = '█' * bar_length
            print(f"{genre:12s}: {bar} {count:3d} ({percentage:5.1f}%)")
        
        print("\n" + "="*70 + "\n")
        
    except Exception as e:
        print(f"❌ Error during batch prediction: {e}")
        import traceback
        traceback.print_exc()


def demo():
    """Run demo predictions"""
    print("\n" + "="*70)
    print("🎵 GENRE PREDICTION DEMO")
    print("="*70 + "\n")
    
    print("""
This demo shows how to use the trained model for predictions.

After training with 'python quickstart.py', you can:

1. Predict single file:
   python predict.py path/to/song.au

2. Predict batch (folder):
   python predict.py --batch path/to/audio/folder

3. Get predictions programmatically:
   
   from scripts.06_inference import GenrePredictor
   
   predictor = GenrePredictor(
       model_path='models/genre_classifier_final.h5',
       scaler_path='data/processed/scaler.pkl',
       genre_mapping_path='data/processed/genre_mapping.json'
   )
   
   # Single file
   result = predictor.predict_from_file('song.au')
   print(f"Genre: {result['predicted_genre']}")
   print(f"Confidence: {result['confidence']:.2%}")
   
   # Batch processing
   results = predictor.predict_batch('audio_folder')
   
   # Get all genre probabilities
   scores = predictor.predict_with_confidence_scores('song.au')
   for genre, confidence in scores:
       print(f"{genre}: {confidence:.2%}")

Note: Train the model first by running:
      python quickstart.py

""")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Music Genre Prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python predict.py song.au                   # Single prediction
  python predict.py --batch ./songs/          # Batch prediction
  python predict.py --demo                    # Show demo
        '''
    )
    parser.add_argument('file', nargs='?', help='Audio file to predict')
    parser.add_argument('--batch', help='Process all files in folder')
    parser.add_argument('--demo', action='store_true', help='Show demo')
    
    args = parser.parse_args()
    
    if args.demo:
        demo()
    elif args.batch:
        batch_predictions(args.batch)
    elif args.file:
        single_prediction(args.file)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
