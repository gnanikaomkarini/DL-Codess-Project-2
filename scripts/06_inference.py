"""
Inference and Prediction Module
Make predictions on new audio files
"""

import numpy as np
import librosa
from pathlib import Path
import json
from scripts.02_feature_extraction import AudioFeatureExtractor, FeatureDatasetBuilder
from scripts.03_data_preprocessing import DataPreprocessor
import tensorflow as tf


class GenrePredictor:
    """Make genre predictions on new audio files"""
    
    def __init__(self, model_path, scaler_path, genre_mapping_path):
        """
        Initialize predictor
        
        Args:
            model_path: path to trained model
            scaler_path: path to fitted scaler
            genre_mapping_path: path to genre mapping
        """
        self.model = tf.keras.models.load_model(str(model_path))
        
        self.scaler = DataPreprocessor()
        self.scaler.load(scaler_path)
        
        with open(genre_mapping_path, 'r') as f:
            self.genre_mapping = json.load(f)
        
        self.idx_to_genre = {v: k for k, v in self.genre_mapping.items()}
        self.feature_extractor = AudioFeatureExtractor()
        
        print("✅ Predictor initialized")
        print(f"   Model: {model_path}")
        print(f"   Scaler: {scaler_path}")
        print(f"   Genres: {len(self.genre_mapping)}")
    
    def predict_from_file(self, audio_file_path, return_top_k=3):
        """
        Predict genre from audio file
        
        Args:
            audio_file_path: path to audio file
            return_top_k: return top k predictions
        
        Returns:
            Dictionary with predictions
        """
        # Extract features
        features = self.feature_extractor.extract_all_features(audio_file_path)
        
        if features is None:
            return {
                'error': f'Could not load audio from {audio_file_path}',
                'file': str(audio_file_path)
            }
        
        # Aggregate features
        feature_vector, _ = self.feature_extractor.aggregate_features(features)
        
        # Normalize
        feature_vector = feature_vector.reshape(1, -1)
        feature_vector_normalized = self.scaler.transform(feature_vector)
        
        # Predict
        probabilities = self.model.predict(feature_vector_normalized, verbose=0)[0]
        predicted_class = np.argmax(probabilities)
        predicted_genre = self.idx_to_genre[predicted_class]
        confidence = probabilities[predicted_class]
        
        # Top k predictions
        top_k_indices = np.argsort(probabilities)[::-1][:return_top_k]
        top_k_predictions = [
            {
                'genre': self.idx_to_genre[idx],
                'confidence': float(probabilities[idx])
            }
            for idx in top_k_indices
        ]
        
        return {
            'file': str(audio_file_path),
            'predicted_genre': predicted_genre,
            'confidence': float(confidence),
            'top_k_predictions': top_k_predictions,
            'all_probabilities': {
                self.idx_to_genre[i]: float(p)
                for i, p in enumerate(probabilities)
            },
            'duration': features['duration']
        }
    
    def predict_batch(self, audio_folder_path, pattern='*.au'):
        """
        Predict genres for all audio files in a folder
        
        Args:
            audio_folder_path: path to folder containing audio files
            pattern: file pattern to match
        
        Returns:
            List of prediction results
        """
        folder = Path(audio_folder_path)
        audio_files = sorted(folder.glob(pattern))
        
        results = []
        
        for audio_file in audio_files:
            print(f"Processing {audio_file.name}...", end=' ')
            result = self.predict_from_file(str(audio_file))
            
            if 'error' not in result:
                print(f"✓ {result['predicted_genre']} ({result['confidence']:.2%})")
            else:
                print(f"✗ {result['error']}")
            
            results.append(result)
        
        return results
    
    def predict_with_confidence_scores(self, audio_file_path):
        """
        Get detailed confidence scores for all genres
        
        Args:
            audio_file_path: path to audio file
        
        Returns:
            Sorted list of (genre, confidence) tuples
        """
        result = self.predict_from_file(audio_file_path)
        
        if 'error' in result:
            return []
        
        probs = result['all_probabilities']
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_probs


class BatchProcessor:
    """Process multiple audio files efficiently"""
    
    def __init__(self, predictor, batch_size=32):
        self.predictor = predictor
        self.batch_size = batch_size
    
    def process_multiple_files(self, audio_files):
        """
        Process multiple files
        
        Args:
            audio_files: list of audio file paths
        
        Returns:
            Results dictionary with statistics
        """
        results = []
        
        for i, audio_file in enumerate(audio_files):
            result = self.predictor.predict_from_file(audio_file)
            results.append(result)
            
            if (i + 1) % self.batch_size == 0:
                print(f"Processed {i + 1}/{len(audio_files)} files")
        
        # Aggregate statistics
        successful = [r for r in results if 'error' not in r]
        
        genre_counts = {}
        for result in successful:
            genre = result['predicted_genre']
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        stats = {
            'total_files': len(audio_files),
            'successful': len(successful),
            'failed': len(results) - len(successful),
            'genre_distribution': genre_counts,
            'results': results
        }
        
        return stats


def demo_prediction():
    """Demo function to show prediction capabilities"""
    print("\n" + "="*70)
    print("GENRE PREDICTION - DEMO")
    print("="*70)
    
    print("\n📝 To use the predictor in your own code:\n")
    
    demo_code = '''
from scripts.06_inference import GenrePredictor

# Initialize predictor
predictor = GenrePredictor(
    model_path='models/best_model.h5',
    scaler_path='data/processed/scaler.pkl',
    genre_mapping_path='data/processed/genre_mapping.json'
)

# Single prediction
result = predictor.predict_from_file('path/to/audio.au')
print(f"Predicted genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Top 3 predictions: {result['top_k_predictions']}")

# Batch predictions
batch_results = predictor.predict_batch('path/to/audio/folder')

# Get confidence scores for all genres
scores = predictor.predict_with_confidence_scores('path/to/audio.au')
for genre, confidence in scores:
    print(f"{genre:15s}: {confidence:.2%}")
    '''
    
    print(demo_code)
    print("="*70 + "\n")


def main():
    """Main function"""
    demo_prediction()


if __name__ == "__main__":
    main()
