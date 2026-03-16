# 🎵 Quick Reference Guide

## Installation

```bash
# Clone repository (already initialized)
cd /home/gnanika/Downloads/DL-Codess-Project-2

# Install dependencies
pip install -r requirements.txt
```

## Running the Project

### Option 1: Quick Start (Recommended)
```bash
# Run entire pipeline with one command
python quickstart.py
```

### Option 2: Step-by-Step
```bash
# Run specific pipeline modules
python scripts/01_data_acquisition.py    # Download & explore data
python scripts/02_feature_extraction.py  # Extract audio features
python scripts/03_data_preprocessing.py  # Prepare data
python scripts/04_model.py               # Build model
python scripts/train.py                  # Train model
python scripts/05_evaluation.py          # Evaluate results
```

### Option 3: Make Predictions
```bash
# Predict on single file
python predict.py path/to/song.au

# Batch predictions
python predict.py --batch ./audio_folder/

# Show usage examples
python predict.py --demo
```

---

## Project Structure at a Glance

```
scripts/
├── 01_data_acquisition.py      # GTZANDatasetManager
├── 02_feature_extraction.py    # AudioFeatureExtractor, FeatureDatasetBuilder
├── 03_data_preprocessing.py    # DataPipeline, DataPreprocessor, DataAugmentation
├── 04_model.py                 # GenreClassificationModel, ModelTrainer
├── 05_evaluation.py            # ModelEvaluator, VisualizationTools
├── 06_inference.py             # GenrePredictor, BatchProcessor
└── train.py                    # Complete training orchestration

quickstart.py                   # Main entry point
predict.py                      # Inference demo
requirements.txt                # Dependencies
README.md                       # Full documentation
PROJECT_SUMMARY.md              # Detailed summary
```

---

## Key Classes & Methods

### Data Acquisition
```python
from scripts.01_data_acquisition import GTZANDatasetManager

manager = GTZANDatasetManager()
manager.download_dataset()
manager.explore_dataset()
genre_files = manager.get_audio_files_by_genre()
```

### Feature Extraction
```python
from scripts.02_feature_extraction import AudioFeatureExtractor, FeatureDatasetBuilder

extractor = AudioFeatureExtractor()
features = extractor.extract_all_features('song.au')

builder = FeatureDatasetBuilder()
X, y, genre_mapping, metadata = builder.build_dataset(genre_files)
```

### Data Preprocessing
```python
from scripts.03_data_preprocessing import DataPipeline

pipeline = DataPipeline()
split_info, metadata = pipeline.prepare_data(
    X, y, genre_mapping,
    normalize=True,
    augment=True,
    augmentation_factor=2
)
```

### Model Training
```python
from scripts.04_model import GenreClassificationModel, ModelTrainer

model = GenreClassificationModel(input_shape, num_classes)
model.build_hybrid_model()
model.compile_model()

trainer = ModelTrainer(model, split_info, genre_mapping)
history, results = trainer.train_and_evaluate()
```

### Evaluation
```python
from scripts.05_evaluation import ModelEvaluator, VisualizationTools

evaluator = ModelEvaluator(model, idx_to_genre)
metrics = evaluator.evaluate_predictions(X_test, y_test)

VisualizationTools.plot_confusion_matrix(cm, idx_to_genre)
VisualizationTools.plot_training_history(history)
```

### Inference
```python
from scripts.06_inference import GenrePredictor

predictor = GenrePredictor(
    model_path='models/genre_classifier_final.h5',
    scaler_path='data/processed/scaler.pkl',
    genre_mapping_path='data/processed/genre_mapping.json'
)

# Single prediction
result = predictor.predict_from_file('song.au')
print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch predictions
results = predictor.predict_batch('audio_folder/')

# Get all probabilities
scores = predictor.predict_with_confidence_scores('song.au')
```

---

## Expected Output Files

After training:

```
data/processed/
├── X_train.npy              # Training features
├── y_train.npy              # Training labels
├── X_val.npy                # Validation features
├── y_val.npy                # Validation labels
├── X_test.npy               # Test features
├── y_test.npy               # Test labels
├── scaler.pkl               # Feature normalizer
├── genre_mapping.json       # Genre indices
└── preprocessing_metadata.json

models/
├── best_model.h5            # Best checkpoint
├── genre_classifier_final.h5 # Final model
├── results.json             # Training metrics
└── logs/                    # TensorBoard logs

results/
├── training_history.png
├── confusion_matrix.png
├── per_class_accuracy.png
├── prediction_confidence.png
├── metrics_summary.png
└── dataset_distribution.png
```

---

## Configuration Options

### Change Model Architecture
Edit `scripts/04_model.py` in training script:
```python
# Option 1: Dense model (default)
model.build_hybrid_model()

# Option 2: 1D Convolution
model.build_cnn_1d()

# Option 3: 2D Convolution for spectrograms
model.build_cnn_2d_for_spectrogram((128, time_steps, 1))
```

### Adjust Training Parameters
Edit `scripts/train.py`:
```python
trainer.train_and_evaluate(
    epochs=100,          # Number of epochs
    batch_size=32        # Batch size
)
```

### Feature Extraction Settings
Edit `scripts/02_feature_extraction.py`:
```python
class AudioFeatureExtractor:
    SR = 22050           # Sample rate (Hz)
    N_MFCC = 13         # MFCC coefficients
    N_FFT = 2048        # FFT size
    HOP_LENGTH = 512    # Frame advance
    N_MELS = 128        # Mel bands
```

### Data Augmentation
Edit `scripts/03_data_preprocessing.py`:
```python
pipeline.prepare_data(
    X, y, genre_mapping,
    augment=True,              # Enable augmentation
    augmentation_factor=3      # Expand data by 3x
)
```

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'tensorflow'"
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### "Memory Error" during training
**Solution:** Reduce batch size or augmentation factor
```bash
python quickstart.py --batch-size 16
```

### Model not improving (loss plateauing)
**Solution:** 
- Increase learning rate decay
- Use more augmentation
- Train longer (increase epochs)
- Try different architecture

### Audio file format not supported
**Solution:** Convert to WAV/MP3 using ffmpeg
```bash
ffmpeg -i song.m4a song.wav
```

---

## Performance Tips

### Speed Up Training
1. Use GPU: Install `tensorflow[and-cuda]`
2. Reduce data: Use fewer augmentation samples
3. Smaller model: Reduce layer sizes in `04_model.py`

### Improve Accuracy
1. More data: Increase augmentation factor
2. Longer training: Set higher epochs
3. Better features: Extract more audio features
4. Transfer learning: Fine-tune pre-trained model

### Reduce Memory Usage
1. Smaller batch size: `--batch-size 16`
2. Reduce MFCC coefficients: Change `N_MFCC=10` in feature extraction
3. Process in batches: Use `BatchProcessor`

---

## Deployment

### Create Flask API
```python
from flask import Flask, request
from scripts.06_inference import GenrePredictor

app = Flask(__name__)
predictor = GenrePredictor(...)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['audio']
    file.save('temp.au')
    result = predictor.predict_from_file('temp.au')
    return result

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0')
```

### Docker Deployment
```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "predict.py", "--demo"]
```

### Mobile (TensorFlow Lite)
```python
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

---

## Key Hyperparameters

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| Epochs | 100 | 50-200 | Training duration, overfitting risk |
| Batch Size | 32 | 16-64 | Memory usage, training stability |
| Learning Rate | Adam default | Auto-decay | Convergence speed |
| Dropout | 0.3-0.5 | 0.1-0.7 | Overfitting prevention |
| Augmentation Factor | 2 | 1-5 | Training data size |
| MFCC Coefficients | 13 | 10-20 | Feature detail |
| Mel Bands | 128 | 64-256 | Frequency resolution |

---

## Genres Supported (GTZAN)

1. Blues
2. Classical
3. Country
4. Disco
5. Hiphop
6. Jazz
7. Metal
8. Pop
9. Reggae
10. Rock

---

## Useful Resources

### Audio Processing
- Librosa Docs: https://librosa.org/
- Audio Features: https://www.youtube.com/watch?v=iCwMQJnUeS4

### Deep Learning
- TensorFlow Guide: https://www.tensorflow.org/tutorials
- Keras Documentation: https://keras.io/

### Music Classification
- GTZAN Dataset: http://marsyas.info/download/datasets/
- Music Information Retrieval: https://en.wikipedia.org/wiki/Music_information_retrieval

---

## Common Commands

```bash
# Training
python quickstart.py                    # Full training
python quickstart.py --epochs 50        # Fewer epochs
python scripts/train.py                 # Direct pipeline

# Inference
python predict.py song.au               # Single file
python predict.py --batch ./songs/      # Multiple files
python predict.py --demo                # Show examples

# Monitoring
tensorboard --logdir=models/logs         # View training
ls results/                              # See visualizations

# Cleanup
rm -rf data/raw/genres/                 # Remove data
rm models/*.h5                          # Remove models
rm -rf data/processed/*.npy             # Remove features
```

---

## Need Help?

1. **Read README.md** - Comprehensive guide
2. **Check PROJECT_SUMMARY.md** - Detailed overview
3. **Review code comments** - Well-documented
4. **Run examples** - See `main()` in each module
5. **Check docstrings** - Use `help(ClassName)`

---

**Happy Genre Classification! 🎵**

Last Updated: March 16, 2026
