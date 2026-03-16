# 🎵 Music Genre Classification using Deep Learning

A complete deep learning solution for automatic music genre classification from audio clips using MFCCs and neural networks.

## Problem Statement

Music streaming platforms host millions of songs across different genres. Manually tagging every track is slow and inconsistent. This project implements an automated solution to predict song genres from audio clips using deep learning.

**Key Challenges:**
- Audio data is complex and high-dimensional
- Genre boundaries can be subjective
- Need to capture temporal and spectral characteristics
- Must handle diverse audio qualities and formats

**Solution:** Train a CNN-based deep learning model on the GTZAN dataset to learn genre patterns from audio features.

---

## 📋 Project Structure

```
DL-Codess-Project-2/
├── data/
│   ├── raw/                          # Raw audio files (GTZAN dataset)
│   │   └── genres/                   # Genre folders with .au files
│   └── processed/                    # Processed features
│       ├── X_train.npy              # Training features
│       ├── y_train.npy              # Training labels
│       ├── X_val.npy                # Validation features
│       ├── y_val.npy                # Validation labels
│       ├── X_test.npy               # Test features
│       ├── y_test.npy               # Test labels
│       ├── scaler.pkl               # Feature normalizer
│       ├── genre_mapping.json       # Genre index mapping
│       └── preprocessing_metadata.json
├── models/
│   ├── best_model.h5               # Best model checkpoint
│   ├── genre_classifier_final.h5   # Final trained model
│   ├── results.json                # Training results
│   └── logs/                       # TensorBoard logs
├── results/
│   ├── training_history.png        # Loss/accuracy curves
│   ├── confusion_matrix.png        # Confusion matrix heatmap
│   ├── per_class_accuracy.png      # Per-genre performance
│   ├── prediction_confidence.png   # Confidence distribution
│   ├── metrics_summary.png         # Overall metrics
│   ├── dataset_distribution.png    # Genre distribution
│   └── sample_features.png         # Example audio features
├── scripts/
│   ├── 01_data_acquisition.py      # Download & explore GTZAN
│   ├── 02_feature_extraction.py    # Extract MFCC & Spectrograms
│   ├── 03_data_preprocessing.py    # Normalize & split data
│   ├── 04_model.py                 # Model architecture
│   ├── 05_evaluation.py            # Evaluation & visualization
│   ├── 06_inference.py             # Prediction on new files
│   ├── train.py                    # Complete training pipeline
│   └── __init__.py
├── notebooks/
│   └── exploration.ipynb           # Interactive exploration
├── requirements.txt
├── README.md                       # This file
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key Libraries:**
- **TensorFlow/Keras** - Deep learning framework
- **Librosa** - Audio processing
- **NumPy, Pandas** - Data handling
- **Scikit-learn** - Machine learning utilities
- **Matplotlib, Seaborn** - Visualization

### 2. Download GTZAN Dataset

The GTZAN dataset will be automatically downloaded during training. It contains:
- **1000 audio clips** (30 seconds each)
- **10 genres**: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
- Balanced distribution (100 files per genre)

### 3. Train the Model

```bash
python scripts/train.py
```

This single command runs the complete pipeline:
1. Downloads GTZAN dataset
2. Extracts audio features (MFCC, Spectrogram, etc.)
3. Prepares training/validation/test splits
4. Builds and trains the CNN model
5. Evaluates performance
6. Creates comprehensive visualizations

**Expected time:** 10-30 minutes depending on hardware

### 4. Make Predictions

```python
from scripts.inference import GenrePredictor

# Initialize
predictor = GenrePredictor(
    model_path='models/genre_classifier_final.h5',
    scaler_path='data/processed/scaler.pkl',
    genre_mapping_path='data/processed/genre_mapping.json'
)

# Predict single file
result = predictor.predict_from_file('path/to/audio.au')
print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")

# Batch predictions
results = predictor.predict_batch('path/to/audio/folder')
```

---

## 📊 Model Architecture

### Feature Engineering

**MFCC (Mel-Frequency Cepstral Coefficients):**
- Mimics human auditory perception
- 13 coefficients extracted per frame
- Captures spectral characteristics

**Mel-Spectrogram:**
- Time-frequency representation
- 128 mel bands
- Shows energy distribution across frequencies

**Aggregation:**
- Mean and standard deviation per feature
- Creates fixed-size feature vectors
- Enables neural network processing

### Neural Network

**Hybrid CNN Architecture:**
```
Input Layer (255 aggregated features)
    ↓
Dense(512) + BatchNorm + Dropout(0.3)
    ↓
Dense(256) + BatchNorm + Dropout(0.3)
    ↓
Dense(128) + BatchNorm + Dropout(0.3)
    ↓
Dense(64) + BatchNorm + Dropout(0.3)
    ↓
Output Dense(10, softmax) for 10 genres
```

**Key Components:**
- **Dense Layers** - Learn genre-specific patterns
- **Batch Normalization** - Stabilize training
- **Dropout** - Prevent overfitting
- **Softmax** - Multi-class probability distribution

### Training Configuration

- **Loss Function:** Categorical Cross-Entropy
- **Optimizer:** Adam
- **Learning Rate:** Adaptive with exponential decay
- **Batch Size:** 32
- **Epochs:** 100 (with early stopping)
- **Data Augmentation:** Applied to training set (pitch shift, time stretch, noise)

---

## 📈 Expected Performance

**On GTZAN Dataset:**
- **Test Accuracy:** ~75-85%
- **Per-Genre Accuracy:** Variable (some genres more distinct)

**Key Observations:**
- Classical music: High accuracy (distinctive characteristics)
- Jazz vs Blues: Often confused (similar instrumentation)
- Pop vs Rock: Similar modern production styles
- Hiphop: Distinctive rhythm patterns → high accuracy

---

## 🔍 Detailed Workflow

### Step 1: Data Acquisition (01_data_acquisition.py)

```python
from scripts.data_acquisition import GTZANDatasetManager

manager = GTZANDatasetManager()
manager.download_dataset()  # ~1.2 GB download
manager.explore_dataset()   # View statistics
```

**Outputs:**
- Dataset organized by genre
- Statistics and distribution plots
- Audio properties analysis

### Step 2: Feature Extraction (02_feature_extraction.py)

```python
from scripts.feature_extraction import FeatureDatasetBuilder

builder = FeatureDatasetBuilder()
X, y, genre_mapping, metadata = builder.build_dataset(
    genre_files,
    output_dir='data/processed'
)
```

**Extracts:**
- MFCC coefficients (13 per frame)
- Mel-spectrogram
- Zero-crossing rate
- Spectral centroid
- RMS energy

**Output:** Feature matrices saved as NumPy arrays

### Step 3: Data Preprocessing (03_data_preprocessing.py)

```python
from scripts.data_preprocessing import DataPipeline

pipeline = DataPipeline()
split_info, metadata = pipeline.prepare_data(
    X, y, genre_mapping,
    normalize=True,
    augment=True,
    augmentation_factor=2
)
```

**Operations:**
- Stratified train/val/test split (70/15/15)
- Feature normalization (StandardScaler)
- Data augmentation with 3 techniques:
  - Time shifting (temporal variation)
  - Feature scaling (volume variation)
  - Gaussian noise (robustness)

### Step 4: Model Training (04_model.py)

```python
from scripts.model import GenreClassificationModel, ModelTrainer

model = GenreClassificationModel(input_shape, num_classes)
model.build_hybrid_model()
model.compile_model()

trainer = ModelTrainer(model, split_info, genre_mapping)
history, results = trainer.train_and_evaluate()
```

**Monitors:**
- Training and validation loss
- Training and validation accuracy
- Early stopping on validation loss
- Learning rate scheduling

### Step 5: Evaluation (05_evaluation.py)

```python
from scripts.evaluation import ModelEvaluator, VisualizationTools

evaluator = ModelEvaluator(model, idx_to_genre)
metrics = evaluator.evaluate_predictions(X_test, y_test)

VisualizationTools.plot_confusion_matrix(cm, idx_to_genre)
VisualizationTools.plot_training_history(history)
```

**Metrics:**
- Overall accuracy
- Per-class accuracy
- Precision, Recall, F1-Score
- Confusion matrix analysis
- Prediction confidence distribution

### Step 6: Inference (06_inference.py)

```python
from scripts.inference import GenrePredictor

predictor = GenrePredictor(
    model_path='models/genre_classifier_final.h5',
    scaler_path='data/processed/scaler.pkl',
    genre_mapping_path='data/processed/genre_mapping.json'
)

result = predictor.predict_from_file('song.au')
```

**Returns:**
- Predicted genre
- Confidence score
- Top-K predictions
- Probability for each genre

---

## 🎯 Key Features

### ✅ Comprehensive Pipeline
- Automated data acquisition and preprocessing
- Complete feature engineering
- End-to-end training workflow
- Extensive evaluation metrics

### ✅ Visualization Tools
- Training curves (loss/accuracy)
- Confusion matrix heatmap
- Per-class performance comparison
- Prediction confidence analysis
- Feature visualization

### ✅ Production-Ready
- Model checkpointing
- Scalable data preprocessing
- Inference optimized for single files and batches
- Reproducible with fixed random seeds

### ✅ Educational Value
- Clear code structure with documentation
- Modular design for easy modification
- Comments explaining technical concepts
- Example usage in every module

---

## 🔧 Configuration & Customization

### Modify Feature Extraction

Edit `scripts/02_feature_extraction.py`:
```python
class AudioFeatureExtractor:
    SR = 22050           # Sample rate
    N_MFCC = 13         # MFCC coefficients
    N_FFT = 2048        # FFT window size
    N_MELS = 128        # Mel bands
```

### Customize Model Architecture

In `scripts/04_model.py`:
```python
# Choose different architecture
model.build_cnn_1d()          # 1D convolution
model.build_cnn_2d_for_spectrogram()  # 2D convolution
model.build_hybrid_model()    # Dense layers (default)
```

### Adjust Training Parameters

In `scripts/train.py`:
```python
trainer.train_and_evaluate(
    epochs=100,           # Number of epochs
    batch_size=32         # Batch size
)
```

### Enable Data Augmentation

In `scripts/03_data_preprocessing.py`:
```python
pipeline.prepare_data(
    X, y, genre_mapping,
    augment=True,
    augmentation_factor=3  # 3x more training data
)
```

---

## 📚 Learning Resources

### Audio Processing Concepts
1. **Fourier Transform** - Frequency domain analysis
2. **Spectrograms** - Visual audio representation
3. **MFCC** - Perceptual feature extraction
4. **Mel Scale** - Human hearing approximation

### Deep Learning Concepts
1. **Convolutional Neural Networks** - Pattern recognition
2. **Batch Normalization** - Training stabilization
3. **Dropout** - Overfitting prevention
4. **Transfer Learning** - Leveraging pre-trained models

### Tools & Libraries
- **Librosa** - Music information retrieval
- **TensorFlow** - Deep learning framework
- **Scikit-learn** - Machine learning utilities

---

## 🐛 Troubleshooting

### Issue: Memory Error During Feature Extraction
**Solution:** Process files in smaller batches or reduce sample rate

### Issue: Model Not Improving (Loss Plateau)
**Solution:** Increase learning rate, change architecture, or augment data

### Issue: Poor Generalization on New Audio
**Solution:** The model trains on GTZAN. Retrain on your audio data or use transfer learning

### Issue: Audio File Format Not Supported
**Solution:** Librosa supports many formats. Ensure file is valid audio. Convert using ffmpeg if needed

---

## 📝 Expected Output Files

After running `python scripts/train.py`:

```
models/
├── best_model.h5                    # Checkpointed best model
├── genre_classifier_final.h5        # Final trained model
├── results.json                     # Training metrics
└── logs/                            # TensorBoard logs

data/processed/
├── X_train.npy, y_train.npy        # Training split
├── X_val.npy, y_val.npy            # Validation split
├── X_test.npy, y_test.npy          # Test split
├── scaler.pkl                       # Feature normalizer
├── genre_mapping.json               # Mapping file
└── preprocessing_metadata.json

results/
├── training_history.png             # Loss/accuracy curves
├── confusion_matrix.png             # Genre confusion matrix
├── per_class_accuracy.png           # Per-genre performance
├── prediction_confidence.png        # Confidence distribution
├── metrics_summary.png              # Overall metrics
└── sample_features.png              # Feature visualization
```

---

## 🚀 Advanced Usage

### Use Pre-trained Model on New Genre Dataset

```python
from tensorflow.keras.models import load_model
from scripts.inference import GenrePredictor

# Load existing model
model = load_model('models/genre_classifier_final.h5')

# Retrain on new genres with transfer learning
# (Freeze early layers, retrain final layers)
```

### Export Model for Production

```python
# Convert to TensorFlow Lite for mobile
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

### Integrate with Music Streaming Platform

```python
from scripts.inference import GenrePredictor, BatchProcessor

predictor = GenrePredictor(...)
processor = BatchProcessor(predictor, batch_size=100)

stats = processor.process_multiple_files(new_songs)
# Get genre distribution, update metadata
```

---

## 📊 Performance Optimization Tips

1. **Data Augmentation:** Increases training data 2-3x
2. **Class Weights:** Balance imbalanced genres
3. **Learning Rate Scheduling:** Adaptive decay improves convergence
4. **Ensemble Methods:** Combine multiple models
5. **Feature Engineering:** Extract domain-specific audio features

---

## 🎓 Next Steps

1. **Try Different Architectures:**
   - ResNet for deeper networks
   - Attention mechanisms for temporal focus
   - Transformer models for sequence processing

2. **Expand to More Genres:**
   - Use MTG-Jamendo dataset (600+ hours)
   - Add subgenre classification
   - Multi-label genre prediction

3. **Improve Robustness:**
   - Train on more diverse audio sources
   - Handle different audio qualities
   - Add noise robustness techniques

4. **Deploy as Service:**
   - Create REST API for predictions
   - Build web interface
   - Package as Docker container

---

## 📄 License & Attribution

This project uses the **GTZAN Dataset**:
- Citation: G. Tzanetakis and P. Cook, "Musical genre classification of audio signals," 
  IEEE Transactions on Audio, Speech, and Language Processing, vol. 10, no. 5, 2002.

---

## 👤 Author & Contributions

Built as a comprehensive deep learning educational project.

For questions, issues, or contributions, feel free to reach out!

---

## 🔗 References

1. **Librosa Documentation:** https://librosa.org/
2. **TensorFlow Audio Guide:** https://www.tensorflow.org/io/tutorials/audio
3. **GTZAN Dataset:** http://marsyas.info/downloads/datasets.html
4. **Deep Learning for Audio:** https://github.com/audioset/freesound-datasets

---

**Happy Genre Classification! 🎵**
