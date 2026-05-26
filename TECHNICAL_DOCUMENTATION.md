# Technical Documentation

## System Architecture

### Overview

The speaker recognition system is built using a modular architecture with the following components:

```
Input Audio → Preprocessing → Feature Extraction → Model → Speaker Prediction
```

### Component Details

#### 1. Data Preprocessing (`src/preprocess.py`)

**Classes:**
- `AudioPreprocessor`: Handles audio loading, resampling, and feature extraction
- `DatasetLoader`: Manages dataset discovery and loading

**Key Methods:**
- `load_audio()`: Loads FLAC/WAV files and resamples to 16kHz
- `extract_mfcc()`: Extracts MFCC features using librosa
- `normalize_mfcc()`: Applies zero-mean, unit-variance normalization
- `reshape_for_cnn()`: Reshapes MFCC for CNN input

**Processing Pipeline:**
1. Load audio at 16kHz sample rate
2. Extract 40 MFCC coefficients
3. Normalize per frequency band
4. Transpose to (time_steps, n_mfcc)
5. Add channel dimension: (time_steps, n_mfcc, 1)

#### 2. Model Implementations

**Custom CNN** (`src/cnn_model.py`)
- Architecture: Conv1D → MaxPool → Conv1D → MaxPool → Conv1D → MaxPool → GlobalAvgPool → Dense
- Advantages: Fast training, good generalization, low memory
- Total parameters: ~500K - 1M

**AlexNet** (`src/alexnet_model.py`)
- Architecture: 5 Conv1D blocks with MaxPooling + 2-3 Dense layers
- Advantages: Deep feature extraction, original AlexNet principles
- Total parameters: ~3M - 5M

**VGG16** (`src/vgg16_model.py`)
- Architecture: 5 Conv blocks (2-3 Conv layers each) + 3 Dense layers
- Advantages: Very deep, excellent feature learning
- Total parameters: ~10M - 15M

#### 3. Training Module (`src/train.py`)

**Class:** `SpeakerRecognitionTrainer`

**Key Methods:**
- `load_dataset()`: Loads and preprocesses data
- `train_model()`: Trains a single model
- `evaluate_model()`: Evaluates on test set
- `train_all_models()`: Trains all three models sequentially

**Training Configuration:**
- Optimizer: Adam (lr=0.001)
- Loss: Sparse Categorical Crossentropy
- Metrics: Accuracy
- Early stopping: Not used (fixed epochs)
- Data augmentation: Not used by default

#### 4. Prediction Module (`src/predict.py`)

**Class:** `SpeakerRecognitionPredictor`

**Key Methods:**
- `predict_speaker()`: Predicts speaker from audio file
- `test_noise_robustness()`: Tests with added white noise
- `predict_batch()`: Batch prediction on directory

**Noise Testing:**
- Adds white noise at factors: 0.001, 0.005, 0.01, 0.02
- Compares predictions with/without noise
- Reports robustness metrics

#### 5. Utilities (`src/utils.py`)

**Visualization Functions:**
- `plot_training_history()`: Plots accuracy/loss curves
- `plot_confusion_matrix()`: Generates confusion matrix heatmap
- `save_evaluation_report()`: Saves metrics to text file

**Audio Processing:**
- `add_white_noise()`: Adds Gaussian white noise
- `normalize_audio()`: Normalizes to target loudness
- `ensure_audio_length()`: Pads/truncates audio

## Data Flow

### Training Flow

```
Dataset Discovery
    ↓
Audio File Loading (FLAC)
    ↓
Resampling to 16kHz
    ↓
MFCC Extraction (40 coefficients)
    ↓
Normalization (zero-mean, unit-variance)
    ↓
Reshaping for CNN Input
    ↓
Train/Test Split (80/20)
    ↓
Model Training
    ↓
Model Evaluation
    ↓
Results Visualization
```

### Prediction Flow

```
Audio File
    ↓
Load & Resample
    ↓
Extract MFCC
    ↓
Normalize
    ↓
Reshape
    ↓
Model Inference
    ↓
Softmax → Speaker ID + Confidence
```

## Feature Engineering

### MFCC (Mel-Frequency Cepstral Coefficients)

MFCC is a representation of audio that mimics human auditory perception:

1. **FFT**: Apply Fast Fourier Transform
   - FFT Size: 2048
   - Hop Length: 512 samples
   - Window: Hann window

2. **Mel Filtering**: Map to mel scale (perceptual frequency)
   - More detail in lower frequencies
   - Less detail in higher frequencies

3. **DCT**: Discrete Cosine Transform
   - Extract 40 coefficients
   - Decorrelate features

**Result:** Shape = (40, time_steps)

### Normalization

Applied per frequency band:
```
normalized = (X - mean(X)) / (std(X) + epsilon)
```

This ensures:
- Zero mean per feature
- Unit variance per feature
- Improved training stability

## Model Architecture Details

### Custom CNN V2

```
Input (time_steps, 40, 1)
  ↓
Conv1D (64 filters, kernel=5, padding=same, activation=relu)
Conv1D (64 filters, kernel=5, padding=same, activation=relu)
MaxPool1D (pool_size=2)
BatchNorm
Dropout (0.3)
  ↓
Conv1D (128 filters, kernel=5, padding=same, activation=relu)
Conv1D (128 filters, kernel=5, padding=same, activation=relu)
MaxPool1D (pool_size=2)
BatchNorm
Dropout (0.3)
  ↓
Conv1D (256 filters, kernel=3, padding=same, activation=relu)
Conv1D (256 filters, kernel=3, padding=same, activation=relu)
MaxPool1D (pool_size=2)
BatchNorm
Dropout (0.3)
  ↓
GlobalMaxPooling1D
  ↓
Dense (512, activation=relu) + BatchNorm + Dropout (0.4)
Dense (256, activation=relu) + BatchNorm + Dropout (0.4)
Dense (128, activation=relu) + Dropout (0.3)
Dense (num_speakers, activation=softmax)
```

### AlexNet V2

```
Input (time_steps, 40, 1)
  ↓
Conv1D (128, kernel=11, stride=4) + BatchNorm + MaxPool + Dropout
Conv1D (256, kernel=5) + BatchNorm + MaxPool + Dropout
Conv1D (384, kernel=3) + BatchNorm + Dropout
Conv1D (384, kernel=3) + BatchNorm + Dropout
Conv1D (256, kernel=3) + BatchNorm + MaxPool + Dropout
  ↓
GlobalAvgPooling1D
  ↓
Dense (2048, relu) + BatchNorm + Dropout (0.5)
Dense (1024, relu) + BatchNorm + Dropout (0.5)
Dense (512, relu) + Dropout (0.4)
Dense (num_speakers, softmax)
```

### VGG16 V2

```
Input (time_steps, 40, 1)
  ↓
Block 1: Conv1D(64, k=3) x2 + MaxPool + Dropout
Block 2: Conv1D(128, k=3) x2 + MaxPool + Dropout
Block 3: Conv1D(256, k=3) x3 + MaxPool + Dropout
Block 4: Conv1D(512, k=3) x3 + MaxPool + Dropout
Block 5: Conv1D(512, k=3) x3 + MaxPool + Dropout
  ↓
GlobalAvgPooling1D
  ↓
Dense (2048, relu) + BatchNorm + Dropout (0.5)
Dense (1024, relu) + BatchNorm + Dropout (0.5)
Dense (512, relu) + BatchNorm + Dropout (0.4)
Dense (num_speakers, softmax)
```

## Performance Analysis

### Metrics Interpretation

**Accuracy**: Overall correctness
- Formula: (TP + TN) / (TP + TN + FP + FN)
- Range: 0-1 (0-100%)

**Precision**: Correctness of positive predictions
- Formula: TP / (TP + FP)
- High precision means few false positives

**Recall**: Coverage of actual positives
- Formula: TP / (TP + FN)
- High recall means few false negatives

**F1-Score**: Harmonic mean of precision and recall
- Formula: 2 * (Precision * Recall) / (Precision + Recall)
- Balanced metric for imbalanced classes

### Confusion Matrix

Shows per-speaker performance:
- Diagonal values: Correct predictions
- Off-diagonal values: Misclassifications

## Optimization Techniques

### 1. Batch Normalization
- Normalizes inputs to each layer
- Speeds up training
- Allows higher learning rates
- Reduces internal covariate shift

### 2. Dropout
- Randomly disables neurons during training
- Prevents overfitting
- Ensemble effect: Each forward pass uses different architecture
- Typically: 0.2-0.5 dropout rate

### 3. Adam Optimizer
- Adaptive learning rate per parameter
- Combines momentum and RMSprop
- Default lr=0.001
- Works well in practice

### 4. Early Stopping (Optional)
- Monitor validation loss
- Stop if no improvement for N epochs
- Prevents overfitting

## Common Issues and Solutions

### 1. Low Accuracy

**Symptoms:**
- Model accuracy < 70%
- Similar performance across models

**Solutions:**
- More training epochs: 15-20
- More data per speaker: Increase max_files_per_speaker
- Better hyperparameter tuning
- Check audio quality

### 2. Overfitting

**Symptoms:**
- Train accuracy >> Test accuracy
- Loss plateaus or increases

**Solutions:**
- Increase dropout rate
- Use more data
- Regularization (L1/L2)
- Data augmentation

### 3. Slow Training

**Symptoms:**
- Training takes hours for small dataset

**Solutions:**
- Use GPU (10-50x faster)
- Reduce model size
- Increase batch size
- Use smaller dataset for testing

### 4. Memory Issues (OOM)

**Symptoms:**
- "Keras backend memory error"

**Solutions:**
- Reduce batch size: 32→16→8
- Reduce max_files_per_speaker
- Use smaller model (Custom CNN)
- Close other applications

## References

### Papers
- AlexNet: https://papers.nips.cc/paper/2012
- VGG: https://arxiv.org/abs/1409.1556
- MFCC: https://en.wikipedia.org/wiki/Mel-frequency_cepstrum

### Datasets
- LibriSpeech: https://www.openslr.org/12
- Other speech datasets: https://www.openslr.org/

### Libraries
- TensorFlow: https://www.tensorflow.org/
- Librosa: https://librosa.org/
- Scikit-learn: https://scikit-learn.org/

## Future Improvements

1. **ResNet Architecture**: Add skip connections
2. **Attention Mechanisms**: Focus on important features
3. **Data Augmentation**: SpecAugment, mixup
4. **Transfer Learning**: Use pre-trained models
5. **Speaker Verification**: 1:1 matching instead of multi-class
6. **Real-time Processing**: Streaming predictions
7. **Model Compression**: Knowledge distillation, pruning
8. **Ensemble Methods**: Combine multiple models

---

**Last Updated**: 2024
**Version**: 1.0
