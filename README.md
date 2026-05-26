# Deep Learning Techniques for Automated Speaker Recognition System using LibriSpeech Dataset

## Project Overview

This is a complete final-year project implementing a speaker recognition system using deep learning. The system identifies and recognizes speakers from voice samples using three different neural network architectures:

1. **Custom CNN** - A custom-designed convolutional neural network
2. **AlexNet-Inspired** - Adapted AlexNet architecture for 1D audio
3. **VGG16-Inspired** - Adapted VGG16 architecture for 1D audio

The project uses MFCC (Mel-Frequency Cepstral Coefficient) features extracted from FLAC audio files of the LibriSpeech dataset.

## Project Objectives

- Build a speaker recognition system using deep learning
- Extract and process audio features (MFCC) from speech samples
- Implement and compare three different deep learning architectures
- Evaluate model performance using multiple metrics
- Test robustness to noise
- Generate comprehensive evaluation reports and visualizations

## Technology Stack

- **Python 3.10+**
- **TensorFlow/Keras** - Deep learning framework
- **Librosa** - Audio processing
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning utilities
- **Matplotlib & Seaborn** - Visualization
- **Pandas** - Data manipulation

## Project Structure

```
speaker-recognition/
├── dataset/
│   └── LibriSpeech/
│       └── train-clean-100/          # Audio files (to be downloaded)
│
├── models/
│   ├── Custom_CNN_model.h5           # Trained Custom CNN
│   ├── AlexNet_model.h5              # Trained AlexNet model
│   └── VGG16_model.h5                # Trained VGG16 model
│
├── outputs/
│   ├── training_results_summary.json  # Overall results
│   ├── Custom_CNN_training_history.png
│   ├── Custom_CNN_confusion_matrix.png
│   ├── Custom_CNN_evaluation_report.txt
│   ├── AlexNet_training_history.png
│   ├── AlexNet_confusion_matrix.png
│   ├── AlexNet_evaluation_report.txt
│   ├── VGG16_training_history.png
│   ├── VGG16_confusion_matrix.png
│   └── VGG16_evaluation_report.txt
│
├── src/
│   ├── preprocess.py                 # Data preprocessing module
│   ├── cnn_model.py                  # Custom CNN implementation
│   ├── alexnet_model.py              # AlexNet implementation
│   ├── vgg16_model.py                # VGG16 implementation
│   ├── train.py                      # Main training script
│   ├── predict.py                    # Prediction script
│   └── utils.py                      # Utility functions
│
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Installation

### 1. Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- 50GB+ storage space for dataset and models
- GPU recommended (NVIDIA GPU with CUDA support)

### 2. Setup Environment

```bash
# Clone or navigate to project directory
cd speaker-recognition

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download Dataset

Download the LibriSpeech dataset (train-clean-100 subset):

```bash
# Using wget
wget -P dataset/ https://www.openslr.org/resources/12/train-clean-100.tar.gz

# Extract
cd dataset
tar -xzf train-clean-100.tar.gz
cd ..
```

Or manually download from: https://www.openslr.org/12

**Expected structure:**
```
dataset/LibriSpeech/train-clean-100/
├── 121/
│   ├── 123859/
│   │   ├── 121-123859-0000.flac
│   │   ├── 121-123859-0001.flac
│   │   └── ...
│   └── ...
├── 126/
│   └── ...
└── ...
```

## Usage

### Training Models

#### Train all three models

```bash
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --batch-size 32 \
                    --epochs 10
```

#### Training with Limited Data (for testing)

```bash
# Load maximum 100 samples per speaker
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --max-files-per-speaker 50 \
                    --batch-size 32 \
                    --epochs 5
```

#### Command-line Arguments

- `--dataset`: Path to LibriSpeech dataset (default: `dataset/LibriSpeech/train-clean-100`)
- `--batch-size`: Training batch size (default: 32)
- `--epochs`: Number of training epochs (default: 10)
- `--test-size`: Proportion of test set (default: 0.2)
- `--max-samples`: Maximum total samples to load
- `--max-files-per-speaker`: Maximum files to load per speaker

### Making Predictions

#### Single audio file prediction

```bash
python src/predict.py --model models/Custom_CNN_model.h5 \
                      --audio path/to/audio.flac \
                      --speakers speaker_ids.json
```

#### Test noise robustness

```bash
python src/predict.py --model models/AlexNet_model.h5 \
                      --audio path/to/audio.flac \
                      --noise-test
```

#### Batch prediction

```bash
python src/predict.py --model models/VGG16_model.h5 \
                      --batch-dir path/to/audio/directory
```

#### Prediction Arguments

- `--model`: Path to trained model (required)
- `--audio`: Path to audio file for prediction
- `--speakers`: Path to speaker IDs mapping file
- `--noise-test`: Enable noise robustness testing
- `--batch-dir`: Directory for batch prediction

## Dataset Details

### LibriSpeech Dataset

- **Source**: https://www.openslr.org/12
- **Size**: ~28GB (full dataset), ~6GB (train-clean-100)
- **Format**: FLAC audio files at 16kHz
- **Content**: English speech from audiobooks
- **Structure**: speaker_id/chapter_id/audio.flac

### train-clean-100 Subset

- 100 speakers
- ~30 hours of clean speech
- Good for initial training and testing

## Data Preprocessing Pipeline

1. **Load Audio**: Load FLAC files using librosa
2. **Resample**: Resample to 16kHz if needed
3. **Feature Extraction**: Extract MFCC features (40 coefficients)
4. **Normalization**: Zero-mean, unit-variance normalization
5. **Reshape**: Reshape for CNN input (time_steps, n_mfcc, 1)
6. **Train/Test Split**: 80-20 split with stratification

### MFCC Configuration

- Sample Rate: 16kHz
- Number of MFCC Coefficients: 40
- FFT Window Size: 2048
- Hop Length: 512 samples

## Model Architectures

### 1. Custom CNN

**Architecture:**
- 3 convolutional blocks with Conv1D layers
- MaxPooling after each block
- Batch normalization for improved training
- Global average pooling
- 2 dense layers with dropout

**Features:**
- Compact model with good generalization
- Suitable for real-time inference
- Total parameters: ~500K - 1M

### 2. AlexNet-Inspired

**Architecture:**
- 5 convolutional layers (adapted from original AlexNet)
- Multiple MaxPooling operations
- Large dense layers (4096 -> 4096 -> num_speakers)
- High capacity model

**Features:**
- Deep network for feature extraction
- Original AlexNet design adapted for 1D audio
- Total parameters: ~3M - 5M

### 3. VGG16-Inspired

**Architecture:**
- 5 convolutional blocks with stacked Conv1D layers (2-3 per block)
- MaxPooling after each block
- Very deep network
- Large dense layers

**Features:**
- Very deep architecture
- Excellent feature extraction capability
- Most parameters: ~10M - 15M

## Training Configuration

- **Batch Size**: 32
- **Epochs**: 10 (configurable)
- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Sparse Categorical Crossentropy
- **Validation Split**: 20% of training data
- **Metrics**: Accuracy, Precision, Recall, F1-Score

## Evaluation Metrics

The system generates the following metrics for each model:

1. **Accuracy**: Proportion of correct predictions
2. **Precision**: True positive rate among predicted positives
3. **Recall**: True positive rate among actual positives
4. **F1-Score**: Harmonic mean of precision and recall
5. **Confusion Matrix**: Per-speaker prediction breakdown

## Output Files

After training, the following files are generated:

### Models (in `models/` directory)
- `Custom_CNN_model.h5`
- `AlexNet_model.h5`
- `VGG16_model.h5`

### Results (in `outputs/` directory)
- `training_results_summary.json` - Overall comparison
- `{Model}_training_history.png` - Training/validation curves
- `{Model}_confusion_matrix.png` - Confusion matrix heatmap
- `{Model}_evaluation_report.txt` - Detailed metrics

## Noise Robustness Testing

The system includes noise robustness testing that:

1. Loads a test audio file
2. Predicts speaker without noise
3. Adds white noise at different levels
4. Re-predicts and compares results
5. Reports accuracy under noise conditions

Noise factors tested: 0.001, 0.005, 0.01, 0.02

```bash
python src/predict.py --model models/Custom_CNN_model.h5 \
                      --audio test_audio.flac \
                      --noise-test
```

## Performance Benchmarks

Expected performance on train-clean-100 subset:

| Model | Accuracy | Precision | Recall | F1-Score | Params |
|-------|----------|-----------|--------|----------|--------|
| Custom CNN | ~92-95% | ~92-95% | ~92-95% | ~92-95% | ~500K |
| AlexNet | ~93-96% | ~93-96% | ~93-96% | ~93-96% | ~3M |
| VGG16 | ~94-97% | ~94-97% | ~94-97% | ~94-97% | ~10M |

*Note: Actual performance depends on training duration, data quality, and hyperparameter tuning.*

## Advanced Usage

### Custom Training Parameters

Modify `src/train.py` to adjust:

- **Learning Rate**: Change in model creation functions
- **Dropout Rate**: Adjust in model layers
- **Model Architecture**: Modify layer sizes and configurations
- **MFCC Parameters**: Change in `AudioPreprocessor` initialization

### Extending the System

1. **Add new datasets**: Extend `DatasetLoader` class
2. **Implement new models**: Create new model files following the pattern
3. **Add augmentation**: Extend preprocessing with audio augmentation
4. **Model ensemble**: Combine predictions from multiple models

### GPU Acceleration

To use GPU for training:

```bash
# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# GPU will be used automatically if available
```

## Troubleshooting

### Common Issues

1. **"Dataset not found"**
   - Verify dataset path is correct
   - Check files are extracted properly
   - Ensure FLAC files exist in the directory

2. **"Out of memory" (OOM)**
   - Reduce batch size: `--batch-size 16`
   - Reduce max samples: `--max-files-per-speaker 20`
   - Use smaller model

3. **"Model not found" during prediction**
   - Ensure training completed successfully
   - Check model file exists in `models/` directory
   - Verify model path is correct

4. **Poor accuracy**
   - Train for more epochs: `--epochs 20`
   - Use more data: increase `--max-files-per-speaker`
   - Tune learning rate in model files

### Performance Optimization

1. **Faster training**: Use GPU acceleration
2. **Faster inference**: Use simpler model (Custom CNN)
3. **Better accuracy**: Use deeper model (VGG16) with more data

## Project Metrics

### Code Quality
- Full documentation and docstrings
- Modular, reusable code
- Error handling throughout
- Type hints in critical functions

### Features Implemented
- ✓ Data preprocessing pipeline
- ✓ Three deep learning models
- ✓ Comprehensive evaluation metrics
- ✓ Training visualization
- ✓ Prediction interface
- ✓ Noise robustness testing
- ✓ Batch processing
- ✓ Model comparison

## Future Enhancements

1. **Data Augmentation**: Implement audio augmentation techniques
2. **Attention Mechanisms**: Add attention layers for better feature focus
3. **Ensemble Methods**: Combine multiple models
4. **Real-time Inference**: Optimize for streaming audio
5. **Transfer Learning**: Use pre-trained models
6. **Speaker Verification**: Implement verification (1:1 matching)
7. **Speaker Clustering**: Implement speaker diarization
8. **Mobile Deployment**: Export models for mobile devices

## References

- LibriSpeech Dataset: https://www.openslr.org/12
- Librosa Documentation: https://librosa.org/
- TensorFlow/Keras: https://www.tensorflow.org/
- MFCC Features: https://en.wikipedia.org/wiki/Mel-frequency_cepstrum
- AlexNet: https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
- VGG: https://arxiv.org/abs/1409.1556

## License

This project is created for educational purposes as a final-year project.

## Author

Created as a demonstration of deep learning techniques for speaker recognition.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Verify dataset and directory structure
3. Check error messages in terminal output
4. Review code comments for implementation details

## Acknowledgments

- LibriSpeech dataset provided by OpenSLR
- TensorFlow/Keras team for deep learning framework
- Librosa team for audio processing
- scikit-learn for machine learning utilities

---

**Last Updated**: 2024
**Version**: 1.0