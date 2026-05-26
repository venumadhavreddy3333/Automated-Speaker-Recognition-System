# Project Index & Summary

## Overview

**Deep Learning Techniques for Automated Speaker Recognition System using LibriSpeech Dataset**

A comprehensive final-year project implementing a speaker recognition system using three deep learning architectures (Custom CNN, AlexNet, VGG16) trained on the LibriSpeech dataset.

## Quick Navigation

### Getting Started
- **[README.md](README.md)** - Project overview and main documentation
- **[SETUP_GUIDE.md](SETUP_GUIDE.md)** - Detailed setup and installation instructions
- **[quickstart.py](quickstart.py)** - Interactive quick start menu
- **[verify_setup.py](verify_setup.py)** - System verification script

### Documentation
- **[TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)** - Detailed technical documentation
- **[config.py](config.py)** - Configuration file with customizable parameters

### Source Code
```
src/
├── preprocess.py       - Data preprocessing and feature extraction
├── cnn_model.py        - Custom CNN implementation
├── alexnet_model.py    - AlexNet-inspired model
├── vgg16_model.py      - VGG16-inspired model
├── train.py            - Main training script
├── predict.py          - Prediction and inference script
└── utils.py            - Utility functions for visualization and metrics
```

### Supporting Files
- **[requirements.txt](requirements.txt)** - Python dependencies
- **[speaker_ids.json](speaker_ids.json)** - Speaker IDs mapping
- **[PROJECT_INDEX.md](PROJECT_INDEX.md)** - This file

## Project Structure

```
speaker-recognition/
│
├── dataset/                          # Audio dataset (to be downloaded)
│   └── LibriSpeech/
│       └── train-clean-100/
│
├── models/                           # Trained models (generated after training)
│   ├── Custom_CNN_model.h5
│   ├── AlexNet_model.h5
│   └── VGG16_model.h5
│
├── outputs/                          # Results and visualizations (generated)
│   ├── training_results_summary.json
│   ├── *_training_history.png
│   ├── *_confusion_matrix.png
│   └── *_evaluation_report.txt
│
├── src/                              # Source code
│   ├── __init__.py
│   ├── preprocess.py
│   ├── cnn_model.py
│   ├── alexnet_model.py
│   ├── vgg16_model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── config.py                         # Configuration file
├── requirements.txt                  # Python dependencies
├── speaker_ids.json                  # Speaker IDs mapping
├── verify_setup.py                   # System verification
├── quickstart.py                     # Interactive menu
├── README.md                         # Main documentation
├── SETUP_GUIDE.md                    # Setup instructions
├── TECHNICAL_DOCUMENTATION.md        # Technical details
└── PROJECT_INDEX.md                  # This file
```

## Key Features

✓ **Three Deep Learning Models**
- Custom CNN - Lightweight, fast
- AlexNet - Deep feature extraction
- VGG16 - State-of-the-art for comparison

✓ **Complete Data Pipeline**
- Automatic audio loading and preprocessing
- MFCC feature extraction (40 coefficients)
- Normalization and reshaping for CNN

✓ **Comprehensive Evaluation**
- Accuracy, Precision, Recall, F1-Score
- Confusion matrices with visualizations
- Training history plots
- Detailed evaluation reports

✓ **Production-Ready Features**
- Noise robustness testing
- Batch prediction capability
- Error handling throughout
- Full documentation

✓ **Easy to Use**
- Interactive quickstart menu
- Configuration file for customization
- Verification script for setup
- Command-line interface

## Usage Summary

### 1. Setup
```bash
# Verify system
python verify_setup.py

# Or use interactive menu
python quickstart.py
```

### 2. Download Dataset
```bash
# See SETUP_GUIDE.md for detailed instructions
mkdir -p dataset
wget -P dataset https://www.openslr.org/resources/12/train-clean-100.tar.gz
cd dataset && tar -xzf train-clean-100.tar.gz && cd ..
```

### 3. Train Models
```bash
# All models
python src/train.py

# With custom parameters
python src/train.py --batch-size 32 --epochs 10 --max-files-per-speaker 50
```

### 4. Make Predictions
```bash
# Single audio
python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac

# With noise test
python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac --noise-test

# Batch
python src/predict.py --model models/Custom_CNN_model.h5 --batch-dir audio_dir
```

## Training Configuration

| Parameter | Default | Notes |
|-----------|---------|-------|
| Batch Size | 32 | Adjust based on GPU memory |
| Epochs | 10 | More for better accuracy |
| Learning Rate | 0.001 | Adam optimizer default |
| MFCC Coefficients | 40 | Feature dimensionality |
| Sample Rate | 16kHz | LibriSpeech standard |
| Test Size | 0.2 (20%) | Train/test split ratio |

## Model Comparison

| Aspect | Custom CNN | AlexNet | VGG16 |
|--------|-----------|---------|-------|
| Depth | Shallow | Medium | Very Deep |
| Parameters | ~500K | ~3M | ~10M |
| Speed | Fast | Medium | Slow |
| Accuracy | ~93% | ~95% | ~96% |
| Memory | Low | Medium | High |
| Training Time | <1 hour | 2-3 hours | 4-8 hours |

## Output Files

### After Training

**Models** (in `models/`):
- `Custom_CNN_model.h5` - Trained custom CNN
- `AlexNet_model.h5` - Trained AlexNet model
- `VGG16_model.h5` - Trained VGG16 model

**Results** (in `outputs/`):
- `training_results_summary.json` - Overall comparison
- `{Model}_training_history.png` - Training curves
- `{Model}_confusion_matrix.png` - Confusion matrix
- `{Model}_evaluation_report.txt` - Detailed metrics

## Technology Stack

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.10+ | Programming language |
| TensorFlow | 2.10+ | Deep learning framework |
| Keras | 2.10+ | Neural network API |
| Librosa | 0.10+ | Audio processing |
| NumPy | 1.21+ | Numerical computing |
| Scikit-learn | 1.0+ | ML utilities |
| Matplotlib | 3.4+ | Visualization |
| Seaborn | 0.11+ | Statistical visualization |

## Performance Expectations

### On train-clean-100 Subset (100 speakers)

**Custom CNN**
- Training time: 30 min - 1 hour
- Accuracy: 92-95%
- F1-Score: 92-95%

**AlexNet**
- Training time: 1-3 hours
- Accuracy: 93-96%
- F1-Score: 93-96%

**VGG16**
- Training time: 3-8 hours
- Accuracy: 94-97%
- F1-Score: 94-97%

*Note: Times vary based on GPU/CPU and data size*

## Common Tasks

### Task 1: Quick Test (5-10 minutes)
```bash
python src/train.py --max-files-per-speaker 5 --epochs 2 --batch-size 16
```

### Task 2: Full Training (2-8 hours)
```bash
python src/train.py --batch-size 32 --epochs 10
```

### Task 3: Custom Configuration
Edit `config.py`, then modify `src/train.py` to use it

### Task 4: Model Comparison
Train all models and compare in `outputs/training_results_summary.json`

### Task 5: Noise Robustness
```bash
python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac --noise-test
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Module not found" | Run: `pip install -r requirements.txt` |
| "Dataset not found" | Download from https://www.openslr.org/12 |
| "Out of memory" | Reduce batch size or max_files_per_speaker |
| "GPU not detected" | Install CUDA and tensorflow[and-cuda] |
| "Slow training" | Use GPU or reduce model size |

For detailed troubleshooting, see [SETUP_GUIDE.md](SETUP_GUIDE.md).

## Project Highlights

### Code Quality
- ✓ Full documentation and docstrings
- ✓ Error handling throughout
- ✓ Modular, reusable code
- ✓ Type hints in critical functions
- ✓ Configuration management

### Features Implemented
- ✓ Three distinct model architectures
- ✓ Comprehensive data preprocessing
- ✓ Multiple evaluation metrics
- ✓ Visualization of results
- ✓ Noise robustness testing
- ✓ Batch prediction capability
- ✓ Model comparison

### Documentation
- ✓ Comprehensive README
- ✓ Detailed setup guide
- ✓ Technical documentation
- ✓ Inline code comments
- ✓ Configuration examples
- ✓ This index document

## Extension Ideas

1. **Add Data Augmentation**: Mix voices, tempo changes
2. **Implement ResNet**: Add skip connections
3. **Attention Mechanisms**: Better feature focus
4. **Transfer Learning**: Pre-trained models
5. **Real-time Inference**: Streaming predictions
6. **Mobile Deployment**: TensorFlow Lite export
7. **Ensemble Methods**: Combine predictions
8. **Speaker Verification**: 1:1 matching system

## References

### Dataset
- LibriSpeech: https://www.openslr.org/12
- Paper: http://www.openslr.org/resources/12/librispeech.pdf

### Libraries
- TensorFlow: https://www.tensorflow.org/
- Librosa: https://librosa.org/
- Scikit-learn: https://scikit-learn.org/

### Papers
- AlexNet: ImageNet Classification with Deep CNNs (2012)
- VGG: Very Deep Convolutional Networks (2014)
- MFCC: Speech recognition and processing

## Author & Version

- **Version**: 1.0
- **Type**: Final-year project
- **Domain**: Deep Learning for Speaker Recognition
- **Status**: Production-ready

## License

Created for educational purposes as a final-year project.

---

## Next Steps

1. **Start Here**: Read [README.md](README.md)
2. **Setup**: Follow [SETUP_GUIDE.md](SETUP_GUIDE.md)
3. **Quick Start**: Run `python quickstart.py`
4. **Learn**: Review [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)
5. **Experiment**: Train and compare models
6. **Extend**: Modify code and add features

Happy coding! 🚀

---

**Last Updated**: 2024
**Document Version**: 1.0
