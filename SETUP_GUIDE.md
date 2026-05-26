# Setup Guide for Speaker Recognition System

This guide provides step-by-step instructions to set up and run the speaker recognition system.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Dataset Setup](#dataset-setup)
4. [First Run](#first-run)
5. [Troubleshooting](#troubleshooting)

## Prerequisites

Before starting, ensure you have:

- **Python 3.10 or higher**: Download from https://www.python.org/
- **Git** (optional but recommended): Download from https://git-scm.com/
- **50GB+ storage**: For dataset and models
- **RAM**: Minimum 8GB (16GB+ recommended)
- **GPU** (optional but recommended): NVIDIA GPU with CUDA support

### Verify Python Installation

```bash
python --version
# Output should be: Python 3.10.x or higher

pip --version
# Output should show pip version
```

## Installation

### Step 1: Clone or Navigate to Project

```bash
# If cloned from git
git clone <repository-url>
cd speaker-recognition

# Or if you have the project folder
cd /path/to/speaker-recognition
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate

# You should see (venv) in your terminal prompt
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt
```

**Installation time**: 5-15 minutes depending on internet speed

### Step 4: Verify Installation

```bash
python -c "import tensorflow; print(f'TensorFlow {tensorflow.__version__}')"
python -c "import librosa; print(f'Librosa {librosa.__version__}')"
python -c "import sklearn; print(f'Scikit-learn {sklearn.__version__}')"
```

All commands should print version numbers without errors.

## Dataset Setup

### Step 1: Create Dataset Directory

```bash
# Navigate to project root
cd /path/to/speaker-recognition

# Create dataset directory
mkdir -p dataset
cd dataset
```

### Step 2: Download LibriSpeech Dataset

#### Option A: Using wget (Linux/macOS)

```bash
# Download train-clean-100 subset (~6GB)
wget https://www.openslr.org/resources/12/train-clean-100.tar.gz

# Show download progress
wget -q --show-progress https://www.openslr.org/resources/12/train-clean-100.tar.gz
```

#### Option B: Using curl

```bash
curl -L -O https://www.openslr.org/resources/12/train-clean-100.tar.gz
```

#### Option C: Manual Download

Visit https://www.openslr.org/12 and download `train-clean-100.tar.gz` manually.

### Step 3: Extract Dataset

```bash
# Make sure you're in the dataset directory
cd /path/to/speaker-recognition/dataset

# Extract archive
tar -xzf train-clean-100.tar.gz

# Verify extraction
ls -la LibriSpeech/train-clean-100/

# You should see directories like: 121, 126, 127, 128, etc.
```

**Extraction time**: 10-30 minutes depending on disk speed

### Step 4: Verify Dataset Structure

```bash
# Navigate to project root
cd /path/to/speaker-recognition

# Verify structure
python -c "from src.preprocess import verify_dataset_structure; verify_dataset_structure('dataset/LibriSpeech/train-clean-100')"

# Output should be:
# Found subset: train-clean-100
# (verification successful)
```

## First Run

### Quick Start: Train on Limited Data

For testing without downloading full dataset:

```bash
# Navigate to project root
cd /path/to/speaker-recognition

# Train with small dataset (for testing)
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --max-files-per-speaker 5 \
                    --batch-size 16 \
                    --epochs 2

# Expected time: 5-10 minutes
```

### Full Training: All Models

Once you have downloaded the full dataset:

```bash
# Train all three models
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --batch-size 32 \
                    --epochs 10
```

**Expected time**: 2-8 hours depending on GPU/CPU

### Check Training Progress

During training, you'll see:

```
================================================================================
LOADING DATASET
================================================================================
Found 16620 audio files
Found 100 unique speakers
Processing 16620 audio files...
Processing file 10/16620
...
Train set shape: (13296, time_steps, 40, 1)
Test set shape: (3324, time_steps, 40, 1)

================================================================================
TRAINING: Custom_CNN
================================================================================

Model: Custom_CNN
================================================================================
Model: "sequential"
...
================================================================================

Epoch 1/10
...
```

### View Results

After training, check results:

```bash
# List output files
ls -la outputs/

# View training summary
cat outputs/training_results_summary.json

# View evaluation report
cat outputs/Custom_CNN_evaluation_report.txt
```

### Test Prediction

```bash
# Make a prediction on a test audio file
python src/predict.py --model models/Custom_CNN_model.h5 \
                      --audio dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0000.flac

# Test noise robustness
python src/predict.py --model models/Custom_CNN_model.h5 \
                      --audio dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0000.flac \
                      --noise-test
```

## File Organization

After successful setup, your directory should look like:

```
speaker-recognition/
├── dataset/
│   └── LibriSpeech/
│       └── train-clean-100/
│           ├── 121/
│           ├── 126/
│           ├── 127/
│           └── ...
│
├── models/                    # Created after training
│   ├── Custom_CNN_model.h5
│   ├── AlexNet_model.h5
│   └── VGG16_model.h5
│
├── outputs/                   # Created after training
│   ├── training_results_summary.json
│   ├── Custom_CNN_training_history.png
│   ├── Custom_CNN_confusion_matrix.png
│   ├── Custom_CNN_evaluation_report.txt
│   └── ...
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── cnn_model.py
│   ├── alexnet_model.py
│   ├── vgg16_model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── venv/                      # Virtual environment
├── requirements.txt
├── README.md
└── SETUP_GUIDE.md
```

## Environment Variables (Optional)

Set environment variables for optimization:

### Linux/macOS

```bash
# Disable TensorFlow logging
export TF_CPP_MIN_LOG_LEVEL=2

# Use single thread (for CPU-only systems)
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
```

### Windows

```bash
set TF_CPP_MIN_LOG_LEVEL=2
```

## Advanced Configuration

### Modify Training Parameters

Edit `src/train.py` to change:

```python
# Batch size
batch_size=64

# Epochs
epochs=20

# Test size
test_size=0.15

# MFCC parameters in AudioPreprocessor
n_mfcc=40
sample_rate=16000
```

### Modify Model Architecture

Edit model files to change:

```python
# In src/cnn_model.py
filters=64  # Number of filters in conv layers
kernel_size=5  # Size of convolution kernel
dropout_rate=0.3  # Dropout rate
```

## GPU Setup (Optional but Recommended)

### NVIDIA GPU with CUDA

```bash
# Check if GPU is detected
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# If GPU not detected, install CUDA:
# 1. Install NVIDIA Driver
# 2. Install CUDA Toolkit 11.x
# 3. Install cuDNN
# 4. Reinstall TensorFlow: pip install tensorflow[and-cuda]
```

## Performance Optimization

### For Limited RAM (4-8GB)

```bash
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --batch-size 8 \
                    --max-files-per-speaker 20 \
                    --epochs 5
```

### For High-End GPU (24GB+ VRAM)

```bash
python src/train.py --dataset dataset/LibriSpeech/train-clean-100 \
                    --batch-size 128 \
                    --epochs 20
```

## Troubleshooting

### Issue 1: "No module named 'tensorflow'"

**Solution:**
```bash
# Reinstall TensorFlow
pip install --upgrade tensorflow
```

### Issue 2: "CUDA/GPU not detected"

**Solution:**
```bash
# Check GPU detection
python -c "import tensorflow as tf; print(tf.test.is_gpu_available())"

# Install GPU support
pip install tensorflow[and-cuda]
```

### Issue 3: "Out of Memory" during training

**Solution:**
```bash
# Reduce batch size
python src/train.py --batch-size 8 --max-files-per-speaker 10

# Or train smaller model
python src/train.py --max-files-per-speaker 5 --epochs 3
```

### Issue 4: "Dataset not found"

**Solution:**
```bash
# Check dataset path
ls -la dataset/LibriSpeech/train-clean-100/

# If LibriSpeech folder missing, extract manually:
cd dataset
tar -xzf train-clean-100.tar.gz
cd ..
```

### Issue 5: "Model training is very slow"

**Solution:**
- Check if GPU is being used: `nvidia-smi`
- Reduce model complexity: Use Custom CNN instead of VGG16
- Reduce dataset size: Use `--max-files-per-speaker` flag
- Increase batch size if GPU allows: `--batch-size 64`

## Next Steps

After setup, you can:

1. **Train Models**: Run `python src/train.py`
2. **Make Predictions**: Run `python src/predict.py --model models/Custom_CNN_model.h5 --audio test_audio.flac`
3. **Analyze Results**: Check `outputs/` directory for metrics and visualizations
4. **Modify Architecture**: Edit model files in `src/` directory
5. **Extend System**: Add new features or models

## Quick Reference Commands

```bash
# Activate environment
source venv/bin/activate

# Train all models
python src/train.py

# Make single prediction
python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac

# Test noise robustness
python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac --noise-test

# Batch prediction
python src/predict.py --model models/Custom_CNN_model.h5 --batch-dir audio_folder

# Deactivate environment
deactivate
```

## Support Resources

- **Documentation**: Read `README.md` for detailed information
- **LibriSpeech**: https://www.openslr.org/12
- **TensorFlow**: https://www.tensorflow.org/
- **Librosa**: https://librosa.org/

---

For questions or issues, refer to the Troubleshooting section or review the code comments in the source files.
