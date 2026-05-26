# Quick Reference Card

## Installation (5 minutes)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Verify setup
python verify_setup.py
```

## Dataset Download (30-60 minutes)

```bash
# Create directory
mkdir -p dataset

# Download (Linux/macOS)
wget -P dataset https://www.openslr.org/resources/12/train-clean-100.tar.gz

# Or use curl
curl -L -o dataset/train-clean-100.tar.gz https://www.openslr.org/resources/12/train-clean-100.tar.gz

# Extract
cd dataset && tar -xzf train-clean-100.tar.gz && cd ..

# Verify
python verify_setup.py
```

## Training Commands

```bash
# Train all models (recommended)
python src/train.py

# Quick test (5-10 min)
python src/train.py --max-files-per-speaker 10 --epochs 2

# Custom configuration
python src/train.py \
    --dataset dataset/LibriSpeech/train-clean-100 \
    --batch-size 32 \
    --epochs 10 \
    --max-files-per-speaker 50
```

## Prediction Commands

```bash
# Single prediction
python src/predict.py --model models/Custom_CNN_model.h5 --audio test.flac

# With noise robustness test
python src/predict.py --model models/Custom_CNN_model.h5 --audio test.flac --noise-test

# Batch prediction
python src/predict.py --model models/Custom_CNN_model.h5 --batch-dir audio_folder/

# Find test audio in dataset
find dataset/LibriSpeech/train-clean-100 -name "*.flac" | head -1
```

## File Structure

```
├── src/
│   ├── preprocess.py       # Data loading & preprocessing
│   ├── cnn_model.py        # Custom CNN model
│   ├── alexnet_model.py    # AlexNet model
│   ├── vgg16_model.py      # VGG16 model
│   ├── train.py            # Training script
│   ├── predict.py          # Prediction script
│   └── utils.py            # Utility functions
├── dataset/                # Audio files (downloaded separately)
├── models/                 # Saved trained models
├── outputs/                # Results, graphs, metrics
├── config.py               # Configuration
├── requirements.txt        # Dependencies
├── README.md               # Main documentation
├── SETUP_GUIDE.md          # Installation guide
├── TECHNICAL_DOCUMENTATION.md
└── PROJECT_INDEX.md        # Navigation guide
```

## Key Parameters

| Parameter | Command | Default | Adjust For |
|-----------|---------|---------|------------|
| Batch size | `--batch-size` | 32 | GPU memory, speed |
| Epochs | `--epochs` | 10 | Accuracy, training time |
| Test split | `--test-size` | 0.2 | Evaluation data amount |
| Max samples | `--max-samples` | None | All files |
| Max per speaker | `--max-files-per-speaker` | None | Testing/speed |

## Model Comparison

| Model | Params | Speed | Accuracy | Memory |
|-------|--------|-------|----------|--------|
| Custom CNN | 500K | ⚡ Fast | 93% | Low |
| AlexNet | 3M | ⚠️ Medium | 95% | Medium |
| VGG16 | 10M | 🐢 Slow | 96% | High |

## Expected Times

| Task | Time | Hardware |
|------|------|----------|
| Setup | 5-10 min | Any |
| Dataset download | 30-60 min | Internet speed |
| Quick test | 5-10 min | GPU: <5 min, CPU: 10-20 min |
| Full training | 2-8 hours | GPU: 2-3 hours, CPU: 8+ hours |

## Troubleshooting

```bash
# Check if packages installed
python -c "import tensorflow; print(tensorflow.__version__)"

# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Verify dataset
python -c "from src.preprocess import verify_dataset_structure; verify_dataset_structure('dataset/LibriSpeech/train-clean-100')"

# List trained models
ls -la models/

# View results
cat outputs/training_results_summary.json
```

## Common Issues & Fixes

| Issue | Fix |
|-------|-----|
| ModuleNotFoundError | `pip install -r requirements.txt` |
| Dataset not found | Check path, download from openslr.org |
| Out of memory | Reduce batch size: `--batch-size 8` |
| GPU not detected | Install CUDA, TensorFlow GPU version |
| Slow training | Use GPU, reduce dataset size |
| Import errors from src/ | Ensure you're in project root directory |

## Testing Audio Files

```bash
# Find audio files
find dataset/LibriSpeech/train-clean-100 -name "*.flac" | head -5

# Example paths (will vary):
# dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0000.flac
# dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0001.flac
# dataset/LibriSpeech/train-clean-100/126/122949/126-122949-0000.flac
```

## Feature Overview

✓ Data Preprocessing
- FLAC audio loading
- Resampling to 16kHz
- MFCC extraction (40 coefficients)
- Normalization

✓ Models
- Custom CNN
- AlexNet-inspired
- VGG16-inspired

✓ Training
- Automatic train/test split
- Adam optimizer
- Sparse categorical crossentropy
- Batch normalization & dropout

✓ Evaluation
- Accuracy, Precision, Recall, F1
- Confusion matrices
- Training history plots
- Detailed reports

✓ Prediction
- Single file prediction
- Batch prediction
- Noise robustness testing

✓ Output
- Models saved in .h5 format
- Metrics as JSON
- Visualizations as PNG
- Reports as TXT

## Docker (Optional)

```bash
# Build Docker image (if Dockerfile provided)
docker build -t speaker-recognition .

# Run container
docker run --gpus all -v $(pwd):/app speaker-recognition python src/train.py
```

## Performance Tips

### Faster Training
- Use GPU: 10-50x speedup
- Reduce batch size check: 64→128
- Use lighter model: CNN < AlexNet < VGG16

### Better Accuracy
- More epochs: 10→20
- More data per speaker
- Larger models: CNN < AlexNet < VGG16
- Longer training: 2h→8h

### Memory Optimization
- Reduce batch size: 32→16
- Fewer samples: max_files_per_speaker=10
- Simpler model: use Custom CNN

## Command Templates

### Training Template
```bash
python src/train.py \
    --dataset dataset/LibriSpeech/train-clean-100 \
    --batch-size 32 \
    --epochs 10 \
    --test-size 0.2 \
    --max-files-per-speaker None
```

### Prediction Template
```bash
python src/predict.py \
    --model models/Custom_CNN_model.h5 \
    --audio dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0000.flac \
    --speakers speaker_ids.json
```

### Noise Test Template
```bash
python src/predict.py \
    --model models/Custom_CNN_model.h5 \
    --audio dataset/LibriSpeech/train-clean-100/121/123859/121-123859-0000.flac \
    --noise-test
```

## Useful Links

- LibriSpeech: https://www.openslr.org/12
- TensorFlow: https://www.tensorflow.org/
- Librosa: https://librosa.org/
- Python: https://www.python.org/
- GitHub: Add your repo link here

## Version Information

- Python: 3.10+
- TensorFlow: 2.10+
- Librosa: 0.10+
- Project Version: 1.0
- Last Updated: 2024

---

**For detailed information, see README.md or PROJECT_INDEX.md**
