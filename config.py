"""
Configuration file for Speaker Recognition System

Modify this file to customize training and prediction parameters.
"""

import os

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Path to LibriSpeech dataset
DATASET_PATH = 'dataset/LibriSpeech/train-clean-100'

# Maximum files to load per speaker (use None for all files)
# For testing, use 10-50. For full training, use None
MAX_FILES_PER_SPEAKER = None

# Maximum total samples to load (use None for all)
MAX_SAMPLES = None

# Test set size (0.0-1.0)
TEST_SIZE = 0.2

# Random seed for reproducibility
RANDOM_STATE = 42

# ============================================================================
# PREPROCESSING CONFIGURATION
# ============================================================================

# Audio sample rate (Hz)
SAMPLE_RATE = 16000

# Number of MFCC coefficients
N_MFCC = 40

# FFT window size
N_FFT = 2048

# Hop length for STFT
HOP_LENGTH = 512

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Batch size for training
BATCH_SIZE = 32

# Number of training epochs
EPOCHS = 10

# Learning rate
LEARNING_RATE = 0.001

# Dropout rate
DROPOUT_RATE = 0.3

# Model selection: 'cnn', 'alexnet', 'vgg16', or 'all'
MODEL_TYPE = 'all'

# ============================================================================
# MODEL ARCHITECTURE CONFIGURATION
# ============================================================================

# Custom CNN
CNN_CONFIG = {
    'filters_block1': 32,
    'filters_block2': 64,
    'filters_block3': 128,
    'kernel_size': 3,
    'pool_size': 2,
    'dropout': 0.2,
}

# AlexNet
ALEXNET_CONFIG = {
    'initial_filters': 96,
    'kernel_sizes': [11, 5, 3, 3, 3],
    'pool_size': 3,
    'dense_units': [4096, 4096, 1024],
    'dropout': 0.3,
}

# VGG16
VGG16_CONFIG = {
    'block_filters': [64, 128, 256, 512, 512],
    'block_conv_layers': [2, 2, 3, 3, 3],
    'kernel_size': 3,
    'pool_size': 2,
    'dropout': 0.2,
    'dense_units': [4096, 4096, 1024],
}

# ============================================================================
# DIRECTORIES
# ============================================================================

# Output directories (will be created if they don't exist)
MODELS_DIR = 'models'
OUTPUTS_DIR = 'outputs'
DATASET_DIR = 'dataset'

# ============================================================================
# PREDICTION CONFIGURATION
# ============================================================================

# Model path for prediction
PREDICTION_MODEL_PATH = 'models/Custom_CNN_model.h5'

# Speaker IDs mapping file
SPEAKER_IDS_FILE = 'speaker_ids.json'

# Noise factors for robustness testing
NOISE_FACTORS = [0.001, 0.005, 0.01, 0.02]

# ============================================================================
# SYSTEM CONFIGURATION
# ============================================================================

# Use GPU if available
USE_GPU = True

# Number of CPU threads (0 = use all available)
NUM_CPU_THREADS = 0

# Verbose output level (0-2)
VERBOSE = 1

# ============================================================================
# AUGMENTATION CONFIGURATION
# ============================================================================

# Enable data augmentation
USE_AUGMENTATION = False

# Augmentation parameters
AUGMENTATION_CONFIG = {
    'noise_factor': 0.005,
    'time_stretch': 0.9,
    'pitch_shift': 2,
    'gain': 0.1,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_directories():
    """Create necessary directories."""
    for dir_path in [MODELS_DIR, OUTPUTS_DIR, DATASET_DIR]:
        os.makedirs(dir_path, exist_ok=True)


def get_config_summary():
    """Get configuration summary."""
    return {
        'dataset_path': DATASET_PATH,
        'batch_size': BATCH_SIZE,
        'epochs': EPOCHS,
        'sample_rate': SAMPLE_RATE,
        'n_mfcc': N_MFCC,
        'test_size': TEST_SIZE,
        'learning_rate': LEARNING_RATE,
        'model_type': MODEL_TYPE,
    }
