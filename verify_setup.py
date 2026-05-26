"""
System Verification Script

This script checks if the environment is properly set up for running
the speaker recognition system.
"""

import sys
import os
from pathlib import Path


def check_python_version():
    """Check Python version."""
    print("1. Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ✗ Python {version.major}.{version.minor} (requires 3.10+)")
        return False


def check_package(package_name, import_name=None):
    """Check if a package is installed."""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"   ✓ {package_name} ({version})")
        return True
    except ImportError:
        print(f"   ✗ {package_name} not installed")
        return False


def check_packages():
    """Check if all required packages are installed."""
    print("\n2. Checking required packages...")
    
    packages = [
        ('TensorFlow', 'tensorflow'),
        ('Keras', 'keras'),
        ('Librosa', 'librosa'),
        ('NumPy', 'numpy'),
        ('Pandas', 'pandas'),
        ('Scikit-learn', 'sklearn'),
        ('Matplotlib', 'matplotlib'),
        ('Seaborn', 'seaborn'),
        ('SciPy', 'scipy'),
    ]
    
    all_installed = True
    for package_name, import_name in packages:
        if not check_package(package_name, import_name):
            all_installed = False
    
    return all_installed


def check_gpu():
    """Check if GPU is available."""
    print("\n3. Checking GPU support...")
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"   ✓ GPU detected: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"      - {gpu}")
            return True
        else:
            print("   ⚠ No GPU detected (CPU will be used)")
            return False
    except Exception as e:
        print(f"   ✗ Error checking GPU: {e}")
        return False


def check_directories():
    """Check if required directories exist."""
    print("\n4. Checking directory structure...")
    
    required_dirs = [
        'src',
        'dataset',
        'models',
        'outputs'
    ]
    
    all_exist = True
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"   ✓ {dir_name}/")
        else:
            print(f"   ✗ {dir_name}/ missing")
            all_exist = False
    
    return all_exist


def check_files():
    """Check if required files exist."""
    print("\n5. Checking source files...")
    
    required_files = [
        'src/preprocess.py',
        'src/cnn_model.py',
        'src/alexnet_model.py',
        'src/vgg16_model.py',
        'src/train.py',
        'src/predict.py',
        'src/utils.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_exist = True
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"   ✓ {file_name}")
        else:
            print(f"   ✗ {file_name} missing")
            all_exist = False
    
    return all_exist


def check_dataset():
    """Check if dataset exists."""
    print("\n6. Checking dataset...")
    
    dataset_path = 'dataset/LibriSpeech/train-clean-100'
    
    if os.path.exists(dataset_path):
        # Count audio files
        flac_files = list(Path(dataset_path).glob('*/**/*.flac'))
        speaker_dirs = list(Path(dataset_path).glob('*/'))
        
        if flac_files:
            print(f"   ✓ Dataset found")
            print(f"      - Speakers: {len(speaker_dirs)}")
            print(f"      - Audio files: {len(flac_files)}")
            return True
        else:
            print(f"   ⚠ Dataset directory exists but is empty")
            return False
    else:
        print(f"   ⚠ Dataset not found at: {dataset_path}")
        print(f"      Download from: https://www.openslr.org/12")
        return False


def check_imports():
    """Test basic imports."""
    print("\n7. Testing Python imports...")
    
    try:
        from src.preprocess import AudioPreprocessor, DatasetLoader
        print("   ✓ Successfully imported preprocess module")
    except Exception as e:
        print(f"   ✗ Failed to import preprocess: {e}")
        return False
    
    try:
        from src.cnn_model import create_custom_cnn
        print("   ✓ Successfully imported CNN model")
    except Exception as e:
        print(f"   ✗ Failed to import CNN model: {e}")
        return False
    
    try:
        from src.utils import create_directories
        print("   ✓ Successfully imported utils")
    except Exception as e:
        print(f"   ✗ Failed to import utils: {e}")
        return False
    
    return True


def main():
    """Run all checks."""
    print("="*80)
    print("SPEAKER RECOGNITION SYSTEM - VERIFICATION")
    print("="*80)
    
    results = {
        'Python Version': check_python_version(),
        'Packages': check_packages(),
        'GPU Support': check_gpu(),
        'Directories': check_directories(),
        'Source Files': check_files(),
        'Dataset': check_dataset(),
        'Imports': check_imports(),
    }
    
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    
    for check_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{check_name:<20} {status}")
    
    print("="*80)
    
    all_passed = all(results.values())
    if all_passed:
        print("\n✓ All checks passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Train models: python src/train.py")
        print("2. Make predictions: python src/predict.py --model models/Custom_CNN_model.h5 --audio audio.flac")
    else:
        print("\n✗ Some checks failed. Please fix the issues before proceeding.")
        print("\nCommon solutions:")
        print("1. Install missing packages: pip install -r requirements.txt")
        print("2. Download dataset: https://www.openslr.org/12")
        print("3. Check directory structure and source files")
    
    print("\n" + "="*80 + "\n")
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
