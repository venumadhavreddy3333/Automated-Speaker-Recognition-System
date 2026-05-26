#!/usr/bin/env python3
"""
Quick Start Script for Speaker Recognition System

This script provides an interactive menu to quickly run common tasks:
- Verify system setup
- Download dataset (guide)
- Train models
- Make predictions
- Test noise robustness

Usage:
    python quickstart.py
"""

import sys
import os
import subprocess
from pathlib import Path


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)


def print_menu():
    """Print main menu."""
    print_header("SPEAKER RECOGNITION SYSTEM - QUICK START")
    print("\nSelect an option:")
    print("  1. Verify System Setup")
    print("  2. Download & Setup Dataset (instructions)")
    print("  3. Train All Models")
    print("  4. Train with Limited Data (testing)")
    print("  5. Make Prediction on Single Audio")
    print("  6. Test Noise Robustness")
    print("  7. Batch Prediction")
    print("  8. View Results Summary")
    print("  9. Exit")
    print()


def verify_setup():
    """Verify system setup."""
    print_header("VERIFYING SYSTEM SETUP")
    result = subprocess.run([sys.executable, 'verify_setup.py'])
    return result.returncode == 0


def download_dataset():
    """Show dataset download instructions."""
    print_header("DATASET SETUP INSTRUCTIONS")
    print("""
LibriSpeech Dataset (train-clean-100):

Step 1: Create dataset directory
    mkdir -p dataset

Step 2: Download the dataset
    - Option A (wget): 
      wget -P dataset https://www.openslr.org/resources/12/train-clean-100.tar.gz
    
    - Option B (curl):
      curl -L -o dataset/train-clean-100.tar.gz https://www.openslr.org/resources/12/train-clean-100.tar.gz
    
    - Option C (Manual):
      Visit https://www.openslr.org/12 and download train-clean-100.tar.gz

Step 3: Extract the archive
    cd dataset
    tar -xzf train-clean-100.tar.gz
    cd ..

Step 4: Verify extraction
    python -c "from src.preprocess import verify_dataset_structure; verify_dataset_structure('dataset/LibriSpeech/train-clean-100')"

Expected structure:
    dataset/LibriSpeech/train-clean-100/
    ├── 121/
    ├── 126/
    └── ...

Download time: 30-60 minutes (depending on connection)
Extraction time: 10-30 minutes
Total size: ~6GB
""")


def train_all_models():
    """Train all models."""
    print_header("TRAINING ALL MODELS")
    print("This will train Custom CNN, AlexNet, and VGG16 models.")
    print("Expected time: 2-8 hours (depending on GPU)")
    
    response = input("\nContinue? (yes/no): ").lower().strip()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return
    
    cmd = [
        sys.executable,
        'src/train.py',
        '--dataset', 'dataset/LibriSpeech/train-clean-100',
        '--batch-size', '32',
        '--epochs', '10'
    ]
    
    subprocess.run(cmd)


def train_limited():
    """Train with limited data for testing."""
    print_header("TRAINING WITH LIMITED DATA (FOR TESTING)")
    print("This will train on a small subset of data.")
    print("Expected time: 5-15 minutes")
    
    files_per_speaker = input("Files per speaker (default: 10): ").strip()
    if not files_per_speaker:
        files_per_speaker = '10'
    
    epochs = input("Number of epochs (default: 3): ").strip()
    if not epochs:
        epochs = '3'
    
    cmd = [
        sys.executable,
        'src/train.py',
        '--dataset', 'dataset/LibriSpeech/train-clean-100',
        '--max-files-per-speaker', files_per_speaker,
        '--batch-size', '16',
        '--epochs', epochs
    ]
    
    subprocess.run(cmd)


def single_prediction():
    """Make single prediction."""
    print_header("SINGLE AUDIO PREDICTION")
    
    model_path = input("Model path (default: models/Custom_CNN_model.h5): ").strip()
    if not model_path:
        model_path = 'models/Custom_CNN_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found: {model_path}")
        print("Train a model first: python quickstart.py -> option 3 or 4")
        return
    
    audio_path = input("Audio file path: ").strip()
    if not audio_path:
        print("Cancelled.")
        return
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    cmd = [
        sys.executable,
        'src/predict.py',
        '--model', model_path,
        '--audio', audio_path
    ]
    
    subprocess.run(cmd)


def noise_robustness_test():
    """Test noise robustness."""
    print_header("NOISE ROBUSTNESS TEST")
    
    model_path = input("Model path (default: models/Custom_CNN_model.h5): ").strip()
    if not model_path:
        model_path = 'models/Custom_CNN_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found: {model_path}")
        return
    
    audio_path = input("Audio file path: ").strip()
    if not audio_path:
        print("Cancelled.")
        return
    
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    cmd = [
        sys.executable,
        'src/predict.py',
        '--model', model_path,
        '--audio', audio_path,
        '--noise-test'
    ]
    
    subprocess.run(cmd)


def batch_prediction():
    """Batch prediction."""
    print_header("BATCH PREDICTION")
    
    model_path = input("Model path (default: models/Custom_CNN_model.h5): ").strip()
    if not model_path:
        model_path = 'models/Custom_CNN_model.h5'
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found: {model_path}")
        return
    
    batch_dir = input("Directory with audio files: ").strip()
    if not batch_dir:
        print("Cancelled.")
        return
    
    if not os.path.exists(batch_dir):
        print(f"Error: Directory not found: {batch_dir}")
        return
    
    cmd = [
        sys.executable,
        'src/predict.py',
        '--model', model_path,
        '--batch-dir', batch_dir
    ]
    
    subprocess.run(cmd)


def view_results():
    """View results summary."""
    print_header("RESULTS SUMMARY")
    
    results_file = 'outputs/training_results_summary.json'
    if not os.path.exists(results_file):
        print("Error: Results file not found.")
        print("Train models first: python quickstart.py -> option 3 or 4")
        return
    
    try:
        import json
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        print("\nModel Comparison:")
        print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-"*80)
        
        for model_name, metrics in results.items():
            print(f"{model_name:<15} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} {metrics['f1_score']:<12.4f}")
        
        # Find best model
        best_model = max(results, key=lambda x: results[x]['accuracy'])
        print(f"\nBest Model (by Accuracy): {best_model}")
        print(f"Accuracy: {results[best_model]['accuracy']:.4f}")
        
    except Exception as e:
        print(f"Error reading results: {e}")


def main():
    """Main function."""
    while True:
        print_menu()
        choice = input("Enter your choice (1-9): ").strip()
        
        if choice == '1':
            verify_setup()
        elif choice == '2':
            download_dataset()
        elif choice == '3':
            train_all_models()
        elif choice == '4':
            train_limited()
        elif choice == '5':
            single_prediction()
        elif choice == '6':
            noise_robustness_test()
        elif choice == '7':
            batch_prediction()
        elif choice == '8':
            view_results()
        elif choice == '9':
            print("\nGoodbye!")
            sys.exit(0)
        else:
            print("Invalid choice. Please try again.")
        
        input("\nPress Enter to continue...")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
