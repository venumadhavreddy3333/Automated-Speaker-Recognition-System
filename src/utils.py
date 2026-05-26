"""
Utility functions for the Speaker Recognition System.

This module provides helper functions for data processing, visualization,
and model evaluation.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from pathlib import Path


def create_directories():
    """
    Create necessary directories if they don't exist.
    
    Returns:
        dict: Dictionary with paths to all required directories
    """
    dirs = {
        'dataset': 'dataset',
        'models': 'models',
        'outputs': 'outputs'
    }
    
    for dir_path in dirs.values():
        os.makedirs(dir_path, exist_ok=True)
    
    return dirs


def get_speaker_id_from_path(file_path):
    """
    Extract speaker ID from LibriSpeech file path.
    
    Args:
        file_path (str): Path to audio file
        
    Returns:
        str: Speaker ID
    """
    # Format: dataset/LibriSpeech/train-clean-100/speaker_id/chapter_id/audio.flac
    parts = file_path.split(os.sep)
    speaker_id = None
    for i, part in enumerate(parts):
        if part in ['train-clean-100', 'train-clean-360', 'train-other-500']:
            if i + 1 < len(parts):
                speaker_id = parts[i + 1]
                break
    return speaker_id


def plot_training_history(history, model_name, output_dir='outputs'):
    """
    Plot training history (loss and accuracy).
    
    Args:
        history: Keras history object from model.fit()
        model_name (str): Name of the model
        output_dir (str): Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title(f'{model_name} - Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title(f'{model_name} - Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'{model_name}_training_history.png'), dpi=300)
    print(f"Training history plot saved: {output_dir}/{model_name}_training_history.png")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, speaker_ids, model_name, output_dir='outputs'):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true (np.array): True labels
        y_pred (np.array): Predicted labels
        speaker_ids (list): List of speaker IDs
        model_name (str): Name of the model
        output_dir (str): Directory to save plots
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=speaker_ids[:len(set(y_true))],
                yticklabels=speaker_ids[:len(set(y_true))])
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted Speaker')
    plt.ylabel('True Speaker')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f'{model_name}_confusion_matrix.png'), dpi=300)
    print(f"Confusion matrix saved: {output_dir}/{model_name}_confusion_matrix.png")
    plt.close()


def save_evaluation_report(y_true, y_pred, speaker_ids, model_name, output_dir='outputs'):
    """
    Save evaluation metrics to a text file.
    
    Args:
        y_true (np.array): True labels
        y_pred (np.array): Predicted labels
        speaker_ids (list): List of speaker IDs
        model_name (str): Name of the model
        output_dir (str): Directory to save reports
    """
    # Get unique speakers from y_true
    unique_speakers = sorted(list(set(y_true)))
    speaker_labels = [speaker_ids[i] for i in unique_speakers]
    
    report = classification_report(y_true, y_pred, target_names=speaker_labels)
    
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, f'{model_name}_evaluation_report.txt')
    
    with open(report_path, 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write("=" * 80 + "\n")
        f.write(report)
    
    print(f"Evaluation report saved: {report_path}")


def add_white_noise(audio, noise_factor=0.005):
    """
    Add white noise to audio signal.
    
    Args:
        audio (np.array): Audio signal
        noise_factor (float): Noise amplitude factor
        
    Returns:
        np.array: Audio with added noise
    """
    noise = np.random.randn(len(audio))
    augmented_audio = audio + noise_factor * noise
    return augmented_audio


def normalize_audio(audio, target_db=-20):
    """
    Normalize audio to a target loudness level.
    
    Args:
        audio (np.array): Audio signal
        target_db (float): Target loudness in dB
        
    Returns:
        np.array: Normalized audio
    """
    # Calculate RMS
    rms = np.sqrt(np.mean(audio ** 2))
    
    # Calculate gain
    if rms > 0:
        current_db = 20 * np.log10(rms)
        gain_db = target_db - current_db
        gain_linear = 10 ** (gain_db / 20)
        normalized_audio = audio * gain_linear
    else:
        normalized_audio = audio
    
    return normalized_audio


def ensure_audio_length(audio, target_length):
    """
    Pad or truncate audio to target length.
    
    Args:
        audio (np.array): Audio signal
        target_length (int): Target length
        
    Returns:
        np.array: Audio with target length
    """
    if len(audio) >= target_length:
        return audio[:target_length]
    else:
        padding = np.zeros(target_length - len(audio))
        return np.concatenate([audio, padding])


def print_model_summary(model, model_name):
    """
    Print and save model summary.
    
    Args:
        model: Keras model
        model_name (str): Name of the model
    """
    print(f"\n{'=' * 80}")
    print(f"Model: {model_name}")
    print(f"{'=' * 80}")
    model.summary()
    print(f"{'=' * 80}\n")
