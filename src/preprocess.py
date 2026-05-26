"""
Data Preprocessing Module for Speaker Recognition System.

This module handles:
- Loading FLAC audio files
- Resampling to 16kHz
- Extracting MFCC features
- Normalizing data
- Splitting into train/test sets
"""

import os
import librosa
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import json


class AudioPreprocessor:
    """
    Handles audio preprocessing including loading, resampling, and feature extraction.
    """
    
    def __init__(self, sample_rate=16000, n_mfcc=40, n_fft=2048, hop_length=512):
        """
        Initialize the audio preprocessor.
        
        Args:
            sample_rate (int): Target sample rate (default: 16kHz)
            n_mfcc (int): Number of MFCC coefficients
            n_fft (int): FFT window size
            hop_length (int): Number of samples between successive frames
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.label_encoder = LabelEncoder()
        
    def load_audio(self, file_path):
        """
        Load audio file and resample to target sample rate.
        
        Args:
            file_path (str): Path to audio file
            
        Returns:
            tuple: (audio_signal, sample_rate) or (None, None) on error
        """
        try:
            # Load audio file
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio, self.sample_rate
        except Exception as e:
            print(f"Error loading audio file {file_path}: {str(e)}")
            return None, None
    
    def extract_mfcc(self, audio):
        """
        Extract MFCC features from audio signal.
        
        Args:
            audio (np.array): Audio signal
            
        Returns:
            np.array: MFCC features (n_mfcc, time_steps)
        """
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, 
                                    n_mfcc=self.n_mfcc, 
                                    n_fft=self.n_fft,
                                    hop_length=self.hop_length)
        return mfcc
    
    def normalize_mfcc(self, mfcc):
        """
        Normalize MFCC features (zero mean, unit variance).
        
        Args:
            mfcc (np.array): MFCC features
            
        Returns:
            np.array: Normalized MFCC features
        """
        mean = np.mean(mfcc, axis=1, keepdims=True)
        std = np.std(mfcc, axis=1, keepdims=True)
        normalized = (mfcc - mean) / (std + 1e-8)
        return normalized
    
    def process_audio_file(self, file_path):
        """
        Complete pipeline: load -> extract MFCC -> normalize.
        
        Args:
            file_path (str): Path to audio file
            
        Returns:
            tuple: (mfcc_features, sample_rate) or (None, None) on error
        """
        # Load audio
        audio, sr = self.load_audio(file_path)
        if audio is None:
            return None, None
        
        # Extract MFCC
        mfcc = self.extract_mfcc(audio)
        
        # Normalize
        mfcc_normalized = self.normalize_mfcc(mfcc)
        
        return mfcc_normalized, sr
    
    def reshape_for_cnn(self, mfcc_features):
        """
        Reshape MFCC features for CNN input.
        
        MFCC shape: (n_mfcc, time_steps)
        CNN input shape: (time_steps, n_mfcc, 1) for Conv1D
        
        Args:
            mfcc_features (np.array): MFCC features
            
        Returns:
            np.array: Reshaped features
        """
        # mfcc_features: (n_mfcc, time_steps)
        # Transpose to (time_steps, n_mfcc)
        reshaped = mfcc_features.T
        # Add channel dimension: (time_steps, n_mfcc, 1)
        reshaped = np.expand_dims(reshaped, axis=-1)
        return reshaped


class DatasetLoader:
    """
    Loads and prepares dataset from LibriSpeech.
    """
    
    def __init__(self, dataset_path, preprocessor):
        """
        Initialize dataset loader.
        
        Args:
            dataset_path (str): Path to LibriSpeech dataset
            preprocessor: AudioPreprocessor instance
        """
        self.dataset_path = dataset_path
        self.preprocessor = preprocessor
        self.speaker_ids = []
        self.file_paths = []
        self.labels = []
        
    def discover_audio_files(self, max_files_per_speaker=None):
        """
        Discover all FLAC audio files in dataset.
        
        Args:
            max_files_per_speaker (int): Max files to load per speaker (for testing)
            
        Returns:
            tuple: (file_paths, speaker_ids, labels)
        """
        file_paths = []
        speaker_labels = []
        speaker_set = set()
        
        # Walk through dataset directory
        for root, dirs, files in os.walk(self.dataset_path):
            for file in files:
                if file.endswith('.flac'):
                    file_path = os.path.join(root, file)
                    
                    # Extract speaker ID from path
                    # Format: dataset/LibriSpeech/train-clean-100/speaker_id/chapter_id/audio.flac
                    parts = file_path.split(os.sep)
                    
                    # Find speaker ID
                    speaker_id = None
                    for i, part in enumerate(parts):
                        if part in ['train-clean-100', 'train-clean-360', 'train-other-500']:
                            if i + 1 < len(parts):
                                speaker_id = parts[i + 1]
                                break
                    
                    if speaker_id is not None:
                        speaker_set.add(speaker_id)
                        file_paths.append(file_path)
                        speaker_labels.append(speaker_id)
        
        self.speaker_ids = sorted(list(speaker_set))
        self.file_paths = file_paths
        self.labels = speaker_labels
        
        print(f"Found {len(self.file_paths)} audio files")
        print(f"Found {len(self.speaker_ids)} unique speakers")
        
        return self.file_paths, self.speaker_ids, self.labels
    
    def load_and_process_dataset(self, max_samples=None, max_files_per_speaker=None):
        """
        Load, process, and prepare dataset.
        
        Args:
            max_samples (int): Maximum number of samples to load
            max_files_per_speaker (int): Max files per speaker
            
        Returns:
            tuple: (X, y, speaker_ids) where X is features and y is encoded labels
        """
        if not self.file_paths:
            self.discover_audio_files()
        
        X = []
        y = []
        
        # Limit samples per speaker if specified
        if max_files_per_speaker:
            speaker_counts = {}
            file_paths_filtered = []
            labels_filtered = []
            
            for fp, label in zip(self.file_paths, self.labels):
                if speaker_counts.get(label, 0) < max_files_per_speaker:
                    file_paths_filtered.append(fp)
                    labels_filtered.append(label)
                    speaker_counts[label] = speaker_counts.get(label, 0) + 1
            
            self.file_paths = file_paths_filtered
            self.labels = labels_filtered
        
        # Limit total samples if specified
        if max_samples:
            self.file_paths = self.file_paths[:max_samples]
            self.labels = self.labels[:max_samples]
        
        print(f"Processing {len(self.file_paths)} audio files...")
        
        # Process each audio file
        for i, (file_path, speaker_id) in enumerate(zip(self.file_paths, self.labels)):
            if (i + 1) % 10 == 0:
                print(f"Processing file {i + 1}/{len(self.file_paths)}")
            
            # Process audio
            mfcc, sr = self.preprocessor.process_audio_file(file_path)
            
            if mfcc is None:
                continue
            
            # Reshape for CNN
            mfcc_reshaped = self.preprocessor.reshape_for_cnn(mfcc)
            
            X.append(mfcc_reshaped)
            y.append(speaker_id)
        
        # Convert to numpy arrays
        X = np.array(X)
        
        # Encode labels
        y_encoded = self.preprocessor.label_encoder.fit_transform(y)
        y_encoded = np.array(y_encoded)
        
        print(f"Dataset shape: {X.shape}")
        print(f"Labels shape: {y_encoded.shape}")
        
        return X, y_encoded, self.speaker_ids
    
    def get_train_test_split(self, X, y, test_size=0.2, random_state=42):
        """
        Split dataset into train and test sets.
        
        Args:
            X (np.array): Feature array
            y (np.array): Label array
            test_size (float): Proportion of test set
            random_state (int): Random seed
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test


def verify_dataset_structure(dataset_path):
    """
    Verify LibriSpeech dataset structure.
    
    Args:
        dataset_path (str): Path to dataset
        
    Returns:
        bool: True if dataset structure is valid
    """
    if not os.path.exists(dataset_path):
        print(f"Dataset path does not exist: {dataset_path}")
        return False
    
    # Check for expected subdirectories
    expected_dirs = ['train-clean-100', 'train-clean-360', 'train-other-500']
    found_subset = False
    
    for subset in expected_dirs:
        subset_path = os.path.join(dataset_path, subset)
        if os.path.exists(subset_path):
            found_subset = True
            print(f"Found subset: {subset}")
    
    if not found_subset:
        print("No valid LibriSpeech subsets found!")
        return False
    
    return True
