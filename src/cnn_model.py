"""
Custom CNN Model for Speaker Recognition.

This module implements a custom Convolutional Neural Network designed specifically
for speaker recognition from MFCC features.

Architecture:
- Conv1D layers for temporal feature extraction
- MaxPooling for dimensionality reduction
- Dense layers for classification
- Dropout for regularization
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def create_custom_cnn(input_shape, num_speakers, learning_rate=0.001):
    """
    Create a custom CNN model for speaker recognition.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled CNN model
    """
    
    model = models.Sequential([
        # Block 1
        layers.Conv1D(filters=32, kernel_size=3, padding='same', 
                     activation='relu', input_shape=input_shape,
                     name='conv1d_1'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_1'),
        layers.Dropout(0.2, name='dropout_1'),
        
        # Block 2
        layers.Conv1D(filters=64, kernel_size=3, padding='same', 
                     activation='relu', name='conv1d_2'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_2'),
        layers.Dropout(0.2, name='dropout_2'),
        
        # Block 3
        layers.Conv1D(filters=128, kernel_size=3, padding='same', 
                     activation='relu', name='conv1d_3'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_3'),
        layers.Dropout(0.2, name='dropout_3'),
        
        # Global Average Pooling
        layers.GlobalAveragePooling1D(name='global_avg_pool'),
        
        # Dense layers
        layers.Dense(256, activation='relu', name='dense_1'),
        layers.Dropout(0.3, name='dropout_4'),
        
        layers.Dense(128, activation='relu', name='dense_2'),
        layers.Dropout(0.3, name='dropout_5'),
        
        # Output layer
        layers.Dense(num_speakers, activation='softmax', name='output')
    ])
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def create_custom_cnn_v2(input_shape, num_speakers, learning_rate=0.001):
    """
    Create an improved custom CNN model with residual connections inspiration.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled CNN model
    """
    
    model = models.Sequential([
        # Block 1
        layers.Conv1D(filters=64, kernel_size=5, padding='same', 
                     activation='relu', input_shape=input_shape,
                     name='conv1d_1'),
        layers.Conv1D(filters=64, kernel_size=5, padding='same', 
                     activation='relu', name='conv1d_1b'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_1'),
        layers.BatchNormalization(name='bn_1'),
        layers.Dropout(0.3, name='dropout_1'),
        
        # Block 2
        layers.Conv1D(filters=128, kernel_size=5, padding='same', 
                     activation='relu', name='conv1d_2'),
        layers.Conv1D(filters=128, kernel_size=5, padding='same', 
                     activation='relu', name='conv1d_2b'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_2'),
        layers.BatchNormalization(name='bn_2'),
        layers.Dropout(0.3, name='dropout_2'),
        
        # Block 3
        layers.Conv1D(filters=256, kernel_size=3, padding='same', 
                     activation='relu', name='conv1d_3'),
        layers.Conv1D(filters=256, kernel_size=3, padding='same', 
                     activation='relu', name='conv1d_3b'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_3'),
        layers.BatchNormalization(name='bn_3'),
        layers.Dropout(0.3, name='dropout_3'),
        
        # Global pooling
        layers.GlobalMaxPooling1D(name='global_max_pool'),
        
        # Dense layers
        layers.Dense(512, activation='relu', name='dense_1'),
        layers.BatchNormalization(name='bn_4'),
        layers.Dropout(0.4, name='dropout_4'),
        
        layers.Dense(256, activation='relu', name='dense_2'),
        layers.BatchNormalization(name='bn_5'),
        layers.Dropout(0.4, name='dropout_5'),
        
        layers.Dense(128, activation='relu', name='dense_3'),
        layers.Dropout(0.3, name='dropout_6'),
        
        # Output layer
        layers.Dense(num_speakers, activation='softmax', name='output')
    ])
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def get_model_config(input_shape, num_speakers):
    """
    Get configuration dictionary for custom CNN.
    
    Args:
        input_shape (tuple): Input shape
        num_speakers (int): Number of speakers
        
    Returns:
        dict: Model configuration
    """
    config = {
        'model_name': 'Custom_CNN',
        'input_shape': input_shape,
        'num_speakers': num_speakers,
        'architecture': 'Conv1D + MaxPooling + Dense',
        'description': 'Custom CNN with 3 Conv blocks, global average pooling, and dense layers'
    }
    return config
