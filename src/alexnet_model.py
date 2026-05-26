"""
AlexNet-Inspired Model for Speaker Recognition.

This module implements a speaker recognition model inspired by the AlexNet architecture.
Adapted for 1D audio features (MFCC) instead of 2D images.

AlexNet adaptations:
- Multiple Conv1D layers with increasing filter sizes
- MaxPooling for dimensionality reduction
- Dense layers with high capacity
- ReLU activations throughout
- Dropout for regularization
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def create_alexnet_model(input_shape, num_speakers, learning_rate=0.001):
    """
    Create an AlexNet-inspired model for speaker recognition.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled AlexNet model
    """
    
    model = models.Sequential([
        # Layer 1: Conv + MaxPool (original: 11x11 conv, adapted to 11 kernel)
        layers.Conv1D(filters=96, kernel_size=11, strides=4, padding='same',
                     activation='relu', input_shape=input_shape,
                     name='alexnet_conv1d_1'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_1'),
        layers.Dropout(0.2, name='alexnet_dropout_1'),
        
        # Layer 2: Conv + MaxPool (original: 5x5 conv)
        layers.Conv1D(filters=256, kernel_size=5, padding='same',
                     activation='relu', name='alexnet_conv1d_2'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_2'),
        layers.Dropout(0.2, name='alexnet_dropout_2'),
        
        # Layer 3: Conv (original: 3x3 conv)
        layers.Conv1D(filters=384, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_3'),
        layers.Dropout(0.2, name='alexnet_dropout_3'),
        
        # Layer 4: Conv (original: 3x3 conv)
        layers.Conv1D(filters=384, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_4'),
        layers.Dropout(0.2, name='alexnet_dropout_4'),
        
        # Layer 5: Conv + MaxPool (original: 3x3 conv)
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_5'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_5'),
        layers.Dropout(0.2, name='alexnet_dropout_5'),
        
        # Flatten
        layers.Flatten(name='alexnet_flatten'),
        
        # Fully Connected Layer 6 (original: 4096)
        layers.Dense(4096, activation='relu', name='alexnet_dense_1'),
        layers.Dropout(0.5, name='alexnet_dropout_6'),
        
        # Fully Connected Layer 7 (original: 4096)
        layers.Dense(4096, activation='relu', name='alexnet_dense_2'),
        layers.Dropout(0.5, name='alexnet_dropout_7'),
        
        # Output Layer
        layers.Dense(num_speakers, activation='softmax', name='alexnet_output')
    ])
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def create_alexnet_model_v2(input_shape, num_speakers, learning_rate=0.001):
    """
    Create an improved AlexNet-inspired model with batch normalization.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled AlexNet model with batch normalization
    """
    
    model = models.Sequential([
        # Layer 1: Conv + MaxPool
        layers.Conv1D(filters=128, kernel_size=11, strides=4, padding='same',
                     activation='relu', input_shape=input_shape,
                     name='alexnet_conv1d_1'),
        layers.BatchNormalization(name='alexnet_bn_1'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_1'),
        layers.Dropout(0.3, name='alexnet_dropout_1'),
        
        # Layer 2: Conv + MaxPool
        layers.Conv1D(filters=256, kernel_size=5, padding='same',
                     activation='relu', name='alexnet_conv1d_2'),
        layers.BatchNormalization(name='alexnet_bn_2'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_2'),
        layers.Dropout(0.3, name='alexnet_dropout_2'),
        
        # Layer 3: Conv
        layers.Conv1D(filters=384, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_3'),
        layers.BatchNormalization(name='alexnet_bn_3'),
        layers.Dropout(0.3, name='alexnet_dropout_3'),
        
        # Layer 4: Conv
        layers.Conv1D(filters=384, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_4'),
        layers.BatchNormalization(name='alexnet_bn_4'),
        layers.Dropout(0.3, name='alexnet_dropout_4'),
        
        # Layer 5: Conv + MaxPool
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='alexnet_conv1d_5'),
        layers.BatchNormalization(name='alexnet_bn_5'),
        layers.MaxPooling1D(pool_size=3, strides=2, padding='same',
                           name='alexnet_maxpool_5'),
        layers.Dropout(0.3, name='alexnet_dropout_5'),
        
        # Global Average Pooling
        layers.GlobalAveragePooling1D(name='alexnet_global_avg_pool'),
        
        # Fully Connected Layers
        layers.Dense(2048, activation='relu', name='alexnet_dense_1'),
        layers.BatchNormalization(name='alexnet_bn_6'),
        layers.Dropout(0.5, name='alexnet_dropout_6'),
        
        layers.Dense(1024, activation='relu', name='alexnet_dense_2'),
        layers.BatchNormalization(name='alexnet_bn_7'),
        layers.Dropout(0.5, name='alexnet_dropout_7'),
        
        layers.Dense(512, activation='relu', name='alexnet_dense_3'),
        layers.Dropout(0.4, name='alexnet_dropout_8'),
        
        # Output Layer
        layers.Dense(num_speakers, activation='softmax', name='alexnet_output')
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
    Get configuration dictionary for AlexNet model.
    
    Args:
        input_shape (tuple): Input shape
        num_speakers (int): Number of speakers
        
    Returns:
        dict: Model configuration
    """
    config = {
        'model_name': 'AlexNet',
        'input_shape': input_shape,
        'num_speakers': num_speakers,
        'architecture': 'Conv1D (5 layers) + Dense (2-3 layers)',
        'description': 'AlexNet-inspired model with 5 convolutional layers adapted for 1D audio'
    }
    return config
