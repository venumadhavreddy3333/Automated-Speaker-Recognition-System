"""
VGG16-Inspired Model for Speaker Recognition.

This module implements a speaker recognition model inspired by the VGG16 architecture.
Adapted for 1D audio features (MFCC) instead of 2D images.

VGG16 adaptations:
- Stacked Conv1D layers (2-4 layers per block)
- MaxPooling after each block
- Small kernel sizes (3)
- Deep architecture
- Dense layers at the end
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


def create_vgg16_model(input_shape, num_speakers, learning_rate=0.001):
    """
    Create a VGG16-inspired model for speaker recognition.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled VGG16 model
    """
    
    model = models.Sequential([
        # Block 1
        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                     activation='relu', input_shape=input_shape,
                     name='vgg16_block1_conv1d_1'),
        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block1_conv1d_2'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block1_maxpool'),
        layers.Dropout(0.2, name='vgg16_block1_dropout'),
        
        # Block 2
        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block2_conv1d_1'),
        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block2_conv1d_2'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block2_maxpool'),
        layers.Dropout(0.2, name='vgg16_block2_dropout'),
        
        # Block 3
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_1'),
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_2'),
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_3'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block3_maxpool'),
        layers.Dropout(0.2, name='vgg16_block3_dropout'),
        
        # Block 4
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_1'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_2'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_3'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block4_maxpool'),
        layers.Dropout(0.3, name='vgg16_block4_dropout'),
        
        # Block 5
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_1'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_2'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_3'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block5_maxpool'),
        layers.Dropout(0.3, name='vgg16_block5_dropout'),
        
        # Global Average Pooling
        layers.GlobalAveragePooling1D(name='vgg16_global_avg_pool'),
        
        # Fully Connected Layers
        layers.Dense(4096, activation='relu', name='vgg16_dense_1'),
        layers.Dropout(0.5, name='vgg16_dropout_1'),
        
        layers.Dense(4096, activation='relu', name='vgg16_dense_2'),
        layers.Dropout(0.5, name='vgg16_dropout_2'),
        
        layers.Dense(1024, activation='relu', name='vgg16_dense_3'),
        layers.Dropout(0.4, name='vgg16_dropout_3'),
        
        # Output Layer
        layers.Dense(num_speakers, activation='softmax', name='vgg16_output')
    ])
    
    # Compile model
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def create_vgg16_model_v2(input_shape, num_speakers, learning_rate=0.001):
    """
    Create an improved VGG16-inspired model with batch normalization.
    
    Args:
        input_shape (tuple): Shape of input (time_steps, n_mfcc, 1)
        num_speakers (int): Number of speakers (output classes)
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled VGG16 model with batch normalization
    """
    
    model = models.Sequential([
        # Block 1
        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                     activation='relu', input_shape=input_shape,
                     name='vgg16_block1_conv1d_1'),
        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block1_conv1d_2'),
        layers.BatchNormalization(name='vgg16_block1_bn'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block1_maxpool'),
        layers.Dropout(0.2, name='vgg16_block1_dropout'),
        
        # Block 2
        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block2_conv1d_1'),
        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block2_conv1d_2'),
        layers.BatchNormalization(name='vgg16_block2_bn'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block2_maxpool'),
        layers.Dropout(0.2, name='vgg16_block2_dropout'),
        
        # Block 3
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_1'),
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_2'),
        layers.Conv1D(filters=256, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block3_conv1d_3'),
        layers.BatchNormalization(name='vgg16_block3_bn'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block3_maxpool'),
        layers.Dropout(0.2, name='vgg16_block3_dropout'),
        
        # Block 4
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_1'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_2'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block4_conv1d_3'),
        layers.BatchNormalization(name='vgg16_block4_bn'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block4_maxpool'),
        layers.Dropout(0.3, name='vgg16_block4_dropout'),
        
        # Block 5
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_1'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_2'),
        layers.Conv1D(filters=512, kernel_size=3, padding='same',
                     activation='relu', name='vgg16_block5_conv1d_3'),
        layers.BatchNormalization(name='vgg16_block5_bn'),
        layers.MaxPooling1D(pool_size=2, strides=2, padding='same',
                           name='vgg16_block5_maxpool'),
        layers.Dropout(0.3, name='vgg16_block5_dropout'),
        
        # Global Average Pooling
        layers.GlobalAveragePooling1D(name='vgg16_global_avg_pool'),
        
        # Fully Connected Layers
        layers.Dense(2048, activation='relu', name='vgg16_dense_1'),
        layers.BatchNormalization(name='vgg16_dense_bn_1'),
        layers.Dropout(0.5, name='vgg16_dropout_1'),
        
        layers.Dense(1024, activation='relu', name='vgg16_dense_2'),
        layers.BatchNormalization(name='vgg16_dense_bn_2'),
        layers.Dropout(0.5, name='vgg16_dropout_2'),
        
        layers.Dense(512, activation='relu', name='vgg16_dense_3'),
        layers.BatchNormalization(name='vgg16_dense_bn_3'),
        layers.Dropout(0.4, name='vgg16_dropout_3'),
        
        # Output Layer
        layers.Dense(num_speakers, activation='softmax', name='vgg16_output')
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
    Get configuration dictionary for VGG16 model.
    
    Args:
        input_shape (tuple): Input shape
        num_speakers (int): Number of speakers
        
    Returns:
        dict: Model configuration
    """
    config = {
        'model_name': 'VGG16',
        'input_shape': input_shape,
        'num_speakers': num_speakers,
        'architecture': 'Conv1D (5 blocks with 2-3 layers each) + Dense',
        'description': 'VGG16-inspired model with stacked convolutional blocks adapted for 1D audio'
    }
    return config
