"""
models.py - MLP and 1D CNN architectures for the HAR project.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_mlp_model(input_shape=(561,), num_classes=6):
    """Builds the Multi-Layer Perceptron model for engineered features."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(256, activation='relu', name='dense_layer_1'),
        layers.Dropout(0.4, name='dropout_1'),
        layers.Dense(128, activation='relu', name='dense_layer_2'),
        layers.Dropout(0.3, name='dropout_2'),
        layers.Dense(num_classes, activation='softmax', name='output_layer')
    ], name='MLP_Model')
    return model


def build_cnn_model(input_shape=(128, 9), num_classes=6):
    """Builds the 1D Convolutional Neural Network model for raw signals."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        # Block 1
        layers.Conv1D(filters=64, kernel_size=7, activation='relu', padding='same', name='conv1d_1'),
        layers.Conv1D(filters=64, kernel_size=7, activation='relu', name='conv1d_2'),
        layers.MaxPooling1D(pool_size=2, name='maxpool_1'),
        layers.Dropout(0.3, name='dropout_cnn_1'),

        # Block 2
        layers.Conv1D(filters=128, kernel_size=5, activation='relu', name='conv1d_3'),
        layers.Conv1D(filters=128, kernel_size=5, activation='relu', name='conv1d_4'),
        layers.GlobalAveragePooling1D(name='global_avg_pool'),
        layers.Dropout(0.4, name='dropout_cnn_2'),

        # Dense Head
        layers.Dense(128, activation='relu', name='dense_head'),
        layers.Dropout(0.4, name='dropout_cnn_3'),
        layers.Dense(num_classes, activation='softmax', name='output_layer_cnn')
    ], name='CNN_1D_Model')
    return model
