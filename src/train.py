"""
Training Script for Speaker Recognition Models.

This script:
1. Loads and preprocesses the LibriSpeech dataset
2. Trains three different models: Custom CNN, AlexNet, VGG16
3. Evaluates each model
4. Generates evaluation metrics and visualizations
5. Saves trained models
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import argparse

# Import custom modules
from preprocess import AudioPreprocessor, DatasetLoader, verify_dataset_structure
from cnn_model import create_custom_cnn, create_custom_cnn_v2, get_model_config as get_cnn_config
from alexnet_model import create_alexnet_model, create_alexnet_model_v2, get_model_config as get_alexnet_config
from vgg16_model import create_vgg16_model, create_vgg16_model_v2, get_model_config as get_vgg16_config
from utils import (
    create_directories, plot_training_history, plot_confusion_matrix,
    save_evaluation_report, print_model_summary
)


class SpeakerRecognitionTrainer:
    """
    Main trainer class for speaker recognition system.
    """
    
    def __init__(self, dataset_path='dataset/LibriSpeech/train-clean-100',
                 batch_size=32, epochs=10, test_size=0.2, random_state=42):
        """
        Initialize trainer.
        
        Args:
            dataset_path (str): Path to dataset
            batch_size (int): Training batch size
            epochs (int): Number of training epochs
            test_size (float): Test set proportion
            random_state (int): Random seed
        """
        self.dataset_path = dataset_path
        self.batch_size = batch_size
        self.epochs = epochs
        self.test_size = test_size
        self.random_state = random_state
        
        # Create directories
        self.dirs = create_directories()
        
        # Initialize preprocessor
        self.preprocessor = AudioPreprocessor(
            sample_rate=16000,
            n_mfcc=40,
            n_fft=2048,
            hop_length=512
        )
        
        # Results dictionary
        self.results = {}
        
    def load_dataset(self, max_samples=None, max_files_per_speaker=None):
        """
        Load and preprocess dataset.
        
        Args:
            max_samples (int): Maximum number of samples to load
            max_files_per_speaker (int): Max files per speaker
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, speaker_ids)
        """
        print("\n" + "="*80)
        print("LOADING DATASET")
        print("="*80)
        
        # Verify dataset structure
        if not verify_dataset_structure(self.dataset_path):
            print("ERROR: Invalid dataset structure!")
            return None
        
        # Create dataset loader
        loader = DatasetLoader(self.dataset_path, self.preprocessor)
        
        # Load and process dataset
        X, y, speaker_ids = loader.load_and_process_dataset(
            max_samples=max_samples,
            max_files_per_speaker=max_files_per_speaker
        )
        
        if X is None or len(X) == 0:
            print("ERROR: No data loaded!")
            return None
        
        # Split into train/test
        X_train, X_test, y_train, y_test = loader.get_train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        print(f"Speaker IDs: {len(speaker_ids)}")
        print(f"Train samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test, speaker_ids
    
    def train_model(self, model, X_train, X_test, y_train, y_test, model_name):
        """
        Train a model.
        
        Args:
            model: Keras model
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            model_name (str): Name of model
            
        Returns:
            tuple: (trained_model, history)
        """
        print("\n" + "="*80)
        print(f"TRAINING: {model_name}")
        print("="*80)
        
        # Print model summary
        print_model_summary(model, model_name)
        
        # Train model
        history = model.fit(
            X_train, y_train,
            batch_size=self.batch_size,
            epochs=self.epochs,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        # Save model
        model_path = os.path.join(self.dirs['models'], f'{model_name}_model.h5')
        model.save(model_path)
        print(f"\nModel saved: {model_path}")
        
        return model, history
    
    def evaluate_model(self, model, X_test, y_test, speaker_ids, model_name):
        """
        Evaluate model on test set.
        
        Args:
            model: Keras model
            X_test: Test features
            y_test: Test labels
            speaker_ids: List of speaker IDs
            model_name (str): Name of model
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*80}")
        
        # Get predictions
        y_pred_probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        # Plot confusion matrix
        plot_confusion_matrix(y_test, y_pred, speaker_ids, model_name, self.dirs['outputs'])
        
        # Save evaluation report
        save_evaluation_report(y_test, y_pred, speaker_ids, model_name, self.dirs['outputs'])
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        }
        
        return metrics, y_pred
    
    def train_all_models(self, X_train, X_test, y_train, y_test, speaker_ids):
        """
        Train all three models.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            speaker_ids: List of speaker IDs
        """
        input_shape = X_train.shape[1:]
        num_speakers = len(np.unique(y_train))
        
        # Dictionary to store all results
        all_results = {}
        
        # Train Custom CNN
        print("\n" + "#"*80)
        print("# Custom CNN Model")
        print("#"*80)
        cnn_model = create_custom_cnn_v2(input_shape, num_speakers)
        cnn_model, cnn_history = self.train_model(cnn_model, X_train, X_test, y_train, y_test, 'Custom_CNN')
        plot_training_history(cnn_history, 'Custom_CNN', self.dirs['outputs'])
        cnn_metrics, cnn_pred = self.evaluate_model(cnn_model, X_test, y_test, speaker_ids, 'Custom_CNN')
        all_results['Custom_CNN'] = cnn_metrics
        
        # Train AlexNet
        print("\n" + "#"*80)
        print("# AlexNet-Inspired Model")
        print("#"*80)
        alexnet_model = create_alexnet_model_v2(input_shape, num_speakers)
        alexnet_model, alexnet_history = self.train_model(alexnet_model, X_train, X_test, y_train, y_test, 'AlexNet')
        plot_training_history(alexnet_history, 'AlexNet', self.dirs['outputs'])
        alexnet_metrics, alexnet_pred = self.evaluate_model(alexnet_model, X_test, y_test, speaker_ids, 'AlexNet')
        all_results['AlexNet'] = alexnet_metrics
        
        # Train VGG16
        print("\n" + "#"*80)
        print("# VGG16-Inspired Model")
        print("#"*80)
        vgg16_model = create_vgg16_model_v2(input_shape, num_speakers)
        vgg16_model, vgg16_history = self.train_model(vgg16_model, X_train, X_test, y_train, y_test, 'VGG16')
        plot_training_history(vgg16_history, 'VGG16', self.dirs['outputs'])
        vgg16_metrics, vgg16_pred = self.evaluate_model(vgg16_model, X_test, y_test, speaker_ids, 'VGG16')
        all_results['VGG16'] = vgg16_metrics
        
        # Save results summary
        self.save_results_summary(all_results)
        
        return all_results
    
    def save_results_summary(self, results):
        """
        Save summary of all results.
        
        Args:
            results (dict): Dictionary with all model results
        """
        summary_path = os.path.join(self.dirs['outputs'], 'training_results_summary.json')
        
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        print(f"\nResults summary saved: {summary_path}")
        
        # Print comparison
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-"*80)
        for model_name, metrics in results.items():
            print(f"{model_name:<15} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} {metrics['f1_score']:<12.4f}")
        print("="*80)
        
        # Find best model
        best_model = max(results, key=lambda x: results[x]['accuracy'])
        print(f"\nBest Model (by Accuracy): {best_model}")
        print(f"Accuracy: {results[best_model]['accuracy']:.4f}")


def main():
    """
    Main function to run training pipeline.
    """
    parser = argparse.ArgumentParser(description='Train speaker recognition models')
    parser.add_argument('--dataset', type=str, default='dataset/LibriSpeech/train-clean-100',
                       help='Path to dataset')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size')
    parser.add_argument('--max-samples', type=int, default=None, help='Max samples to load')
    parser.add_argument('--max-files-per-speaker', type=int, default=None, 
                       help='Max files per speaker')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("SPEAKER RECOGNITION SYSTEM - TRAINING PIPELINE")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Test Size: {args.test_size}")
    print("="*80)
    
    # Create trainer
    trainer = SpeakerRecognitionTrainer(
        dataset_path=args.dataset,
        batch_size=args.batch_size,
        epochs=args.epochs,
        test_size=args.test_size
    )
    
    # Load dataset
    dataset = trainer.load_dataset(
        max_samples=args.max_samples,
        max_files_per_speaker=args.max_files_per_speaker
    )
    
    if dataset is None:
        print("ERROR: Failed to load dataset!")
        return
    
    X_train, X_test, y_train, y_test, speaker_ids = dataset
    
    # Train all models
    results = trainer.train_all_models(X_train, X_test, y_train, y_test, speaker_ids)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*80)
    print("Outputs saved in:")
    print(f"  Models: {trainer.dirs['models']}")
    print(f"  Results: {trainer.dirs['outputs']}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
