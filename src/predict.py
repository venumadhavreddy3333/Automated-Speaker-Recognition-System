"""
Prediction Script for Speaker Recognition System.

This script:
1. Loads a trained model
2. Accepts an audio file path
3. Extracts MFCC features
4. Predicts the speaker ID
5. Tests noise robustness
"""

import os
import sys
import numpy as np
import tensorflow as tf
import argparse
from pathlib import Path

# Import custom modules
from preprocess import AudioPreprocessor
from utils import add_white_noise, normalize_audio, ensure_audio_length


class SpeakerRecognitionPredictor:
    """
    Predictor class for speaker recognition.
    """
    
    def __init__(self, model_path, speaker_ids_file):
        """
        Initialize predictor with a trained model.
        
        Args:
            model_path (str): Path to saved model
            speaker_ids_file (str): Path to speaker IDs mapping
        """
        self.model_path = model_path
        self.model = None
        self.speaker_ids = []
        self.preprocessor = AudioPreprocessor(
            sample_rate=16000,
            n_mfcc=40,
            n_fft=2048,
            hop_length=512
        )
        
        # Load model and speaker IDs
        self.load_model()
        self.load_speaker_ids(speaker_ids_file)
    
    def load_model(self):
        """
        Load saved Keras model.
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded: {self.model_path}")
        except Exception as e:
            raise Exception(f"Error loading model: {str(e)}")
    
    def load_speaker_ids(self, speaker_ids_file):
        """
        Load speaker IDs mapping.
        
        Args:
            speaker_ids_file (str): Path to speaker IDs file (JSON or text)
        """
        if os.path.exists(speaker_ids_file):
            if speaker_ids_file.endswith('.json'):
                import json
                with open(speaker_ids_file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.speaker_ids = data
                    else:
                        self.speaker_ids = list(data.values())
            else:
                with open(speaker_ids_file, 'r') as f:
                    self.speaker_ids = [line.strip() for line in f.readlines()]
            
            print(f"Loaded {len(self.speaker_ids)} speaker IDs")
        else:
            print(f"Warning: Speaker IDs file not found: {speaker_ids_file}")
            self.speaker_ids = [f"Speaker_{i}" for i in range(100)]
    
    def predict_speaker(self, audio_file_path):
        """
        Predict speaker from audio file.
        
        Args:
            audio_file_path (str): Path to audio file
            
        Returns:
            dict: Prediction results
        """
        print(f"\nProcessing: {audio_file_path}")
        
        # Check file exists
        if not os.path.exists(audio_file_path):
            raise FileNotFoundError(f"Audio file not found: {audio_file_path}")
        
        try:
            # Load and process audio
            audio, sr = self.preprocessor.load_audio(audio_file_path)
            if audio is None:
                raise Exception("Failed to load audio file")
            
            # Extract MFCC
            mfcc = self.preprocessor.extract_mfcc(audio)
            mfcc_normalized = self.preprocessor.normalize_mfcc(mfcc)
            mfcc_reshaped = self.preprocessor.reshape_for_cnn(mfcc_normalized)
            
            # Add batch dimension
            X = np.expand_dims(mfcc_reshaped, axis=0)
            
            # Get predictions
            predictions = self.model.predict(X, verbose=0)
            pred_class = np.argmax(predictions[0])
            confidence = predictions[0][pred_class]
            
            # Get speaker ID
            if pred_class < len(self.speaker_ids):
                speaker_id = self.speaker_ids[pred_class]
            else:
                speaker_id = f"Speaker_{pred_class}"
            
            result = {
                'file': audio_file_path,
                'predicted_speaker': speaker_id,
                'speaker_id_index': int(pred_class),
                'confidence': float(confidence),
                'all_predictions': {
                    self.speaker_ids[i] if i < len(self.speaker_ids) else f"Speaker_{i}": 
                    float(predictions[0][i])
                    for i in range(min(5, len(predictions[0])))
                }
            }
            
            return result
            
        except Exception as e:
            raise Exception(f"Error processing audio: {str(e)}")
    
    def test_noise_robustness(self, audio_file_path, noise_factors=[0.001, 0.005, 0.01, 0.02]):
        """
        Test model robustness to white noise.
        
        Args:
            audio_file_path (str): Path to audio file
            noise_factors (list): Noise amplitude factors to test
            
        Returns:
            dict: Robustness test results
        """
        print(f"\n{'='*80}")
        print("NOISE ROBUSTNESS TEST")
        print(f"{'='*80}")
        print(f"Testing: {audio_file_path}")
        
        # Load audio
        audio, sr = self.preprocessor.load_audio(audio_file_path)
        if audio is None:
            raise Exception("Failed to load audio file")
        
        results = {
            'file': audio_file_path,
            'tests': []
        }
        
        # Test original
        print("\nTesting original audio...")
        original_result = self.predict_speaker(audio_file_path)
        results['original_prediction'] = original_result['predicted_speaker']
        results['original_confidence'] = original_result['confidence']
        
        # Test with noise
        for i, noise_factor in enumerate(noise_factors):
            print(f"\nTesting with noise factor: {noise_factor}")
            
            # Add noise
            noisy_audio = add_white_noise(audio, noise_factor=noise_factor)
            
            # Extract MFCC
            mfcc = self.preprocessor.extract_mfcc(noisy_audio)
            mfcc_normalized = self.preprocessor.normalize_mfcc(mfcc)
            mfcc_reshaped = self.preprocessor.reshape_for_cnn(mfcc_normalized)
            
            # Add batch dimension
            X = np.expand_dims(mfcc_reshaped, axis=0)
            
            # Get predictions
            predictions = self.model.predict(X, verbose=0)
            pred_class = np.argmax(predictions[0])
            confidence = predictions[0][pred_class]
            
            # Get speaker ID
            if pred_class < len(self.speaker_ids):
                speaker_id = self.speaker_ids[pred_class]
            else:
                speaker_id = f"Speaker_{pred_class}"
            
            # Check if prediction is still correct
            is_correct = (speaker_id == results['original_prediction'])
            
            test_result = {
                'noise_factor': noise_factor,
                'predicted_speaker': speaker_id,
                'confidence': float(confidence),
                'correct': is_correct
            }
            
            results['tests'].append(test_result)
            
            print(f"  Predicted: {speaker_id} (confidence: {confidence:.4f}) - {'✓' if is_correct else '✗'}")
        
        print(f"\n{'='*80}")
        
        return results
    
    def predict_batch(self, audio_dir):
        """
        Predict speakers for all audio files in a directory.
        
        Args:
            audio_dir (str): Directory containing audio files
            
        Returns:
            dict: Batch prediction results
        """
        results = {
            'directory': audio_dir,
            'predictions': []
        }
        
        audio_files = []
        for ext in ['*.flac', '*.wav', '*.mp3', '*.m4a']:
            audio_files.extend(Path(audio_dir).glob(ext))
        
        print(f"Found {len(audio_files)} audio files")
        
        for audio_file in audio_files:
            try:
                result = self.predict_speaker(str(audio_file))
                results['predictions'].append(result)
            except Exception as e:
                print(f"Error processing {audio_file}: {str(e)}")
        
        return results


def main():
    """
    Main function for prediction.
    """
    parser = argparse.ArgumentParser(description='Predict speaker from audio file')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--audio', type=str, help='Path to audio file')
    parser.add_argument('--speakers', type=str, help='Path to speaker IDs file')
    parser.add_argument('--noise-test', action='store_true', help='Test noise robustness')
    parser.add_argument('--batch-dir', type=str, help='Directory for batch prediction')
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("SPEAKER RECOGNITION - PREDICTION")
    print("="*80)
    
    # Determine speaker IDs file
    speaker_ids_file = args.speakers
    if not speaker_ids_file:
        # Try to find it automatically
        if os.path.exists('speaker_ids.json'):
            speaker_ids_file = 'speaker_ids.json'
        elif os.path.exists('speaker_ids.txt'):
            speaker_ids_file = 'speaker_ids.txt'
        else:
            speaker_ids_file = 'speaker_ids.json'
    
    # Initialize predictor
    predictor = SpeakerRecognitionPredictor(args.model, speaker_ids_file)
    
    # Single file prediction
    if args.audio:
        if args.noise_test:
            # Test noise robustness
            results = predictor.test_noise_robustness(args.audio)
        else:
            # Regular prediction
            result = predictor.predict_speaker(args.audio)
            print(f"\nPredicted Speaker: {result['predicted_speaker']}")
            print(f"Confidence: {result['confidence']:.4f}")
    
    # Batch prediction
    elif args.batch_dir:
        results = predictor.predict_batch(args.batch_dir)
        print(f"\nProcessed {len(results['predictions'])} files")
        for result in results['predictions']:
            print(f"  {Path(result['file']).name}: {result['predicted_speaker']} "
                  f"({result['confidence']:.4f})")
    
    else:
        print("Please provide --audio for single file prediction or --batch-dir for batch prediction")
    
    print("\n" + "="*80 + "\n")


if __name__ == '__main__':
    main()
