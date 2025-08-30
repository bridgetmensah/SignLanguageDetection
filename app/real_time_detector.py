"""
Real-time sign language detection application.
"""

import sys
import os
sys.path.append('../src')

import cv2
import torch
import numpy as np
from inference import SignLanguageInference, TextToSpeechConverter
import argparse


def main():
    parser = argparse.ArgumentParser(description='Real-time Sign Language Detection')
    parser.add_argument('--model', type=str, default='../models/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--encoder', type=str, default='../models/label_encoder.pkl',
                       help='Path to label encoder')
    parser.add_argument('--confidence', type=float, default=0.7,
                       help='Confidence threshold for predictions')
    parser.add_argument('--tts', action='store_true',
                       help='Enable text-to-speech')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Model not found at {args.model}")
        print("Please train a model first using the training notebooks.")
        return
    
    try:
        # Initialize inference system
        print("Initializing sign language detection system...")
        inference = SignLanguageInference(args.model, args.encoder)
        
        # Initialize TTS if requested
        tts = None
        if args.tts:
            tts = TextToSpeechConverter()
            if not tts.available:
                print("TTS not available, continuing without speech output")
        
        print("System ready! Starting webcam...")
        print("Controls:")
        print("  'q' - Quit")
        print("  's' - Save current frame")
        print("  't' - Toggle TTS (if enabled)")
        
        # Start real-time detection
        inference.predict_from_webcam(confidence_threshold=args.confidence)
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have:")
        print("1. Trained model at the specified path")
        print("2. Webcam connected and accessible")
        print("3. All dependencies installed")


if __name__ == "__main__":
    main()
