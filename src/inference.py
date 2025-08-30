"""
Inference utilities for real-time sign language detection.
Handles model loading, preprocessing, and prediction.
"""

import torch
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import mediapipe as mp
from sklearn.preprocessing import LabelEncoder
import pickle
import os


class SignLanguageInference:
    """Real-time inference class for sign language detection."""
    
    def __init__(self, model_path, label_encoder_path=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.label_encoder = None
        self.transform = None
        
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Load model and preprocessing
        self.load_model(model_path)
        if label_encoder_path:
            self.load_label_encoder(label_encoder_path)
        
        # Setup preprocessing transform
        self.setup_transform()
    
    def load_model(self, model_path):
        """Load trained PyTorch model."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Determine model architecture from checkpoint or filename
            if 'model_type' in checkpoint:
                model_type = checkpoint['model_type']
            else:
                # Infer from filename
                if 'cnn' in model_path.lower():
                    model_type = 'cnn'
                elif 'resnet' in model_path.lower():
                    model_type = 'resnet'
                elif 'mlp' in model_path.lower():
                    model_type = 'mlp'
                else:
                    model_type = 'cnn'  # default
            
            # Load model architecture
            from .models import get_model
            num_classes = checkpoint.get('num_classes', 26)  # ASL alphabet default
            self.model = get_model(model_type, num_classes)
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            print(f"Model loaded successfully from {model_path}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def load_label_encoder(self, label_encoder_path):
        """Load label encoder."""
        try:
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            print(f"Label encoder loaded from {label_encoder_path}")
        except Exception as e:
            print(f"Error loading label encoder: {e}")
            # Create default encoder for ASL alphabet
            self.label_encoder = LabelEncoder()
            self.label_encoder.classes_ = np.array([chr(i) for i in range(ord('A'), ord('Z')+1)])
    
    def setup_transform(self):
        """Setup image preprocessing transform."""
        self.transform = A.Compose([
            A.Resize(height=224, width=224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def preprocess_image(self, image):
        """Preprocess image for model input."""
        if isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        transformed = self.transform(image=image)
        tensor_image = transformed['image'].unsqueeze(0)  # Add batch dimension
        
        return tensor_image.to(self.device)
    
    def extract_hand_region(self, image):
        """Extract hand region using MediaPipe."""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        if results.multi_hand_landmarks:
            # Get first hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get bounding box coordinates
            h, w, _ = image.shape
            x_coords = [landmark.x * w for landmark in hand_landmarks.landmark]
            y_coords = [landmark.y * h for landmark in hand_landmarks.landmark]
            
            x_min, x_max = int(min(x_coords)), int(max(x_coords))
            y_min, y_max = int(min(y_coords)), int(max(y_coords))
            
            # Add padding
            padding = 20
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w, x_max + padding)
            y_max = min(h, y_max + padding)
            
            # Extract hand region
            hand_region = image[y_min:y_max, x_min:x_max]
            
            return hand_region, (x_min, y_min, x_max, y_max), hand_landmarks
        
        return None, None, None
    
    def predict(self, image, return_probabilities=False):
        """Make prediction on image."""
        if self.model is None:
            raise ValueError("Model not loaded")
        
        # Preprocess image
        tensor_image = self.preprocess_image(image)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(tensor_image)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = predicted.item()
            confidence_score = confidence.item()
            
            # Convert to class name if label encoder is available
            if self.label_encoder is not None:
                class_name = self.label_encoder.inverse_transform([predicted_class])[0]
            else:
                class_name = f"Class_{predicted_class}"
            
            if return_probabilities:
                all_probs = probabilities.cpu().numpy()[0]
                return class_name, confidence_score, all_probs
            else:
                return class_name, confidence_score
    
    def predict_from_webcam(self, confidence_threshold=0.7):
        """Real-time prediction from webcam."""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Starting real-time sign language detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        prediction_history = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Extract hand region
            hand_region, bbox, landmarks = self.extract_hand_region(frame)
            
            if hand_region is not None and hand_region.size > 0:
                try:
                    # Make prediction
                    class_name, confidence = self.predict(hand_region)
                    
                    # Store prediction history for smoothing
                    if confidence > confidence_threshold:
                        prediction_history.append(class_name)
                        if len(prediction_history) > 10:
                            prediction_history.pop(0)
                    
                    # Get most common prediction for stability
                    if prediction_history:
                        from collections import Counter
                        most_common = Counter(prediction_history).most_common(1)[0][0]
                        display_text = f"{most_common} ({confidence:.2f})"
                    else:
                        display_text = "Low confidence"
                    
                    # Draw bounding box and prediction
                    x_min, y_min, x_max, y_max = bbox
                    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                    
                    # Draw landmarks
                    if landmarks:
                        self.mp_drawing.draw_landmarks(frame, landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Display prediction
                    cv2.putText(frame, display_text, (x_min, y_min - 10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    
                except Exception as e:
                    print(f"Prediction error: {e}")
            
            # Display frame
            cv2.imshow('Sign Language Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save current frame
                cv2.imwrite(f'captured_frame_{frame_count}.jpg', frame)
                print(f"Frame saved as captured_frame_{frame_count}.jpg")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def predict_from_image(self, image_path):
        """Predict from single image file."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Extract hand region
        hand_region, bbox, landmarks = self.extract_hand_region(image)
        
        if hand_region is not None:
            class_name, confidence = self.predict(hand_region)
            
            # Visualize result
            if bbox:
                x_min, y_min, x_max, y_max = bbox
                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.putText(image, f"{class_name} ({confidence:.2f})", 
                          (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Display result
            cv2.imshow('Prediction Result', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            return class_name, confidence
        else:
            print("No hand detected in the image")
            return None, 0.0


class TextToSpeechConverter:
    """Convert predicted text to speech."""
    
    def __init__(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)  # Speed of speech
            self.engine.setProperty('volume', 0.9)  # Volume level
            self.available = True
        except ImportError:
            print("pyttsx3 not available. Text-to-speech disabled.")
            self.available = False
    
    def speak(self, text):
        """Convert text to speech."""
        if self.available and text:
            self.engine.say(text)
            self.engine.runAndWait()
    
    def speak_async(self, text):
        """Convert text to speech asynchronously."""
        if self.available and text:
            self.engine.say(text)
            self.engine.startLoop(False)
            self.engine.iterate()
            self.engine.endLoop()


if __name__ == "__main__":
    # Example usage
    print("Inference utilities loaded successfully!")
    
    # Check if model exists
    model_path = "./models/best_model.pth"
    if os.path.exists(model_path):
        try:
            inference = SignLanguageInference(model_path)
            print("Inference system ready!")
        except Exception as e:
            print(f"Error initializing inference: {e}")
    else:
        print(f"Model not found at {model_path}. Train a model first.")
