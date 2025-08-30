"""
Model definitions for sign language detection system.
Includes Random Forest baseline, MLP, and CNN models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import numpy as np


class BaselineRandomForest:
    """Random Forest baseline model for sign language classification."""
    
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_trained = False
    
    def train(self, X_train, y_train):
        """Train the Random Forest model."""
        print("Training Random Forest baseline...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("Training completed!")
    
    def predict(self, X):
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance."""
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average='weighted')
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': predictions,
            'classification_report': classification_report(y_test, predictions),
            'confusion_matrix': confusion_matrix(y_test, predictions)
        }


class MLPClassifier(nn.Module):
    """Multi-Layer Perceptron for sign language classification."""
    
    def __init__(self, input_size, hidden_sizes, num_classes, dropout_rate=0.5):
        super(MLPClassifier, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_size),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        # Flatten input if needed
        if len(x.shape) > 2:
            x = x.view(x.size(0), -1)
        return self.network(x)


class CNNClassifier(nn.Module):
    """Convolutional Neural Network for sign language classification."""
    
    def __init__(self, num_classes, input_channels=3):
        super(CNNClassifier, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Pooling and dropout
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        
        # Calculate the size of flattened features
        # Assuming input size is 224x224
        self.feature_size = 256 * 14 * 14  # After 4 pooling operations: 224/16 = 14
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.feature_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Batch normalization for FC layers
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)
    
    def forward(self, x):
        # Convolutional layers with pooling
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        
        # Flatten
        x = x.view(-1, self.feature_size)
        
        # Fully connected layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class TransferLearningCNN(nn.Module):
    """Transfer learning CNN using pre-trained ResNet."""
    
    def __init__(self, num_classes, pretrained=True, freeze_features=True):
        super(TransferLearningCNN, self).__init__()
        
        # Load pre-trained ResNet18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Freeze feature extraction layers if specified
        if freeze_features:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace the final fully connected layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)
    
    def unfreeze_features(self):
        """Unfreeze feature extraction layers for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class EfficientNetClassifier(nn.Module):
    """EfficientNet-based classifier for better performance."""
    
    def __init__(self, num_classes, pretrained=True):
        super(EfficientNetClassifier, self).__init__()
        
        # Load pre-trained EfficientNet-B0
        try:
            from torchvision.models import efficientnet_b0
            self.backbone = efficientnet_b0(pretrained=pretrained)
            
            # Replace classifier
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
        except ImportError:
            # Fallback to ResNet if EfficientNet is not available
            print("EfficientNet not available, using ResNet18 instead")
            self.backbone = models.resnet18(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
    
    def forward(self, x):
        return self.backbone(x)


def get_model(model_type, num_classes, input_size=None, **kwargs):
    """Factory function to create models."""
    
    if model_type == 'baseline':
        return BaselineRandomForest(**kwargs)
    
    elif model_type == 'mlp':
        if input_size is None:
            input_size = 224 * 224 * 3  # Default for flattened RGB images
        hidden_sizes = kwargs.get('hidden_sizes', [512, 256, 128])
        dropout_rate = kwargs.get('dropout_rate', 0.5)
        return MLPClassifier(input_size, hidden_sizes, num_classes, dropout_rate)
    
    elif model_type == 'cnn':
        input_channels = kwargs.get('input_channels', 3)
        return CNNClassifier(num_classes, input_channels)
    
    elif model_type == 'resnet':
        pretrained = kwargs.get('pretrained', True)
        freeze_features = kwargs.get('freeze_features', True)
        return TransferLearningCNN(num_classes, pretrained, freeze_features)
    
    elif model_type == 'efficientnet':
        pretrained = kwargs.get('pretrained', True)
        return EfficientNetClassifier(num_classes, pretrained)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model creation
    num_classes = 26  # ASL alphabet
    
    # Test CNN model
    cnn_model = get_model('cnn', num_classes)
    print(f"CNN model created with {sum(p.numel() for p in cnn_model.parameters())} parameters")
    
    # Test MLP model
    mlp_model = get_model('mlp', num_classes, input_size=224*224*3)
    print(f"MLP model created with {sum(p.numel() for p in mlp_model.parameters())} parameters")
    
    # Test transfer learning model
    resnet_model = get_model('resnet', num_classes)
    print(f"ResNet model created with {sum(p.numel() for p in resnet_model.parameters())} parameters")
