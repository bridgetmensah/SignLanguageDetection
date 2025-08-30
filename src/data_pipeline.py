"""
Data pipeline for sign language detection system.
Handles dataset loading, preprocessing, and augmentation.
"""

import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
from tqdm import tqdm


class SignLanguageDataset(Dataset):
    """Custom dataset class for sign language images."""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        label = self.labels[idx]
        return image, label


class DataPipeline:
    """Main data pipeline class for preprocessing and loading data."""
    
    def __init__(self, data_dir, image_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.label_encoder = LabelEncoder()
        
        # Define transforms
        self.train_transform = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.val_transform = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def load_dataset(self, dataset_path):
        """Load dataset from directory structure or CSV file."""
        image_paths = []
        labels = []
        
        if os.path.isdir(dataset_path):
            # Load from directory structure
            for class_name in os.listdir(dataset_path):
                class_path = os.path.join(dataset_path, class_name)
                if os.path.isdir(class_path):
                    for image_name in os.listdir(class_path):
                        if image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                            image_paths.append(os.path.join(class_path, image_name))
                            labels.append(class_name)
        else:
            # Load from CSV file
            df = pd.read_csv(dataset_path)
            image_paths = df['image_path'].tolist()
            labels = df['label'].tolist()
        
        return image_paths, labels
    
    def prepare_data(self, dataset_path, test_size=0.2, val_size=0.1):
        """Prepare train, validation, and test datasets."""
        print("Loading dataset...")
        image_paths, labels = self.load_dataset(dataset_path)
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            image_paths, encoded_labels, test_size=test_size, 
            stratify=encoded_labels, random_state=42
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size/(1-test_size), 
            stratify=y_temp, random_state=42
        )
        
        print(f"Dataset split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create datasets
        train_dataset = SignLanguageDataset(X_train, y_train, self.train_transform)
        val_dataset = SignLanguageDataset(X_val, y_val, self.val_transform)
        test_dataset = SignLanguageDataset(X_test, y_test, self.val_transform)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, 
                                shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, 
                              shuffle=False, num_workers=4)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, 
                               shuffle=False, num_workers=4)
        
        return train_loader, val_loader, test_loader
    
    def get_class_distribution(self, labels):
        """Get class distribution for analysis."""
        unique, counts = np.unique(labels, return_counts=True)
        class_names = self.label_encoder.inverse_transform(unique)
        return dict(zip(class_names, counts))
    
    def visualize_samples(self, dataset, num_samples=8):
        """Visualize sample images from dataset."""
        fig, axes = plt.subplots(2, 4, figsize=(15, 8))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(dataset))):
            image, label = dataset[i]
            
            # Convert tensor to numpy for visualization
            if isinstance(image, torch.Tensor):
                image = image.permute(1, 2, 0).numpy()
                # Denormalize
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image = std * image + mean
                image = np.clip(image, 0, 1)
            
            axes[i].imshow(image)
            class_name = self.label_encoder.inverse_transform([label])[0]
            axes[i].set_title(f'Class: {class_name}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def extract_features_for_baseline(self, image_paths, labels):
        """Extract hand-crafted features for baseline model."""
        features = []
        
        print("Extracting features for baseline model...")
        for image_path in tqdm(image_paths):
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, self.image_size)
            
            # Extract various features
            feature_vector = []
            
            # Pixel intensities (flattened)
            feature_vector.extend(image.flatten())
            
            # Histogram features
            hist = cv2.calcHist([image], [0], None, [256], [0, 256])
            feature_vector.extend(hist.flatten())
            
            # Edge features using Canny
            edges = cv2.Canny(image, 50, 150)
            edge_density = np.sum(edges) / (image.shape[0] * image.shape[1])
            feature_vector.append(edge_density)
            
            # Texture features using LBP (simplified)
            # Calculate mean and std of pixel values
            feature_vector.extend([np.mean(image), np.std(image)])
            
            features.append(feature_vector)
        
        return np.array(features), np.array(labels)


def download_asl_dataset():
    """Download ASL dataset from Kaggle (requires Kaggle API setup)."""
    try:
        import kaggle
        print("Downloading ASL dataset from Kaggle...")
        kaggle.api.dataset_download_files('grassknoted/asl-alphabet', 
                                         path='./data/', unzip=True)
        print("Dataset downloaded successfully!")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please manually download the ASL dataset and place it in the data/ folder")


if __name__ == "__main__":
    # Example usage
    pipeline = DataPipeline(data_dir="./data/")
    
    # Download dataset if needed
    if not os.path.exists("./data/asl_alphabet_train"):
        download_asl_dataset()
    
    # Prepare data
    train_loader, val_loader, test_loader = pipeline.prepare_data("./data/asl_alphabet_train")
    
    print(f"Number of classes: {len(pipeline.label_encoder.classes_)}")
    print(f"Classes: {pipeline.label_encoder.classes_}")
