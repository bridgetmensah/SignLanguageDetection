"""
Utility functions for sign language detection system.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch
import cv2
from PIL import Image


def save_label_encoder(label_encoder, save_path):
    """Save label encoder to file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"Label encoder saved to {save_path}")


def load_label_encoder(load_path):
    """Load label encoder from file."""
    with open(load_path, 'rb') as f:
        label_encoder = pickle.load(f)
    print(f"Label encoder loaded from {load_path}")
    return label_encoder


def plot_class_distribution(labels, class_names=None, title="Class Distribution"):
    """Plot distribution of classes in dataset."""
    unique, counts = np.unique(labels, return_counts=True)
    
    if class_names is not None:
        labels_to_plot = [class_names[i] for i in unique]
    else:
        labels_to_plot = [f"Class {i}" for i in unique]
    
    plt.figure(figsize=(15, 8))
    bars = plt.bar(labels_to_plot, counts)
    plt.title(title)
    plt.xlabel('Classes')
    plt.ylabel('Number of Samples')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def create_model_comparison_plot(results_dict, metric='accuracy'):
    """Create comparison plot for different models."""
    models = list(results_dict.keys())
    scores = [results_dict[model][metric] for model in models]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
    plt.title(f'Model Comparison - {metric.title()}')
    plt.xlabel('Models')
    plt.ylabel(metric.title())
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


def calculate_model_size(model):
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb


def print_model_summary(model, input_size=(3, 224, 224)):
    """Print model summary with parameter count and size."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size = calculate_model_size(model)
    
    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    print(f"Model: {model.__class__.__name__}")
    print(f"Input size: {input_size}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: {model_size:.2f} MB")
    print("=" * 60)


def visualize_predictions(images, true_labels, predicted_labels, class_names, 
                         num_samples=8, figsize=(15, 10)):
    """Visualize model predictions with true and predicted labels."""
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        image = images[i]
        
        # Handle tensor images
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).numpy()
            # Denormalize if needed
            if image.min() < 0:
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image = std * image + mean
                image = np.clip(image, 0, 1)
        
        axes[i].imshow(image)
        
        true_class = class_names[true_labels[i]] if class_names else f"Class {true_labels[i]}"
        pred_class = class_names[predicted_labels[i]] if class_names else f"Class {predicted_labels[i]}"
        
        color = 'green' if true_labels[i] == predicted_labels[i] else 'red'
        axes[i].set_title(f'True: {true_class}\nPred: {pred_class}', color=color)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def create_detailed_classification_report(y_true, y_pred, class_names=None):
    """Create detailed classification report with visualizations."""
    # Classification report
    if class_names is not None:
        target_names = class_names
    else:
        target_names = [f'Class_{i}' for i in range(len(np.unique(y_true)))]
    
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    
    # Convert to DataFrame for better visualization
    import pandas as pd
    df_report = pd.DataFrame(report).transpose()
    
    print("DETAILED CLASSIFICATION REPORT")
    print("=" * 80)
    print(df_report.round(3))
    
    # Plot precision, recall, f1-score for each class
    classes = target_names
    precision = [report[cls]['precision'] for cls in classes]
    recall = [report[cls]['recall'] for cls in classes]
    f1_score = [report[cls]['f1-score'] for cls in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
    ax.bar(x, recall, width, label='Recall', alpha=0.8)
    ax.bar(x + width, f1_score, width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Classes')
    ax.set_ylabel('Score')
    ax.set_title('Per-Class Performance Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return report


def save_experiment_results(results, save_path):
    """Save experiment results to file."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Experiment results saved to {save_path}")


def load_experiment_results(load_path):
    """Load experiment results from file."""
    with open(load_path, 'rb') as f:
        results = pickle.load(f)
    print(f"Experiment results loaded from {load_path}")
    return results


def check_gpu_availability():
    """Check GPU availability and print system information."""
    print("SYSTEM INFORMATION")
    print("=" * 50)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
    else:
        print("CUDA not available. Using CPU.")
    
    print("=" * 50)


def preprocess_image_for_display(image):
    """Preprocess image for display purposes."""
    if isinstance(image, torch.Tensor):
        # Convert tensor to numpy
        if image.dim() == 4:  # Batch dimension
            image = image[0]
        image = image.permute(1, 2, 0).cpu().numpy()
        
        # Denormalize if needed
        if image.min() < 0:
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = std * image + mean
        
        image = np.clip(image, 0, 1)
    
    elif isinstance(image, np.ndarray):
        # Ensure proper range
        if image.max() > 1:
            image = image / 255.0
    
    return image


def create_training_summary(train_losses, val_losses, train_accs, val_accs, 
                          best_epoch, best_val_acc):
    """Create comprehensive training summary."""
    print("\nTRAINING SUMMARY")
    print("=" * 60)
    print(f"Total epochs: {len(train_losses)}")
    print(f"Best epoch: {best_epoch + 1}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Final training loss: {train_losses[-1]:.4f}")
    print(f"Final validation loss: {val_losses[-1]:.4f}")
    print(f"Final training accuracy: {train_accs[-1]:.4f}")
    print(f"Final validation accuracy: {val_accs[-1]:.4f}")
    
    # Check for overfitting
    if train_accs[-1] - val_accs[-1] > 0.1:
        print("\nWARNING: Possible overfitting detected!")
        print(f"Training-Validation accuracy gap: {train_accs[-1] - val_accs[-1]:.4f}")
    
    print("=" * 60)


if __name__ == "__main__":
    # Test utility functions
    check_gpu_availability()
    print("Utility functions loaded successfully!")
