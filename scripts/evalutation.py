import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    classification_report
)
from tqdm import tqdm

# Import from existing files
from data_loading import loading_pipeline
from model_training import ImprovedModel, SynapseDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


def evaluate_model(model, dataloader, dataset_name="Test"):
    """
    Evaluate model and return predictions and true labels
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    print(f"\nEvaluating on {dataset_name} set...")
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # Get probabilities
            probs = F.softmax(outputs, dim=1)
            
            # Get predictions
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_metrics(y_true, y_pred, class_names=None):
    """
    Compute comprehensive classification metrics
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(np.unique(y_true)))]
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Weighted metrics (accounts for class imbalance)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'confusion_matrix': cm
    }
    
    return metrics


def plot_confusion_matrix(cm, class_names=None, title='Confusion Matrix', save_path=None):
    """
    Plot confusion matrix with annotations
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(cm.shape[0])]
    
    plt.figure(figsize=(10, 8))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    
    plt.title(f'{title}\n(Total Predictions: {cm.sum()})', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()
    
    # Also plot normalized version
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'})
    
    plt.title(f'{title} (Normalized)\nRow-wise Percentages', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        normalized_path = save_path.replace('.png', '_normalized.png')
        plt.savefig(normalized_path, dpi=300, bbox_inches='tight')
        print(f"Normalized confusion matrix saved to {normalized_path}")
    
    plt.show()


def plot_per_class_metrics(metrics, class_names=None, save_path=None):
    """
    Plot per-class precision, recall, and F1-score
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(metrics['precision_per_class']))]
    
    x = np.arange(len(class_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width, metrics['precision_per_class'], width, label='Precision', alpha=0.8)
    bars2 = ax.bar(x, metrics['recall_per_class'], width, label='Recall', alpha=0.8)
    bars3 = ax.bar(x + width, metrics['f1_per_class'], width, label='F1-Score', alpha=0.8)
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.set_ylim((0, 1.05))
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)
    
    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Per-class metrics plot saved to {save_path}")
    
    plt.show()


def print_evaluation_report(metrics, dataset_name="Test", class_names=None):
    """
    Print comprehensive evaluation report
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(metrics['precision_per_class']))]
    
    print("\n" + "="*70)
    print(f"{dataset_name} Set Evaluation Report".center(70))
    print("="*70)
    
    print(f"\n{'Overall Metrics':^70}")
    print("-"*70)
    print(f"{'Accuracy:':<30} {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"{'Precision (Macro):':<30} {metrics['precision_macro']:.4f}")
    print(f"{'Recall (Macro):':<30} {metrics['recall_macro']:.4f}")
    print(f"{'F1-Score (Macro):':<30} {metrics['f1_macro']:.4f}")
    print(f"{'Precision (Weighted):':<30} {metrics['precision_weighted']:.4f}")
    print(f"{'Recall (Weighted):':<30} {metrics['recall_weighted']:.4f}")
    print(f"{'F1-Score (Weighted):':<30} {metrics['f1_weighted']:.4f}")
    
    print(f"\n{'Per-Class Metrics':^70}")
    print("-"*70)
    print(f"{'Class':<15} {'Precision':<15} {'Recall':<15} {'F1-Score':<15}")
    print("-"*70)
    
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<15} "
              f"{metrics['precision_per_class'][i]:<15.4f} "
              f"{metrics['recall_per_class'][i]:<15.4f} "
              f"{metrics['f1_per_class'][i]:<15.4f}")
    
    print("="*70)
    
    # Confusion matrix summary
    cm = metrics['confusion_matrix']
    print(f"\n{'Confusion Matrix':^70}")
    print("-"*70)
    
    # Calculate per-class accuracy from confusion matrix
    print(f"{'Class':<15} {'Correct':<12} {'Total':<12} {'Accuracy':<15}")
    print("-"*70)
    for i, class_name in enumerate(class_names):
        correct = cm[i, i]
        total = cm[i, :].sum()
        acc = correct / total if total > 0 else 0
        print(f"{class_name:<15} {correct:<12} {total:<12} {acc:<15.4f} ({acc*100:.2f}%)")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    print("="*70)
    print("Model Evaluation Script".center(70))
    print("="*70)
    
    # Define class names (gestures)
    class_names = ['Gesture 00', 'Gesture 01', 'Gesture 02', 'Gesture 03', 'Gesture 04']
    
    # Load data
    print("\nLoading data...")
    X_train, X_val, X_test, y_train, y_val, y_test = loading_pipeline()
    
    # Create datasets and dataloaders
    BATCH_SIZE = 64
    
    trainset = SynapseDataset(X_train, y_train)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=4, pin_memory=True)
    
    valset = SynapseDataset(X_val, y_val)
    valloader = DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False, 
                          num_workers=4, pin_memory=True)
    
    testset = SynapseDataset(X_test, y_test)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=4, pin_memory=True)
    
    # Load model
    print("\nLoading trained model...")
    model = ImprovedModel(num_channels=8, num_classes=5).to(device)
    
    try:
        model.load_state_dict(torch.load('model/best_model_improved.pth', map_location=device))
        print("✓ Loaded improved model from 'model/best_model_improved.pth'")
    except FileNotFoundError:
        print("✗ Could not find 'model/best_model_improved.pth'")
    
    # Evaluate on all datasets
    datasets = [
        ("Train", trainloader, len(trainset)),
        ("Validation", valloader, len(valset)),
        ("Test", testloader, len(testset))
    ]
    
    all_results = {}
    
    for dataset_name, dataloader, dataset_size in datasets:
        print(f"\n{'='*70}")
        print(f"Evaluating {dataset_name} Set ({dataset_size} samples)".center(70))
        print(f"{'='*70}")
        
        # Get predictions
        y_true, y_pred, y_probs = evaluate_model(model, dataloader, dataset_name)
        
        # Compute metrics
        metrics = compute_metrics(y_true, y_pred, class_names)
        
        # Store results
        all_results[dataset_name] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_probs': y_probs,
            'metrics': metrics
        }
        
        # Print report
        print_evaluation_report(metrics, dataset_name, class_names)
        
        # Plot confusion matrix
        plot_confusion_matrix(
            metrics['confusion_matrix'], 
            class_names, 
            title=f'{dataset_name} Set Confusion Matrix',
            save_path=f'evaluation_metrics/{dataset_name.lower()}_confusion_matrix.png'
        )
        
        # Plot per-class metrics
        plot_per_class_metrics(
            metrics, 
            class_names,
            save_path=f'evaluation_metrics/{dataset_name.lower()}_per_class_metrics.png'
        )
    
    # Summary comparison
    print("\n" + "="*70)
    print("Summary Comparison Across All Sets".center(70))
    print("="*70)
    print(f"\n{'Metric':<25} {'Train':<15} {'Validation':<15} {'Test':<15}")
    print("-"*70)
    
    metric_names = [
        ('Accuracy', 'accuracy'),
        ('Precision (Macro)', 'precision_macro'),
        ('Recall (Macro)', 'recall_macro'),
        ('F1-Score (Macro)', 'f1_macro'),
        ('Precision (Weighted)', 'precision_weighted'),
        ('Recall (Weighted)', 'recall_weighted'),
        ('F1-Score (Weighted)', 'f1_weighted'),
    ]
    
    for display_name, metric_key in metric_names:
        train_val = all_results['Train']['metrics'][metric_key]
        val_val = all_results['Validation']['metrics'][metric_key]
        test_val = all_results['Test']['metrics'][metric_key]
        
        print(f"{display_name:<25} {train_val:<15.4f} {val_val:<15.4f} {test_val:<15.4f}")
    
    print("="*70)
    
    # Save detailed classification report
    print("\n\nDetailed Classification Report (Test Set):")
    print("="*70)
    y_true_test = all_results['Test']['y_true']
    y_pred_test = all_results['Test']['y_pred']
    print(classification_report(y_true_test, y_pred_test, target_names=class_names, digits=4))
    
    print("\n" + "="*70)
    print("Evaluation Complete!".center(70))
    print("="*70)
    print("\nAll results and plots have been saved to the 'evaluation_metrics/' directory.")
