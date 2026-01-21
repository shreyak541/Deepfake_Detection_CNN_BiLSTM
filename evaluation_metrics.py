"""
Generate Additional Metrics Visualizations for Research Paper
This script loads your ALREADY TRAINED model and generates predictions (NO RETRAINING).
Just run: python generate_additional_metrics.py
"""

import os
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, roc_auc_score, 
    precision_recall_curve, classification_report
)

# Import your existing modules
from deepfake_dataset import DeepfakeDataset
from deepfake_model import DeepfakeDetector

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Set random seed
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def generate_all_metrics(val_preds, val_labels_all, val_types_all, output_dir='metrics_output'):
    """
    Generate all metric visualizations from validation predictions
    
    Parameters:
    - val_preds: List/array of predicted probabilities
    - val_labels_all: List/array of true labels
    - val_types_all: List of types ('image' or 'video')
    - output_dir: Directory to save plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to numpy arrays
    val_probs = np.array(val_preds)
    val_labels = np.array(val_labels_all)
    val_preds_binary = (val_probs > 0.5).astype(int)
    
    # Separate by type
    img_indices = [i for i, t in enumerate(val_types_all) if t == 'image']
    vid_indices = [i for i, t in enumerate(val_types_all) if t == 'video']
    
    print(f"Total samples: {len(val_labels)}")
    print(f"Image samples: {len(img_indices)}")
    print(f"Video samples: {len(vid_indices)}")
    print(f"\nGenerating visualizations in '{output_dir}/' directory...\n")
    
    # ==================== 1. CONFUSION MATRICES ====================
    print("📊 Generating confusion matrices...")
    
    # Combined confusion matrix
    cm = confusion_matrix(val_labels, val_preds_binary)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Overall Performance', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix_overall.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: confusion_matrix_overall.png")
    
    # Normalized confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Proportion'})
    plt.title('Confusion Matrix - Normalized (%)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: confusion_matrix_normalized.png")
    
    # Image-only confusion matrix
    if len(img_indices) > 0:
        cm_img = confusion_matrix(val_labels[img_indices], val_preds_binary[img_indices])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_img, annot=True, fmt='d', cmap='Greens', 
                    xticklabels=['Real', 'Fake'], 
                    yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix - Images Only', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrix_images.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved: confusion_matrix_images.png")
    
    # Video-only confusion matrix
    if len(vid_indices) > 0:
        cm_vid = confusion_matrix(val_labels[vid_indices], val_preds_binary[vid_indices])
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_vid, annot=True, fmt='d', cmap='Purples', 
                    xticklabels=['Real', 'Fake'], 
                    yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix - Videos Only', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrix_videos.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved: confusion_matrix_videos.png")
    
    # ==================== 2. ROC CURVES ====================
    print("\n📈 Generating ROC curves...")
    
    # Overall ROC curve
    fpr, tpr, _ = roc_curve(val_labels, val_probs)
    auc = roc_auc_score(val_labels, val_probs)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.4f})', color='#2E86AB')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Overall Performance', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/roc_curve_overall.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: roc_curve_overall.png (AUC = {auc:.4f})")
    
    # ROC curves for images and videos
    if len(img_indices) > 0 and len(vid_indices) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Images
        fpr_img, tpr_img, _ = roc_curve(val_labels[img_indices], val_probs[img_indices])
        auc_img = roc_auc_score(val_labels[img_indices], val_probs[img_indices])
        ax1.plot(fpr_img, tpr_img, linewidth=2, label=f'ROC Curve (AUC = {auc_img:.4f})', color='#06A77D')
        ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate', fontsize=12)
        ax1.set_ylabel('True Positive Rate', fontsize=12)
        ax1.set_title('ROC Curve - Images', fontsize=14, fontweight='bold')
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.3)
        
        # Videos
        fpr_vid, tpr_vid, _ = roc_curve(val_labels[vid_indices], val_probs[vid_indices])
        auc_vid = roc_auc_score(val_labels[vid_indices], val_probs[vid_indices])
        ax2.plot(fpr_vid, tpr_vid, linewidth=2, label=f'ROC Curve (AUC = {auc_vid:.4f})', color='#A23B72')
        ax2.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('False Positive Rate', fontsize=12)
        ax2.set_ylabel('True Positive Rate', fontsize=12)
        ax2.set_title('ROC Curve - Videos', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/roc_curve_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✓ Saved: roc_curve_comparison.png")
    
    # ==================== 3. PRECISION-RECALL CURVES ====================
    print("\n📉 Generating Precision-Recall curves...")
    
    precision, recall, _ = precision_recall_curve(val_labels, val_probs)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, color='#F18F01', label='PR Curve')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: precision_recall_curve.png")
    
    # ==================== 4. PREDICTION DISTRIBUTION ====================
    print("\n📊 Generating prediction distribution...")
    
    real_probs = val_probs[val_labels == 0]
    fake_probs = val_probs[val_labels == 1]
    
    plt.figure(figsize=(10, 6))
    plt.hist(real_probs, bins=50, alpha=0.6, label='Real (Class 0)', color='green', edgecolor='black')
    plt.hist(fake_probs, bins=50, alpha=0.6, label='Fake (Class 1)', color='red', edgecolor='black')
    plt.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    plt.xlabel('Predicted Probability', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Predicted Probabilities', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/prediction_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: prediction_distribution.png")
    
    # ==================== 5. PER-CLASS METRICS ====================
    print("\n📊 Generating per-class metrics...")
    
    tn, fp, fn, tp = confusion_matrix(val_labels, val_preds_binary).ravel()
    
    # Calculate per-class metrics
    real_precision = tn / (tn + fn) if (tn + fn) > 0 else 0
    real_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
    real_f1 = 2 * (real_precision * real_recall) / (real_precision + real_recall) if (real_precision + real_recall) > 0 else 0
    
    fake_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    fake_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    fake_f1 = 2 * (fake_precision * fake_recall) / (fake_precision + fake_recall) if (fake_precision + fake_recall) > 0 else 0
    
    metrics = ['Precision', 'Recall', 'F1-Score']
    real_values = [real_precision, real_recall, real_f1]
    fake_values = [fake_precision, fake_recall, fake_f1]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    plt.bar(x - width/2, real_values, width, label='Real Class', alpha=0.8, color='#06A77D')
    plt.bar(x + width/2, fake_values, width, label='Fake Class', alpha=0.8, color='#D62828')
    
    plt.xlabel('Metrics', fontsize=12, fontweight='bold')
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    plt.xticks(x, metrics)
    plt.ylim([0, 1.1])
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, (real, fake) in enumerate(zip(real_values, fake_values)):
        plt.text(i - width/2, real + 0.02, f'{real:.3f}', ha='center', va='bottom', fontsize=9)
        plt.text(i + width/2, fake + 0.02, f'{fake:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/per_class_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: per_class_metrics.png")
    
    # ==================== 6. METRICS COMPARISON BAR CHART ====================
    print("\n📊 Generating metrics comparison chart...")
    
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Calculate metrics
    overall_acc = accuracy_score(val_labels, val_preds_binary)
    overall_prec = precision_score(val_labels, val_preds_binary)
    overall_rec = recall_score(val_labels, val_preds_binary)
    overall_f1 = f1_score(val_labels, val_preds_binary)
    overall_auc = roc_auc_score(val_labels, val_probs)
    
    if len(img_indices) > 0:
        img_acc = accuracy_score(val_labels[img_indices], val_preds_binary[img_indices])
        img_prec = precision_score(val_labels[img_indices], val_preds_binary[img_indices])
        img_rec = recall_score(val_labels[img_indices], val_preds_binary[img_indices])
        img_f1 = f1_score(val_labels[img_indices], val_preds_binary[img_indices])
        img_auc = roc_auc_score(val_labels[img_indices], val_probs[img_indices])
    else:
        img_acc = img_prec = img_rec = img_f1 = img_auc = 0
    
    if len(vid_indices) > 0:
        vid_acc = accuracy_score(val_labels[vid_indices], val_preds_binary[vid_indices])
        vid_prec = precision_score(val_labels[vid_indices], val_preds_binary[vid_indices])
        vid_rec = recall_score(val_labels[vid_indices], val_preds_binary[vid_indices])
        vid_f1 = f1_score(val_labels[vid_indices], val_preds_binary[vid_indices])
        vid_auc = roc_auc_score(val_labels[vid_indices], val_probs[vid_indices])
    else:
        vid_acc = vid_prec = vid_rec = vid_f1 = vid_auc = 0
    
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    overall_values = [overall_acc, overall_prec, overall_rec, overall_f1, overall_auc]
    img_values = [img_acc, img_prec, img_rec, img_f1, img_auc]
    vid_values = [vid_acc, vid_prec, vid_rec, vid_f1, vid_auc]
    
    x = np.arange(len(metrics_names))
    width = 0.25
    
    plt.figure(figsize=(14, 7))
    plt.bar(x - width, img_values, width, label='Images', alpha=0.8, color='#06A77D')
    plt.bar(x, vid_values, width, label='Videos', alpha=0.8, color='#A23B72')
    plt.bar(x + width, overall_values, width, label='Overall', alpha=0.8, color='#2E86AB')
    
    plt.xlabel('Metrics', fontsize=12, fontweight='bold')
    plt.ylabel('Score', fontsize=12, fontweight='bold')
    plt.title('Performance Comparison: Images vs Videos vs Overall', fontsize=14, fontweight='bold')
    plt.xticks(x, metrics_names, fontsize=11)
    plt.ylim([0, 1.1])
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i in range(len(metrics_names)):
        if img_values[i] > 0:
            plt.text(i - width, img_values[i] + 0.02, f'{img_values[i]:.3f}', 
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        if vid_values[i] > 0:
            plt.text(i, vid_values[i] + 0.02, f'{vid_values[i]:.3f}', 
                    ha='center', va='bottom', fontsize=8, fontweight='bold')
        plt.text(i + width, overall_values[i] + 0.02, f'{overall_values[i]:.3f}', 
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/metrics_comparison_bar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: metrics_comparison_bar_chart.png")
    
    # ==================== 7. RESULTS TABLE ====================
    print("\n📋 Generating results summary table...")
    
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')
    
    table_data = [
        ['Accuracy', f'{img_acc:.4f}', f'{vid_acc:.4f}', f'{overall_acc:.4f}'],
        ['Precision', f'{img_prec:.4f}', f'{vid_prec:.4f}', f'{overall_prec:.4f}'],
        ['Recall', f'{img_rec:.4f}', f'{vid_rec:.4f}', f'{overall_rec:.4f}'],
        ['F1-Score', f'{img_f1:.4f}', f'{vid_f1:.4f}', f'{overall_f1:.4f}'],
        ['ROC-AUC', f'{img_auc:.4f}', f'{vid_auc:.4f}', f'{overall_auc:.4f}']
    ]
    
    table = ax.table(cellText=table_data,
                    colLabels=['Metric', 'Images', 'Videos', 'Overall'],
                    cellLoc='center',
                    loc='center',
                    colColours=['#4CAF50']*4)
    
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#2E7D32')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E8F5E9')
            else:
                table[(i, j)].set_facecolor('#FFFFFF')
    
    plt.title('Performance Metrics Summary Table', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(f'{output_dir}/results_summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: results_summary_table.png")
    
    # ==================== PRINT SUMMARY ====================
    print("\n" + "="*70)
    print("METRICS GENERATION COMPLETE!")
    print("="*70)
    print(f"\n📁 All visualizations saved in '{output_dir}/' directory\n")
    print("Generated files:")
    files = [
        'confusion_matrix_overall.png',
        'confusion_matrix_normalized.png',
        'confusion_matrix_images.png',
        'confusion_matrix_videos.png',
        'roc_curve_overall.png',
        'roc_curve_comparison.png',
        'precision_recall_curve.png',
        'prediction_distribution.png',
        'per_class_metrics.png',
        'metrics_comparison_bar_chart.png',
        'results_summary_table.png'
    ]
    for f in files:
        print(f"   ✓ {f}")
    
    print("\n" + "="*70)
    print("📊 SUMMARY STATISTICS")
    print("="*70)
    print(f"Overall Accuracy:  {overall_acc:.4f}")
    print(f"Overall Precision: {overall_prec:.4f}")
    print(f"Overall Recall:    {overall_rec:.4f}")
    print(f"Overall F1-Score:  {overall_f1:.4f}")
    print(f"Overall ROC-AUC:   {overall_auc:.4f}")
    print("="*70)

def load_model_and_get_predictions(train_images_count=36001):
    """
    Load trained model and generate predictions WITHOUT retraining
    
    Args:
        train_images_count: Number of images used for training (default 36001)
                           The script will use remaining images for validation
    """
    print("\n" + "="*70)
    print("LOADING TRAINED MODEL (NO RETRAINING)")
    print("="*70 + "\n")
    
    # Configuration
    config = {
        'data_dir': 'dataset',
        'mode': 'both',
        'T': 16,
        'batch_size': 8,  # Smaller batch for inference
        'model_path': 'deepfake_detector.pth'
    }
    
    # Check device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load trained model
    print("Loading trained model from 'deepfake_detector.pth'...")
    model = DeepfakeDetector(use_lstm=(config['mode']!='image'), T=config['T']).to(device)
    model.load_state_dict(torch.load(config['model_path'], map_location=device))
    model.eval()
    print("✓ Model loaded successfully!\n")
    
    # Load full dataset
    print("Loading dataset...")
    dataset = DeepfakeDataset(config['data_dir'], mode=config['mode'], T=config['T'], seed=SEED)
    print(f"Total dataset size: {len(dataset)}")
    
    # Use same 80/20 split as training (reproducible with same seed)
    val_split = int(0.2 * len(dataset))
    train_split = len(dataset) - val_split
    train_set, val_set = random_split(dataset, [train_split, val_split], 
                                     generator=torch.Generator().manual_seed(SEED))
    
    print(f"Validation samples: {len(val_set)}")
    print(f"(Using 20% split that matches your training setup)\n")
    
    # Generate predictions (FAST - no training)
    print("Generating predictions on validation set...")
    print("(This only runs inference, NOT training - should be fast)\n")
    
    val_preds = []
    val_labels_all = []
    val_types_all = []
    
    with torch.no_grad():
        for idx in range(len(val_set)):
            x, y, t = val_set[idx]
            x = x.to(device)
            pred = model(x, t).item()
            
            val_preds.append(pred)
            val_labels_all.append(y)
            val_types_all.append(t)
            
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(val_set)} samples")
    
    print(f"\n✓ Generated predictions for {len(val_preds)} samples")
    
    # Count image vs video samples
    img_count = sum(1 for t in val_types_all if t == 'image')
    vid_count = sum(1 for t in val_types_all if t == 'video')
    print(f"  - Images: {img_count}")
    print(f"  - Videos: {vid_count}\n")
    
    return val_preds, val_labels_all, val_types_all

# Run as standalone script
if __name__ == "__main__":
    print("\n" + "="*70)
    print("DEEPFAKE DETECTION - METRICS GENERATION")
    print("="*70)
    
    # Load model and get predictions (NO RETRAINING)
    val_preds, val_labels_all, val_types_all = load_model_and_get_predictions()
    
    # Generate all metrics
    generate_all_metrics(val_preds, val_labels_all, val_types_all)
    
    print("\n" + "="*70)
    print("ALL DONE! Check the 'metrics_output' folder for your images.")
    print("="*70 + "\n")
