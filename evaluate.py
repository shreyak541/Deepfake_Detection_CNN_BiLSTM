"""  # Module docstring: describes the purpose of this file
Evaluation functions for Deepfake Detector
- Computes metrics for images/videos separately and combined
"""
import numpy as np  # For numerical operations and arrays
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score  # Import evaluation metrics

def compute_metrics(preds, labels):  # Computes evaluation metrics for predictions
    preds_bin = (np.array(preds) > 0.5).astype(int)  # Convert probabilities to binary predictions
    labels = np.array(labels)  # Convert labels to numpy array
    acc = accuracy_score(labels, preds_bin)  # Compute accuracy
    prec = precision_score(labels, preds_bin)  # Compute precision
    rec = recall_score(labels, preds_bin)  # Compute recall
    f1 = f1_score(labels, preds_bin)  # Compute F1 score
    try:
        auc = roc_auc_score(labels, preds)  # Compute ROC AUC (may fail if only one class)
    except:
        auc = None  # Set to None if computation fails
    return {
        'accuracy': acc,  # Accuracy value
        'precision': prec,  # Precision value
        'recall': rec,  # Recall value
        'f1': f1,  # F1 score value
        'roc_auc': auc  # ROC AUC value
    }

def evaluate(val_preds, val_labels, val_types):  # Evaluates predictions for images and videos
    image_preds, image_labels = [], []  # Lists for image predictions and labels
    video_preds, video_labels = [], []  # Lists for video predictions and labels
    for p, l, t in zip(val_preds, val_labels, val_types):  # Iterate over predictions, labels, and types
        if t == 'image':  # If sample is image
            image_preds.append(p)  # Add to image predictions
            image_labels.append(l)  # Add to image labels
        elif t == 'video':  # If sample is video
            video_preds.append(p)  # Add to video predictions
            video_labels.append(l)  # Add to video labels
    print("Image-level metrics:")  # Print header
    img_metrics = compute_metrics(image_preds, image_labels)  # Compute metrics for images
    for k, v in img_metrics.items():  # Print each metric
        print(f"  {k}: {v}")
    print("Video-level metrics:")  # Print header
    vid_metrics = compute_metrics(video_preds, video_labels)  # Compute metrics for videos
    for k, v in vid_metrics.items():  # Print each metric
        print(f"  {k}: {v}")
    print("Combined metrics:")  # Print header
    all_metrics = compute_metrics(val_preds, val_labels)  # Compute metrics for all samples
    for k, v in all_metrics.items():  # Print each metric
        print(f"  {k}: {v}")
    return img_metrics, vid_metrics, all_metrics  # Return all metrics
