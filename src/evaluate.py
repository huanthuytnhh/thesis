"""
evaluate.py
-----------
Evaluation metrics, confusion matrix, ROC curve.

Tác giả: Nguyễn Ngọc Thanh
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve
)
from typing import Dict


def evaluate_model(model: nn.Module,
                   loader: DataLoader,
                   device: torch.device) -> Dict:
    """
    Đánh giá model trên một DataLoader.

    Returns:
        dict chứa accuracy, precision, recall, f1, auc
    """
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs    = imgs.to(device)
            outputs = model(imgs)
            probs   = torch.softmax(outputs, dim=1)[:, 1]
            preds   = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    results = {
        'accuracy':  accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds,
                                     zero_division=0),
        'recall':    recall_score(all_labels, all_preds,
                                  zero_division=0),
        'f1':        f1_score(all_labels, all_preds,
                              zero_division=0),
        'auc':       roc_auc_score(all_labels, all_probs),
        'preds':     np.array(all_preds),
        'labels':    np.array(all_labels),
        'probs':     np.array(all_probs),
    }
    return results


def plot_confusion_matrix(results: Dict,
                          config: str,
                          save_dir: str = '../results') -> None:
    os.makedirs(save_dir, exist_ok=True)

    cm     = confusion_matrix(results['labels'], results['preds'])
    labels = ['Real', 'Fake']

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im)

    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=labels, yticklabels=labels,
           xlabel='Predicted', ylabel='True',
           title=f'Confusion Matrix — Config {config}')

    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]}',
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black',
                    fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(save_dir, f'confusion_matrix_{config}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {path}")


def plot_roc_curve(results: Dict,
                   config: str,
                   save_dir: str = '../results') -> None:
    os.makedirs(save_dir, exist_ok=True)

    fpr, tpr, _ = roc_curve(results['labels'], results['probs'])
    auc         = results['auc']

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2,
            label=f'Config {config} (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set(xlim=[0, 1], ylim=[0, 1.02],
           xlabel='False Positive Rate',
           ylabel='True Positive Rate',
           title=f'ROC Curve — Config {config}')
    ax.legend(loc='lower right')
    plt.tight_layout()

    path = os.path.join(save_dir, f'roc_curve_{config}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {path}")


def plot_training_curves(history: Dict,
                         config: str,
                         save_dir: str = '../results') -> None:
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Loss
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'],   label='Val')
    axes[0].set(title='Loss', xlabel='Epoch')
    axes[0].legend()

    # Accuracy
    axes[1].plot(history['val_acc'])
    axes[1].set(title='Val Accuracy', xlabel='Epoch')
    axes[1].set_ylim([0, 1])

    # F1
    axes[2].plot(history['val_f1'])
    axes[2].set(title='Val F1 Score', xlabel='Epoch')
    axes[2].set_ylim([0, 1])

    plt.suptitle(f'Training Curves — Config {config}', y=1.02)
    plt.tight_layout()

    path = os.path.join(save_dir, f'training_curves_{config}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {path}")