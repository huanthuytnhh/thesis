"""
train.py
--------
Training loop với early stopping và checkpoint.

Tác giả: Nguyễn Ngọc Thanh
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from typing import Dict, List


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    criterion: nn.Module,
                    device: torch.device) -> float:
    model.train()
    total_loss = 0.0

    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_epoch(model: nn.Module,
                   loader: DataLoader,
                   criterion: nn.Module,
                   device: torch.device) -> Dict:
    model.eval()
    total_loss  = 0.0
    all_preds   = []
    all_labels  = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            preds   = outputs.argmax(dim=1)

            total_loss += loss.item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    import numpy as np
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
    f1  = f1_score(all_labels, all_preds, zero_division=0)

    return {
        'loss': total_loss / len(loader),
        'acc':  acc,
        'f1':   f1,
    }


def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                device: torch.device,
                epochs: int = 20,
                lr: float = 1e-4,
                patience: int = 5,
                save_dir: str = '../checkpoints') -> Dict[str, List]:
    """
    Train model với early stopping.

    Args:
        model: DeepfakeDetector instance
        patience: số epoch không cải thiện trước khi dừng

    Returns:
        history dict chứa các metrics theo epoch
    """
    os.makedirs(save_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )

    history = {
        'train_loss': [], 'val_loss': [],
        'val_acc': [],    'val_f1': [],
    }

    best_f1       = 0.0
    epochs_no_imp = 0
    best_path     = os.path.join(save_dir,
                                 f'best_model_{model.config}.pth')

    print(f"\n{'='*60}")
    print(f"Training Config {model.config} | {epochs} epochs | lr={lr}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_metrics = evaluate_epoch(
            model, val_loader, criterion, device
        )

        # Lưu history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['acc'])
        history['val_f1'].append(val_metrics['f1'])

        scheduler.step(val_metrics['f1'])

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"TrainLoss: {train_loss:.4f} | "
            f"ValLoss: {val_metrics['loss']:.4f} | "
            f"ValAcc: {val_metrics['acc']:.4f} | "
            f"ValF1: {val_metrics['f1']:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Checkpoint nếu tốt hơn
        if val_metrics['f1'] > best_f1:
            best_f1       = val_metrics['f1']
            epochs_no_imp = 0
            torch.save({
                'epoch':      epoch,
                'config':     model.config,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1':     best_f1,
                'val_acc':    val_metrics['acc'],
            }, best_path)
            print(f"  ✓ Saved checkpoint (F1={best_f1:.4f})")
        else:
            epochs_no_imp += 1

        # Early stopping
        if epochs_no_imp >= patience:
            print(f"\nEarly stopping tại epoch {epoch} "
                  f"(không cải thiện {patience} epoch).")
            break

    print(f"\nBest Val F1: {best_f1:.4f}")
    print(f"Checkpoint: {best_path}")
    return history