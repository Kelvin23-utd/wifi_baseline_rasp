"""
Classifier - PostureNet model for WiFi CSI activity recognition

This module implements the PostureNet neural network for classifying
human activities from WiFi CSI features. The model is a multi-layer
perceptron with batch normalization and dropout.

Architecture:
    Input (feature_dim) -> [Linear -> BatchNorm -> ReLU -> Dropout] x3 -> Output (n_classes)
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import logging
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    FEATURE_DIM,
    N_CLASSES,
    HIDDEN_DIMS,
    DROPOUT_RATE,
    USE_BATCH_NORM,
    LEARNING_RATE,
    WEIGHT_DECAY,
    BATCH_SIZE,
    N_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    TRAIN_RATIO,
    VAL_RATIO,
    MODEL_PATH,
    ACTIVITY_LABELS,
)

logger = logging.getLogger(__name__)


class PostureNet(nn.Module):
    """
    PostureNet: MLP for WiFi CSI activity recognition.

    Architecture:
        Linear(in, 512) -> BatchNorm -> ReLU -> Dropout
        Linear(512, 256) -> BatchNorm -> ReLU -> Dropout
        Linear(256, 128) -> BatchNorm -> ReLU -> Dropout
        Linear(128, n_classes) -> Softmax
    """

    def __init__(self,
                 input_dim: int = FEATURE_DIM,
                 hidden_dims: List[int] = HIDDEN_DIMS,
                 n_classes: int = N_CLASSES,
                 dropout: float = DROPOUT_RATE,
                 use_batch_norm: bool = USE_BATCH_NORM):
        """
        Initialize PostureNet.

        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            n_classes: Number of output classes
            dropout: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super(PostureNet, self).__init__()

        self.input_dim = input_dim
        self.n_classes = n_classes

        layers = []
        prev_dim = input_dim

        # Hidden layers
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))

            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, n_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Predict class labels."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Predict class probabilities."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=1)


class PostureNetTrainer:
    """
    Trainer for PostureNet model.

    Handles training loop, validation, early stopping, and model saving.
    """

    def __init__(self,
                 model: Optional[PostureNet] = None,
                 learning_rate: float = LEARNING_RATE,
                 weight_decay: float = WEIGHT_DECAY,
                 device: str = 'cpu'):
        """
        Initialize trainer.

        Args:
            model: PostureNet model (created if None)
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization weight
            device: Device to train on ('cpu' or 'cuda')
        """
        self.device = torch.device(device)
        self.model = model or PostureNet()
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def prepare_data(self,
                     X: np.ndarray,
                     y: np.ndarray,
                     batch_size: int = BATCH_SIZE) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Prepare data loaders for training.

        Args:
            X: Feature matrix of shape (n_samples, feature_dim)
            y: Label array of shape (n_samples,)
            batch_size: Batch size

        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(1 - TRAIN_RATIO), random_state=42, stratify=y
        )

        val_size = VAL_RATIO / (VAL_RATIO + (1 - TRAIN_RATIO - VAL_RATIO))
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_size), random_state=42, stratify=y_temp
        )

        logger.info(f"Data split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

        # Convert to tensors
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.LongTensor(y_val)
        )
        test_dataset = TensorDataset(
            torch.FloatTensor(X_test),
            torch.LongTensor(y_test)
        )

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = self.criterion(outputs, y_batch)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * X_batch.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate the model.

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)

                total_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()

        avg_loss = total_loss / total
        accuracy = correct / total

        return avg_loss, accuracy

    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader,
              n_epochs: int = N_EPOCHS,
              early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
              save_best: bool = True) -> Dict:
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            n_epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            save_best: Whether to save the best model

        Returns:
            Training history dictionary
        """
        best_val_loss = float('inf')
        patience_counter = 0

        logger.info(f"Starting training for {n_epochs} epochs")

        for epoch in range(n_epochs):
            start_time = time.time()

            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)

            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            epoch_time = time.time() - start_time

            logger.info(
                f"Epoch {epoch+1}/{n_epochs} ({epoch_time:.1f}s) - "
                f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
                f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
            )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0

                if save_best:
                    self.save_model()
                    logger.info(f"  Saved best model (val_loss: {val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'best_val_loss': best_val_loss,
        }

    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        Evaluate the model on test data.

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(self.device)
                outputs = self.model(X_batch)
                _, predicted = torch.max(outputs.data, 1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y_batch.numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        accuracy = accuracy_score(all_labels, all_preds)
        conf_matrix = confusion_matrix(all_labels, all_preds)

        class_names = [ACTIVITY_LABELS[i] for i in range(N_CLASSES)]
        report = classification_report(all_labels, all_preds, target_names=class_names)

        logger.info(f"\nTest Accuracy: {accuracy:.4f}")
        logger.info(f"\nClassification Report:\n{report}")
        logger.info(f"\nConfusion Matrix:\n{conf_matrix}")

        return {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'classification_report': report,
            'predictions': all_preds,
            'labels': all_labels,
        }

    def save_model(self, path: str = str(MODEL_PATH)):
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'input_dim': self.model.input_dim,
            'n_classes': self.model.n_classes,
        }, path)

        logger.info(f"Model saved to {path}")

    def load_model(self, path: str = str(MODEL_PATH)):
        """Load model from disk."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        checkpoint = torch.load(path, map_location=self.device)

        # Recreate model if dimensions differ
        if (checkpoint.get('input_dim') != self.model.input_dim or
            checkpoint.get('n_classes') != self.model.n_classes):
            self.model = PostureNet(
                input_dim=checkpoint['input_dim'],
                n_classes=checkpoint['n_classes']
            )
            self.model.to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        logger.info(f"Model loaded from {path}")


def train_model(X: np.ndarray,
                y: np.ndarray,
                n_epochs: int = N_EPOCHS,
                device: str = 'cpu') -> Tuple[PostureNet, Dict]:
    """
    Train a PostureNet model.

    Args:
        X: Feature matrix
        y: Labels
        n_epochs: Number of training epochs
        device: Device to train on

    Returns:
        Tuple of (trained_model, training_history)
    """
    # Update FEATURE_DIM based on actual data
    input_dim = X.shape[1]

    model = PostureNet(input_dim=input_dim)
    trainer = PostureNetTrainer(model=model, device=device)

    train_loader, val_loader, test_loader = trainer.prepare_data(X, y)

    history = trainer.train(train_loader, val_loader, n_epochs=n_epochs)
    eval_results = trainer.evaluate(test_loader)

    history.update(eval_results)

    return trainer.model, history


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="PostureNet Trainer")
    parser.add_argument('--data', '-d', required=True,
                       help='Path to .npz file with features and labels')
    parser.add_argument('--epochs', '-e', type=int, default=N_EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--device', default='cpu',
                       help='Device (cpu or cuda)')

    args = parser.parse_args()

    # Load data
    data = np.load(args.data)
    X = data['features']
    y = data['labels']

    print(f"Loaded data: X={X.shape}, y={y.shape}")
    print(f"Class distribution: {np.bincount(y)}")

    # Train model
    model, history = train_model(X, y, n_epochs=args.epochs, device=args.device)

    print(f"\nFinal Results:")
    print(f"  Test Accuracy: {history['accuracy']:.4f}")
    print(f"  Best Val Loss: {history['best_val_loss']:.4f}")
