"""
neural_network.py — PyTorch feedforward neural network for binary classification.

Architecture:
    Input(13) -> Dense(64, ReLU) -> Dropout(0.3)
              -> Dense(32, ReLU) -> Dropout(0.3)
              -> Dense(16, ReLU)
              -> Output(1, Sigmoid)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)


# ── Network architecture ──────────────────────────────────────────────────────

class HeartDiseaseNet(nn.Module):
    def __init__(self, input_dim=13, dropout=0.3):
        super(HeartDiseaseNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


# ── Model wrapper ─────────────────────────────────────────────────────────────

class NeuralNetworkModel:
    """
    PyTorch neural network wrapper with training loop, early stopping,
    and scikit-learn-compatible evaluate() interface.
    """

    def __init__(
        self,
        input_dim=13,
        lr=0.001,
        epochs=100,
        batch_size=32,
        patience=15,
        random_state=42
    ):
        torch.manual_seed(random_state)
        np.random.seed(random_state)

        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs     = epochs
        self.batch_size = batch_size
        self.patience   = patience
        self.name       = "Neural Network (PyTorch)"

        self.net = HeartDiseaseNet(input_dim=input_dim).to(self.device)
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

        self.train_losses = []
        self.val_losses   = []

        print(f"[NN] Device: {self.device}")
        print(f"[NN] Parameters: {sum(p.numel() for p in self.net.parameters()):,}")

    def _to_tensor(self, X, y=None):
        X_t = torch.FloatTensor(X).to(self.device)
        if y is not None:
            y_t = torch.FloatTensor(y).unsqueeze(1).to(self.device)
            return X_t, y_t
        return X_t

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the network with optional early stopping.
        If X_val/y_val are None, uses 10% of training data for validation.
        """
        # Auto-create validation split if not provided
        if X_val is None:
            split = int(len(X_train) * 0.9)
            X_val, y_val     = X_train[split:], y_train[split:]
            X_train, y_train = X_train[:split], y_train[:split]

        X_t, y_t = self._to_tensor(X_train, y_train)
        dataset  = TensorDataset(X_t, y_t)
        loader   = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        best_val_loss  = float("inf")
        patience_count = 0
        best_weights   = None

        print(f"[NN] Training for up to {self.epochs} epochs "
              f"(early stopping patience={self.patience})...")

        for epoch in range(1, self.epochs + 1):
            # Training pass
            self.net.train()
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                self.optimizer.zero_grad()
                output = self.net(X_batch)
                loss   = self.criterion(output, y_batch)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            train_loss = epoch_loss / len(loader)
            self.train_losses.append(train_loss)

            # Validation pass
            val_loss = self._compute_loss(X_val, y_val)
            self.val_losses.append(val_loss)

            if epoch % 10 == 0:
                print(f"  Epoch {epoch:3d}/{self.epochs} | "
                      f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights  = {k: v.clone() for k, v in self.net.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= self.patience:
                    print(f"[NN] Early stopping at epoch {epoch}.")
                    break

        # Restore best weights
        if best_weights:
            self.net.load_state_dict(best_weights)
        print(f"[NN] Training complete. Best val loss: {best_val_loss:.4f}")
        return self

    def _compute_loss(self, X, y):
        """Compute BCE loss without gradient tracking."""
        self.net.eval()
        with torch.no_grad():
            X_t, y_t = self._to_tensor(X, y)
            out  = self.net(X_t)
            loss = self.criterion(out, y_t)
        return loss.item()

    def predict(self, X, threshold=0.5):
        """Predict binary labels."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def predict_proba(self, X):
        """Return sigmoid probabilities."""
        self.net.eval()
        with torch.no_grad():
            X_t = self._to_tensor(X)
            out = self.net(X_t).cpu().numpy().squeeze()
        return out

    def evaluate(self, X_test, y_test):
        """Compute all evaluation metrics."""
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        metrics = {
            "accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall":    round(recall_score(y_test, y_pred), 4),
            "f1_score":  round(f1_score(y_test, y_pred), 4),
            "auc_roc":   round(roc_auc_score(y_test, y_proba), 4),
        }
        return metrics

    def save(self, path="results/neural_network.pt"):
        """Save model weights."""
        torch.save(self.net.state_dict(), path)
        print(f"[NN] Model saved to {path}")

    def load(self, path="results/neural_network.pt"):
        """Load model weights."""
        self.net.load_state_dict(torch.load(path, map_location=self.device))
        self.net.eval()
        print(f"[NN] Model loaded from {path}")
