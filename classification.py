"""Classification module: xDAWN + LDA pipeline and PyTorch CNN baseline for P300 detection"""
import os
import sys
import logging
from typing import Dict, Any, Tuple, Optional

# Troubleshoot if necessary
if sys.platform == "win32":
    import site
    for sp in site.getsitepackages():
        t_lib = os.path.join(sp, "torch", "lib")
        if os.path.exists(t_lib):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(t_lib)
                except OSError:
                    pass
            os.environ["PATH"] = t_lib + os.pathsep + os.environ.get("PATH", "")
            break

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,
roc_auc_score,classification_report,confusion_matrix)

from config import XDAWN_N_COMPONENTS, RANDOM_SEED
from feature_extraction import fit_xdawn
from mne.preprocessing import Xdawn
#3d epoch arrays -> 2d feature matrices
class EpochFlattener(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        if hasattr(X, "get_data"):
            data = X.get_data()
        else:
            data = np.asarray(X)
        if data.ndim == 3:
            return data.reshape(data.shape[0], -1)
        return data


# scikit-learn LSQR Shrinkage LDA Classifier

def build_xdawn_lda_pipeline(n_components=XDAWN_N_COMPONENTS,solver="lsqr",shrinkage: Any = "auto")->Pipeline:
    """xDAWN -> EpochFlattener -> LSQR Shrinkage LDA."""
    xdawn = Xdawn(n_components=n_components, correct_overlap=False)
    flattener = EpochFlattener()
    lda = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)
    return Pipeline([("xdawn", xdawn),("flattener", flattener),("lda", lda)])


def train_lda(X_train,y_train,solver="lsqr",shrinkage:Any = "auto") -> LinearDiscriminantAnalysis:
    """Fit an LSQR LDA classifier with Ledoit-Wolf shrinkage on the feature matrix."""
    lda = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)
    lda.fit(X_train, y_train)
    return lda


def predict_lda(lda: LinearDiscriminantAnalysis,
                X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Predict class labels and target probabilities using the fitted LDA."""
    y_pred = lda.predict(X_test)
    #class probability distributions
    proba = lda.predict_proba(X_test)
    # Class 1 corresponds to target
    if 1 in lda.classes_ :
        target_idx = list(lda.classes_).index(1)
    else:
        target_idx = 1
    y_proba = proba[:, target_idx]
    return y_pred, y_proba


def evaluate(y_true,y_pred,y_proba=None)->Dict[str, Any]:
    """Compute classification metrics for epoch-level evaluation."""
    #ROC-AUC
    auc = None
    if y_proba is not None and len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_proba)
    return {
        "accuracy":accuracy_score(y_true, y_pred),
        "balanced_accuracy":balanced_accuracy_score(y_true, y_pred),
        "auc": auc,
        "confusion_matrix":confusion_matrix(y_true, y_pred),
        "report":classification_report(y_true, y_pred, target_names=["Non-Target", "Target"], zero_division=0)}



# PyTorch Neural-Network Baseline (P300Net)

class P300Net(nn.Module):
    """Convolutional neural network
    Temporal Conv,Spatial Conv,BatchNorm + Dropout,Dense classification head
    """

    def __init__(self, n_channels: int = 8, n_samples: int = 350, n_classes: int = 2):
        super().__init__()
        #Convolutions+ Normalizations
        self.conv_time = nn.Conv2d(1, 16, kernel_size=(1, 25), padding=(0, 12), bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv_space = nn.Conv2d(16, 32, kernel_size=(n_channels, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        #Exponential Linear Unit activation
        self.act = nn.ELU()
        #Downsample+Normalazation
        self.pool = nn.AvgPool2d(kernel_size=(1, 5), stride=(1, 5))
        self.dropout = nn.Dropout(0.5)

        conv_out_len = n_samples // 5
        self.fc = nn.Linear(32 * 1 * conv_out_len, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.bn1(self.conv_time(x))
        x = self.bn2(self.conv_space(x))
        x = self.act(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        out = self.fc(x)
        return out


def train_pytorch_model(model: nn.Module,train_loader: DataLoader,
    val_loader = None,n_epochs = 30,lr = 1e-3,device = "cpu"):
    """Train the PyTorch P300 model using CrossEntropyLoss and Adam optimizer."""
    device = torch.device(device)
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 7.0], device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        #forward pass,weighted loss,backpropagation
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_batch)
            _, preds = torch.max(outputs, 1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

        train_loss = running_loss / total
        train_acc = correct / total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        #evaluation mode
        if val_loader:
            model.eval()
            v_loss, v_corr, v_tot = 0.0, 0, 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)
                    v_loss += loss.item() * len(y_batch)
                    _, preds = torch.max(outputs, 1)
                    v_corr += (preds == y_batch).sum().item()
                    v_tot += len(y_batch)
            history["val_loss"].append(v_loss / v_tot)
            history["val_acc"].append(v_corr / v_tot)

    return model, history
