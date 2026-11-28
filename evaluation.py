"""Evaluation and target object decoding utilities for the BCIAUT-P300 pipeline."""

from classification import train_lda, predict_lda, evaluate, P300Net, train_pytorch_model
import torch
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import N_STIMULUS_CLASSES, XDAWN_N_COMPONENTS, RANDOM_SEED
from feature_extraction import build_feature_matrix
from preprocessing import preprocess_subject

def single_trial_accuracy(y_true, y_pred) -> float:
    """Fraction of correctly classified epochs."""
    return float(accuracy_score(y_true, y_pred))


def decode_target_object(y_proba, events, n_blocks=None, runs_per_block=None, n_stimuli=N_STIMULUS_CLASSES) -> np.ndarray:
    """Decode the intended target object (1..n_stimuli) per block from per-flash probabilities."""
    if n_blocks is None and runs_per_block is not None:
        n_blocks = len(y_proba) // (runs_per_block * n_stimuli)
    else n_blocks is not None:
        flashes_per_block = len(y_proba) // n_blocks
 

    pred = []
    for b in range(n_blocks):
        sl = slice(b * flashes_per_block, (b + 1) * flashes_per_block)
        pred.append(int(np.argmax([y_proba[sl][events[sl] == s].sum() for s in range(1, n_stimuli + 1)]) + 1))
    return np.array(pred, dtype=int)


def object_selection_accuracy(true_labels, predicted_labels) -> float:
    """Fraction of correctly identified target objects."""
    return float(np.mean(np.asarray(true_labels) == np.asarray(predicted_labels)))


def _build_benchmark_row(name, family, desc, y_true, y_pred, y_proba, test_events, test_labels):
    metrics = evaluate(y_true, y_pred, y_proba)
    obj_acc = None
    if test_events is not None and test_labels is not None:
        pred_objs = decode_target_object(y_proba, test_events, n_blocks=len(test_labels))
        obj_acc = object_selection_accuracy(test_labels, pred_objs)
    return {
        "Model": name,
        "Family": family,
        "Description": desc,
        "Accuracy": metrics["accuracy"],
        "Balanced_Accuracy": metrics["balanced_accuracy"],
        "AUC": metrics["auc"],
        "Object_Accuracy": obj_acc,
    }


def benchmark_classifiers(epochs_train, epochs_test, test_events=None, test_labels=None,
                          include_cnn=True, cnn_epochs=15, n_components=XDAWN_N_COMPONENTS) -> pd.DataFrame:
    """Benchmark xDAWN + LSQR Shrinkage LDA against PyTorch P300Net CNN."""
    if test_events is None and getattr(epochs_test, "metadata", None) is not None:
        if "stimulus_id" in epochs_test.metadata.columns:
            test_events = epochs_test.metadata["stimulus_id"].values

    X_train, y_train, xdawn = build_feature_matrix(epochs_train, n_components=n_components)
    X_test, y_test, _ = build_feature_matrix(epochs_test, xdawn=xdawn)

    lda = train_lda(X_train, y_train, solver="lsqr", shrinkage="auto")
    y_pred, y_proba = predict_lda(lda, X_test)
    results = [_build_benchmark_row(
        "xDAWN + LSQR_Shrinkage_LDA", "Classical BCI",
        "xDAWN Spatial Filter + Least Squares LDA with Ledoit-Wolf Shrinkage",
        y_test, y_pred, y_proba, test_events, test_labels,
    )]

    if include_cnn:
        X_tr = torch.tensor(epochs_train.get_data(), dtype=torch.float32)
        y_tr = torch.tensor(epochs_train.events[:, -1], dtype=torch.long)
        X_te = torch.tensor(epochs_test.get_data(), dtype=torch.float32)
        y_te = torch.tensor(epochs_test.events[:, -1], dtype=torch.long)

        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
        te_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=128, shuffle=False)

        cnn = P300Net(n_channels=X_tr.shape[1], n_samples=X_tr.shape[2])
        cnn, _ = train_pytorch_model(cnn, tr_loader, val_loader=te_loader, n_epochs=cnn_epochs)
        cnn.eval()
        with torch.no_grad():
            logits = cnn(X_te)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()

        results.append(_build_benchmark_row(
            "P300Net_CNN", "Deep Learning",
            "Temporal-Spatial 1D/2D Convolutional Neural Network (End-to-End)",
            y_te.cpu().numpy(), preds, probs, test_events, test_labels,
        ))

    return pd.DataFrame(results)


def cross_validate_subject(subject: str, n_folds: int = 5, solver: str = "lsqr",
                           shrinkage="auto", n_components: int = XDAWN_N_COMPONENTS) -> dict:
    """Perform cross-validation on training data."""

    epochs = preprocess_subject(subject, split="Train")
    y = epochs.events[:, -1]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    fold_accs, fold_aucs = [], []
    for train_idx, test_idx in skf.split(np.zeros(len(epochs)), y):
        X_tr, y_tr, xdawn = build_feature_matrix(epochs[train_idx], n_components=n_components)
        X_te, y_te, _ = build_feature_matrix(epochs[test_idx], xdawn=xdawn)

        lda = train_lda(X_tr, y_tr, solver=solver, shrinkage=shrinkage)
        y_pred, y_proba = predict_lda(lda, X_te)
        fold_accs.append(accuracy_score(y_te, y_pred))
        fold_aucs.append(roc_auc_score(y_te, y_proba))

    return {
        "subject": subject, "solver": solver, "shrinkage": shrinkage, "n_folds": n_folds,
        "fold_accuracies": fold_accs, "mean_accuracy": float(np.mean(fold_accs)),
        "fold_aucs": fold_aucs, "mean_auc": float(np.mean(fold_aucs)),
    }


def aggregate_results(results_list) -> pd.DataFrame:
    """Collect results into a summary DataFrame."""
    return pd.DataFrame(results_list)
