"""
Visualization utilities for the BCIAUT-P300 pipeline.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

import config
from sklearn.metrics import roc_curve, auc
AXIS = np.linspace(config.TMIN, config.TMAX, config.N_SAMPLES) * 1000  # ms


def save_or_show(fig, save_path):
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()



# 1. Performance summary


def plot_performance_summary(results_df, save_path=None):
    """Bar chart of Accuracy, AUC, and Object_Accuracy grouped by Model."""
    metrics = [c for c in ("Accuracy", "AUC", "Object_Accuracy") if c in results_df.columns]
    if "Model" not in results_df.columns or not metrics:
        raise ValueError("results_df must have 'Model' and at least one metric column.")

    summary = results_df.groupby("Model")[metrics].mean().reset_index()
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4), sharey=False)
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        sns.barplot(data=summary, x="Model", y=metric, ax=ax, palette="muted")
        ax.set_title(metric.replace("_", " "))
        ax.set_xlabel("")
        ax.yaxis.set_major_formatter(
            mticker.PercentFormatter(xmax=1.0 if summary[metric].max() <= 1.0 else 100)
        )
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Pipeline Performance Summary", y=1.02)
    fig.tight_layout()
    save_or_show(fig, save_path)


# 2. ERP waveform

def plot_erp(epochs, channel=None, save_path=None):
    """Plot mean ERP ± SEM for target vs non-target epochs."""
    labels = epochs.events[:, -1]
    data = epochs.get_data()          # (n_epochs, n_ch, n_times)
    ch_names = epochs.ch_names

    if channel is not None:
        idx = ch_names.index(channel)
        data = data[:, idx: idx + 1, :]
        ch_labels = [channel]
    else:
        ch_labels = ch_names

    t_data = data[labels == config.TARGET_LABEL]
    nt_data = data[labels == config.NON_TARGET_LABEL]

    fig, axes = plt.subplots(1, len(ch_labels), figsize=(4 * len(ch_labels), 3), squeeze=False)
    for i, (ax, ch) in enumerate(zip(axes[0], ch_labels)):
        t_mean = t_data[:, i, :].mean(0) * 1e6
        nt_mean = nt_data[:, i, :].mean(0) * 1e6
        t_sem = t_data[:, i, :].std(0) / np.sqrt(len(t_data)) * 1e6
        nt_sem = nt_data[:, i, :].std(0) / np.sqrt(len(nt_data)) * 1e6

        ax.plot(AXIS, t_mean, label="Target", color="tab:red")
        ax.fill_between(AXIS, t_mean - t_sem, t_mean + t_sem, alpha=0.2, color="tab:red")
        ax.plot(AXIS, nt_mean, label="Non-target", color="tab:blue")
        ax.fill_between(AXIS, nt_mean - nt_sem, nt_mean + nt_sem, alpha=0.2, color="tab:blue")
        ax.axvline(0, color="k", linewidth=0.8, linestyle="--")
        ax.axhline(0, color="k", linewidth=0.4)
        ax.set_title(ch)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle("ERP: Target vs Non-target", y=1.02)
    fig.tight_layout()
    save_or_show(fig, save_path)


# 3. Confusion matrix

def plot_confusion_matrix(cm, labels=("Non-target", "Target"), save_path=None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    save_or_show(fig, save_path)


# 4. ROC curve

def plot_roc_curve(y_true, y_proba, model_name="Model", save_path=None):
    """ROC curve with AUC annotation."""

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_or_show(fig, save_path)
