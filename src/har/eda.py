"""
eda.py - exploratory data analysis plots for the HAR dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

from har.data import ACTIVITY_NAMES


def _labels_map():
    """Map integer label indices to activity names."""
    return {idx: name for idx, name in enumerate(ACTIVITY_NAMES)}


def plot_class_distribution(train, val, test, figures_dir):
    """Save class_distribution.png: activity counts across train/val/test."""
    train_labels = train['y']
    val_labels = val['y']
    test_labels = test['y']

    # Map indices to names
    labels_map = _labels_map()

    all_labels = np.concatenate([train_labels, val_labels, test_labels])
    partitions = (['Train'] * len(train_labels)) + (['Val'] * len(val_labels)) + (['Test'] * len(test_labels))

    df_dist = pd.DataFrame({
        'Activity': [labels_map[x] for x in all_labels],
        'Partition': partitions
    })

    plt.figure(figsize=(12, 6))
    sns.countplot(data=df_dist, x='Activity', hue='Partition', order=ACTIVITY_NAMES)
    plt.title('Activity Distribution Across Train, Val, and Test Splits')
    plt.xticks(rotation=30, ha='right')
    plt.ylabel('Window Count')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(figures_dir / 'class_distribution.png', dpi=150)
    plt.show()
    plt.close()


def plot_windows_per_subject(train, val, test, figures_dir):
    """Save windows_per_subject.png: window counts per subject, by partition."""
    train_subjects = train['subjects']
    val_subjects = val['subjects']
    test_subjects = test['subjects']

    all_subjects = np.concatenate([train_subjects, val_subjects, test_subjects])
    subject_partitions = (['Train'] * len(train_subjects)) + (['Val'] * len(val_subjects)) + (['Test'] * len(test_subjects))

    df_subj = pd.DataFrame({
        'Subject': all_subjects,
        'Partition': subject_partitions
    })

    plt.figure(figsize=(14, 6))
    sns.countplot(data=df_subj, x='Subject', hue='Partition', palette='Set2')
    plt.title('Number of Windows Recorded Per Subject (by Partition)')
    plt.xlabel('Subject ID')
    plt.ylabel('Window Count')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(figures_dir / 'windows_per_subject.png', dpi=150)
    plt.show()
    plt.close()


def plot_raw_signals(train, figures_dir):
    """Save raw_signals_per_activity.png: one raw signal window per activity."""
    train_labels = train['y']

    # Plot the raw body acceleration channels (x, y, z), not a magnitude.
    # Signals channels 0, 1, 2 correspond to body_acc_x/y/z per the SIGNALS definition.

    plt.figure(figsize=(15, 12))

    for i, activity_name in enumerate(ACTIVITY_NAMES):
        # Find the index of the first window belonging to this activity
        act_idx = np.where(train_labels == i)[0][0]
        window = train['signals'][act_idx]  # shape (128, 9)

        # Plot three representative channels (e.g., total acceleration x, y, z)
        plt.subplot(3, 2, i + 1)
        plt.plot(window[:, 0], label='Acc X', alpha=0.8)
        plt.plot(window[:, 1], label='Acc Y', alpha=0.8)
        plt.plot(window[:, 2], label='Acc Z', alpha=0.8)
        plt.title(f'Raw Signals - {activity_name}')
        plt.xlabel('Timestep (50Hz)')
        plt.ylabel('Acceleration (g)')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(figures_dir / 'raw_signals_per_activity.png', dpi=150)
    plt.show()
    plt.close()


def plot_sitting_vs_standing(train, figures_dir):
    """Save sitting_vs_standing.png: engineered-feature boxplots for the two stationary classes."""
    train_labels = train['y']

    # Analyze feature differences on stationary channels (SITTING vs STANDING)
    sit_indices = np.where(train_labels == ACTIVITY_NAMES.index('SITTING'))[0]
    stand_indices = np.where(train_labels == ACTIVITY_NAMES.index('STANDING'))[0]

    # Use the first 5 engineered features from X (columns 0-4)
    sit_features = train['X'][sit_indices, :5]
    stand_features = train['X'][stand_indices, :5]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.boxplot(data=pd.DataFrame(sit_features), ax=axes[0])
    axes[0].set_title('Features 0-4 Distribution: SITTING')
    axes[0].set_ylabel('Normalized Range [-1, 1]')

    sns.boxplot(data=pd.DataFrame(stand_features), ax=axes[1])
    axes[1].set_title('Features 0-4 Distribution: STANDING')
    axes[1].set_ylabel('Normalized Range [-1, 1]')

    plt.tight_layout()
    plt.savefig(figures_dir / 'sitting_vs_standing.png', dpi=150)
    plt.show()
    plt.close()


def plot_pca(train, figures_dir):
    """Save pca_clustering.png: 2D PCA of the 561 features, colored by activity and by subject."""
    train_labels = train['y']
    train_subjects = train['subjects']
    labels_map = _labels_map()

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(train['X'])

    df_pca = pd.DataFrame({
        'PCA1': pca_result[:, 0],
        'PCA2': pca_result[:, 1],
        'Activity': [labels_map[x] for x in train_labels],
        'Subject': [f"Subj {s}" for s in train_subjects]
    })

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='Activity', alpha=0.5, ax=axes[0], palette='tab10')
    axes[0].set_title('PCA of 561 Engineered Features Colored by Activity')

    sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='Subject', alpha=0.4, ax=axes[1], palette='tab20', legend=False)
    axes[1].set_title('PCA Colored by Subject ID (Note Local Clustering / User Biases)')

    plt.tight_layout()
    plt.savefig(figures_dir / 'pca_clustering.png', dpi=150)
    plt.show()
    plt.close()


def run_eda(train, val, test, figures_dir):
    """Generate and save all five EDA figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    print(f"Figures will be saved to: {figures_dir}")

    plot_class_distribution(train, val, test, figures_dir)
    plot_windows_per_subject(train, val, test, figures_dir)
    plot_raw_signals(train, figures_dir)
    plot_sitting_vs_standing(train, figures_dir)
    plot_pca(train, figures_dir)
