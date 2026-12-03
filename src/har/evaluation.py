"""
evaluation.py - test-set evaluation for the HAR models. This is the only module that touches y_test.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from har.config import Config
from har.data import ACTIVITY_NAMES


def load_eval_inputs(cache_path, results_dir):
    """Load the preprocessed test arrays and both best-weight models."""
    print("Loading preprocessed dataset partitions...")
    loaded_data = np.load(cache_path)

    X_test = loaded_data['X_test']
    signals_test = loaded_data['signals_test']
    y_test = loaded_data['y_test']

    print("Loading saved MLP and CNN models with best weights...")
    mlp_best_path = results_dir / 'MLP_Model_best.keras'
    cnn_best_path = results_dir / 'CNN_1D_Model_best.keras'

    mlp_model = tf.keras.models.load_model(mlp_best_path)
    cnn_model = tf.keras.models.load_model(cnn_best_path)

    return X_test, signals_test, y_test, mlp_model, cnn_model


def predict_and_score(model, X, y, label):
    """Predict on X and return preds, accuracy, and macro-F1 against y."""
    pred_probs = model.predict(X, verbose=0)
    preds = np.argmax(pred_probs, axis=1)

    acc = np.mean(preds == y)
    f1 = f1_score(y, preds, average='macro')

    print(f"\n{label} Test Accuracy: {acc:.4f} | Macro-F1: {f1:.4f}")

    return preds, acc, f1


def print_reports(y, preds, target_names, title):
    """Print the sklearn per-class classification report under a title."""
    print(f"\n--- {title} Classification Report ---")
    print(classification_report(y, preds, target_names=target_names))


def plot_learning_curves(results_dir, figures_dir):
    """Save learning_curves.png: MLP/CNN accuracy and loss curves from their saved histories."""
    print("Generating Learning Curves...")
    with open(results_dir / 'mlp_history.json', 'r') as f:
        mlp_history = json.load(f)
    with open(results_dir / 'cnn_history.json', 'r') as f:
        cnn_history = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # MLP Learning Curves
    axes[0, 0].plot(mlp_history['accuracy'], label='Train Acc', color='navy')
    axes[0, 0].plot(mlp_history['val_accuracy'], label='Val Acc', color='darkorange', linestyle='--')
    axes[0, 0].set_title('MLP Accuracy Curve')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle=':')

    axes[0, 1].plot(mlp_history['loss'], label='Train Loss', color='navy')
    axes[0, 1].plot(mlp_history['val_loss'], label='Val Loss', color='darkorange', linestyle='--')
    axes[0, 1].set_title('MLP Loss Curve')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle=':')

    # CNN Learning Curves
    axes[1, 0].plot(cnn_history['accuracy'], label='Train Acc', color='teal')
    axes[1, 0].plot(cnn_history['val_accuracy'], label='Val Acc', color='magenta', linestyle='--')
    axes[1, 0].set_title('1D CNN Accuracy Curve')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle=':')

    axes[1, 1].plot(cnn_history['loss'], label='Train Loss', color='teal')
    axes[1, 1].plot(cnn_history['val_loss'], label='Val Loss', color='magenta', linestyle='--')
    axes[1, 1].set_title('1D CNN Loss Curve')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle=':')

    plt.tight_layout()
    plt.savefig(figures_dir / 'learning_curves.png', dpi=150)
    plt.show()
    plt.close()


def plot_confusion_matrices(y_test, mlp_preds, cnn_preds, figures_dir):
    """Save confusion_matrices.png: row-normalized confusion matrices for both models."""
    print("Generating and saving confusion matrices...")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for i, (preds, title, cmap) in enumerate([
        (mlp_preds, 'MLP Confusion Matrix (Row-Normalized)', 'Blues'),
        (cnn_preds, '1D CNN Confusion Matrix (Row-Normalized)', 'Greens')
    ]):
        cm = confusion_matrix(y_test, preds)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        sns.heatmap(cm_norm, annot=True, fmt='.2f', xticklabels=ACTIVITY_NAMES,
                    yticklabels=ACTIVITY_NAMES, cmap=cmap, ax=axes[i], cbar=False)
        axes[i].set_title(title, fontsize=14)
        axes[i].set_xlabel('Predicted Label', fontsize=12)
        axes[i].set_ylabel('True Label', fontsize=12)
        axes[i].set_xticklabels(ACTIVITY_NAMES, rotation=30, ha='right')

    plt.tight_layout()
    plt.savefig(figures_dir / 'confusion_matrices.png', dpi=150)
    plt.show()
    plt.close()


def save_comparison(mlp_model, cnn_model, mlp_acc, mlp_f1, cnn_acc, cnn_f1,
                     experiments_csv_path=Config.EXPERIMENTS_CSV, comparison_csv_path=Config.COMPARISON_CSV):
    """Build and save comparison.csv: params, training time, test accuracy/macro-F1 for both models."""
    print("Saving comparison table...")
    experiments_df = pd.read_csv(experiments_csv_path)
    # Reads the latest run per model (experiments.csv is an append-only log); see docs/equivalence.md.
    mlp_time = experiments_df.loc[experiments_df['Model'] == 'MLP_Model', 'Training Time (s)'].values[-1]
    cnn_time = experiments_df.loc[experiments_df['Model'] == 'CNN_1D_Model', 'Training Time (s)'].values[-1]

    mlp_params = mlp_model.count_params()
    cnn_params = cnn_model.count_params()

    comparison_df = pd.DataFrame({
        'Metric': ['Parameters', 'Training Time (s)', 'Test Accuracy', 'Test Macro-F1'],
        'MLP (Engineered Features)': [mlp_params, mlp_time, round(mlp_acc, 4), round(mlp_f1, 4)],
        '1D CNN (Raw Signals)': [cnn_params, cnn_time, round(cnn_acc, 4), round(cnn_f1, 4)]
    })
    comparison_df.to_csv(comparison_csv_path, index=False)

    return comparison_df


def paired_error_analysis(y_test, mlp_preds, cnn_preds):
    """Count windows both/neither/only-one model got right on the test set."""
    print("Performing paired error analysis...")
    correct_mlp = (mlp_preds == y_test)
    correct_cnn = (cnn_preds == y_test)

    both_correct = np.sum(correct_mlp & correct_cnn)
    both_incorrect = np.sum(~correct_mlp & ~correct_cnn)
    mlp_only = np.sum(correct_mlp & ~correct_cnn)
    cnn_only = np.sum(~correct_mlp & correct_cnn)
    total_test = len(y_test)

    print(f"Combined prediction breakdown on Test set ({total_test} total windows):")
    print(f"  - Both Correct: {both_correct} ({both_correct/total_test*100:.2f}%)")
    print(f"  - Both Incorrect: {both_incorrect} ({both_incorrect/total_test*100:.2f}%)")
    print(f"  - MLP Only Correct: {mlp_only} ({mlp_only/total_test*100:.2f}%)")
    print(f"  - CNN Only Correct: {cnn_only} ({cnn_only/total_test*100:.2f}%)")

    return {
        'both_correct': int(both_correct),
        'both_incorrect': int(both_incorrect),
        'mlp_only': int(mlp_only),
        'cnn_only': int(cnn_only),
        'total_test': int(total_test),
    }


def per_subject_accuracy(y_test, test_subjects, mlp_preds, cnn_preds, figures_dir):
    """Save per_subject_generalization.png: per-subject test accuracy for both models."""
    print("Calculating per-subject accuracy distribution...")
    unique_test_subjects = np.unique(test_subjects)
    subject_accuracies = []

    for subj in unique_test_subjects:
        subj_idx = (test_subjects == subj)
        subj_y = y_test[subj_idx]

        subj_mlp_acc = np.mean(mlp_preds[subj_idx] == subj_y)
        subj_cnn_acc = np.mean(cnn_preds[subj_idx] == subj_y)

        subject_accuracies.append({
            'Subject': f"Subj {subj}",
            'MLP Accuracy': subj_mlp_acc,
            'CNN Accuracy': subj_cnn_acc
        })

    df_subj_acc = pd.DataFrame(subject_accuracies)

    # Plot per-subject accuracies
    plt.figure(figsize=(14, 6))
    df_melted = df_subj_acc.melt(id_vars='Subject', var_name='Model', value_name='Accuracy')
    sns.barplot(data=df_melted, x='Subject', y='Accuracy', hue='Model', palette='Set1')
    plt.title('Accuracy Across Disjoint Test Subjects (Generalization Robustness Check)')
    plt.ylim(0.7, 1.02)
    plt.ylabel('Test Accuracy')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / 'per_subject_generalization.png', dpi=150)
    plt.show()
    plt.close()

    return df_subj_acc


def run_evaluation(test_subjects, cache_path=Config.PREPROCESSED_CACHE_PATH, results_dir=Config.RESULTS_DIR,
                    figures_dir=Config.FIGURES_DIR, experiments_csv_path=Config.EXPERIMENTS_CSV,
                    comparison_csv_path=Config.COMPARISON_CSV):
    """Run the full test-set evaluation: reports, figures, comparison table, error analysis."""
    X_test, signals_test, y_test, mlp_model, cnn_model = load_eval_inputs(cache_path, results_dir)

    mlp_preds, mlp_acc, mlp_f1 = predict_and_score(mlp_model, X_test, y_test, 'MLP')
    cnn_preds, cnn_acc, cnn_f1 = predict_and_score(cnn_model, signals_test, y_test, '1D CNN')

    print_reports(y_test, mlp_preds, ACTIVITY_NAMES, 'MLP')
    print_reports(y_test, cnn_preds, ACTIVITY_NAMES, '1D CNN')

    plot_learning_curves(results_dir, figures_dir)
    plot_confusion_matrices(y_test, mlp_preds, cnn_preds, figures_dir)

    comparison_df = save_comparison(mlp_model, cnn_model, mlp_acc, mlp_f1, cnn_acc, cnn_f1,
                                     experiments_csv_path, comparison_csv_path)
    print(comparison_df)

    error_counts = paired_error_analysis(y_test, mlp_preds, cnn_preds)
    df_subj_acc = per_subject_accuracy(y_test, test_subjects, mlp_preds, cnn_preds, figures_dir)

    return {
        'mlp_preds': mlp_preds, 'mlp_acc': mlp_acc, 'mlp_f1': mlp_f1,
        'cnn_preds': cnn_preds, 'cnn_acc': cnn_acc, 'cnn_f1': cnn_f1,
        'comparison_df': comparison_df,
        'error_counts': error_counts,
        'df_subj_acc': df_subj_acc,
    }
