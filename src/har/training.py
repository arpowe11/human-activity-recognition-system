"""
training.py - shared training loop, callbacks, and experiment logging for the HAR models.
"""

import time
import json

import pandas as pd
import tensorflow as tf
import keras
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from har.config import Config


HISTORY_FILENAMES = {
    "MLP_Model": "mlp_history.json",
    "CNN_1D_Model": "cnn_history.json",
}


def get_callbacks(model_name, results_dir=Config.RESULTS_DIR):
    """Build the EarlyStopping/ReduceLROnPlateau/ModelCheckpoint callbacks for training."""
    checkpoint_path = results_dir / f"{model_name}_best.keras"
    return [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-5, verbose=1),
        ModelCheckpoint(filepath=str(checkpoint_path), monitor='val_loss', save_best_only=True, verbose=0)
    ]


def log_experiment(model_name, elapsed_time, val_loss, val_accuracy, experiments_csv_path=Config.EXPERIMENTS_CSV):
    """Append one run's result row to the experiments.csv log."""
    new_row = pd.DataFrame([{
        'Model': model_name,
        'Training Time (s)': round(elapsed_time, 2),
        'Val Loss': round(val_loss, 4),
        'Val Accuracy': round(val_accuracy, 4)
    }])
    if experiments_csv_path.exists():
        df = pd.read_csv(experiments_csv_path)
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row
    df.to_csv(experiments_csv_path, index=False)
    print(f"Experiment logged successfully to: {experiments_csv_path}")


def train_model(builder, X_train, y_train, X_val, y_val, model_name, results_dir=Config.RESULTS_DIR):
    """Seed, build, compile, fit, and log one model; saves its best checkpoint and history."""
    # Seed for reproducibility
    keras.utils.set_random_seed(Config.SEED)
    tf.config.experimental.enable_op_determinism()

    model = builder()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"Starting {model_name} Training...")
    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        callbacks=get_callbacks(model_name, results_dir),
        verbose=2
    )
    elapsed = time.time() - start_time
    print(f"{model_name} training finished in {elapsed:.2f} seconds.")

    # Evaluate on Validation set
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"{model_name} Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.4f}")

    # Save history
    history_path = results_dir / HISTORY_FILENAMES[model_name]
    with open(history_path, 'w') as f:
        json.dump(history.history, f)

    log_experiment(model_name, elapsed, val_loss, val_acc)

    return model, history, elapsed
