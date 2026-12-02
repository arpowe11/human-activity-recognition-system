"""
preprocessing.py - MLP/CNN preprocessing for the HAR dataset. All fitting is on train only.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

from har.config import Config


def preprocess_mlp(train, val, test):
    """Cell 25. Fit on train only. Returns X_train, X_val, X_test (processed), scaler."""
    # MLP inputs: Check min/max range of engineered features
    print(f"Original Train X range: [{train['X'].min():.4f}, {train['X'].max():.4f}]")

    # If any feature falls slightly outside [-1, 1], we can apply StandardScaler fit on training only
    if train['X'].min() < -1.05 or train['X'].max() > 1.05:
        print("Features slightly out of standard range. Fitting StandardScaler on Train...")
        scaler = StandardScaler()
        X_train_processed = scaler.fit_transform(train['X'])
        X_val_processed = scaler.transform(val['X'])
        X_test_processed = scaler.transform(test['X'])
    else:
        print("Features are already properly bounded in [-1, 1]. Keeping original values.")
        scaler = None
        X_train_processed = train['X']
        X_val_processed = val['X']
        X_test_processed = test['X']

    return X_train_processed, X_val_processed, X_test_processed, scaler


def preprocess_cnn(train, val, test):
    """Cell 27. Fit on train only. Returns signals_{train,val,test}_processed, channel_means, channel_stds."""
    # 2. CNN inputs: signals shape is (N, 128, 9)
    # Compute channel-wise mean and std across samples (axis 0) and time steps (axis 1) of the training set
    signals_train = train['signals']
    signals_val = val['signals']
    signals_test = test['signals']

    channel_means = np.mean(signals_train, axis=(0, 1), keepdims=True)  # shape (1, 1, 9)
    channel_stds = np.std(signals_train, axis=(0, 1), keepdims=True)  # shape (1, 1, 9)

    # Avoid division by zero
    channel_stds[channel_stds == 0] = 1.0

    signals_train_processed = (signals_train - channel_means) / channel_stds
    signals_val_processed = (signals_val - channel_means) / channel_stds
    signals_test_processed = (signals_test - channel_means) / channel_stds

    print(f"Processed Train signals shape: {signals_train_processed.shape}")
    print(f"Processed Train signals channel-wise mean:\n{np.mean(signals_train_processed, axis=(0, 1))}")
    print(f"Processed Train signals channel-wise std:\n{np.std(signals_train_processed, axis=(0, 1))}")

    return signals_train_processed, signals_val_processed, signals_test_processed, channel_means, channel_stds


def check_processed(X_train, signals_train):
    """Cell 29 NaN asserts."""
    assert not np.isnan(X_train).any(), "NaN values found in X_train_processed!"
    assert not np.isnan(signals_train).any(), "NaN values found in signals_train_processed!"


def save_preprocessed(path, X_train, X_val, X_test, signals_train, signals_val, signals_test, y_train, y_val, y_test):
    """Cell 29 np.savez_compressed call. Keys match exactly: evaluation loads by these names."""
    np.savez_compressed(
        path,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        signals_train=signals_train,
        signals_val=signals_val,
        signals_test=signals_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )
    print(f"Preprocessed arrays cached to: {path}")


def load_preprocessed(path):
    """Cell 42 step 1 reads this cache."""
    with np.load(path) as npz:
        return {key: npz[key] for key in npz.files}


def preprocess_all(train, val, test, cache_path=Config.PREPROCESSED_CACHE_PATH):
    """Convenience: runs both, asserts, saves, returns a dict."""
    X_train, X_val, X_test, scaler = preprocess_mlp(train, val, test)
    signals_train, signals_val, signals_test, channel_means, channel_stds = preprocess_cnn(train, val, test)

    check_processed(X_train, signals_train)

    y_train, y_val, y_test = train['y'], val['y'], test['y']

    save_preprocessed(
        cache_path,
        X_train, X_val, X_test,
        signals_train, signals_val, signals_test,
        y_train, y_val, y_test,
    )

    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'signals_train': signals_train, 'signals_val': signals_val, 'signals_test': signals_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
        'scaler': scaler,
        'channel_means': channel_means, 'channel_stds': channel_stds,
    }
