import numpy as np

from har.preprocessing import preprocess_cnn


class TestPreprocessing:
    def test_preprocess_cnn_train_mean_zero_std_one(self):
        rng = np.random.default_rng(0)
        signals_train = rng.normal(loc=5.0, scale=2.0, size=(50, 128, 9)).astype(np.float32)
        train = {"signals": signals_train}
        val = {"signals": signals_train[:5]}
        test = {"signals": signals_train[:5]}

        signals_train_p, _, _, _, _ = preprocess_cnn(train, val, test)

        assert np.allclose(signals_train_p.mean(axis=(0, 1)), 0, atol=1e-5)
        assert np.allclose(signals_train_p.std(axis=(0, 1)), 1, atol=1e-5)


    def test_preprocess_cnn_zero_std_channel_no_divide_by_zero(self):
        n = 20
        signals_train = np.zeros((n, 128, 9), dtype=np.float32)
        signals_train[:, :, 0] = 3.0  # constant channel -> std 0
        train = {"signals": signals_train}
        val = {"signals": signals_train}
        test = {"signals": signals_train}

        signals_train_p, _, _, _, stds = preprocess_cnn(train, val, test)

        assert np.isfinite(signals_train_p).all()
        assert stds[0, 0, 0] == 1.0


    def test_preprocess_cnn_uses_train_stats_only(self):
        train_signals = np.zeros((10, 128, 9), dtype=np.float32)
        val_signals = np.full((10, 128, 9), 100.0, dtype=np.float32)
        train = {"signals": train_signals}
        val = {"signals": val_signals}
        test = {"signals": train_signals}

        _, signals_val_p, _, _, _ = preprocess_cnn(train, val, test)

        # val standardized with train's mean (0) / std (1): (100 - 0) / 1 == 100
        assert np.allclose(signals_val_p, 100.0)
