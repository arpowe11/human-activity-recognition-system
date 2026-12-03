import numpy as np

from har.models import build_mlp_model, build_cnn_model


class TestModels:
    def test_mlp_output_shape_and_params(self):
        model = build_mlp_model()
        out = model(np.zeros((4, 561), dtype="float32"))

        assert out.shape == (4, 6)
        assert model.count_params() == 177542


    def test_cnn_output_shape_and_params(self):
        model = build_cnn_model()
        out = model(np.zeros((4, 128, 9), dtype="float32"))

        assert out.shape == (4, 6)
        assert model.count_params() == 173254
