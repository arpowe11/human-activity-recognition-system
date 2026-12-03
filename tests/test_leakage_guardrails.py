from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "har"

# preprocessing.py's `y_test` is a pass-through cache key (mirrors the notebook's
# cell 29 np.savez_compressed call exactly) -- it is never read back or used to fit
# or score anything there, so it's allowlisted alongside evaluation.py.
ALLOWED_Y_TEST_MODULES = {"evaluation.py", "preprocessing.py"}


class TestLeakage:
    def test_no_train_test_split_in_src(self):
        offenders = [
            path.name for path in SRC.glob("*.py")
            if "train_test_split" in path.read_text()
        ]
        assert not offenders, f"train_test_split found in: {offenders}"


    def test_only_evaluation_and_cache_passthrough_reference_y_test(self):
        offenders = [
            path.name for path in SRC.glob("*.py")
            if path.name not in ALLOWED_Y_TEST_MODULES and "y_test" in path.read_text()
        ]
        assert not offenders, f"y_test referenced outside evaluation.py: {offenders}"
