import numpy as np
import pytest

from har.data import assert_no_leakage, check_holdout, split_train_val, OFFICIAL_SUBJECTS


class TestHarData:
    def test_assert_no_leakage_raises_on_overlap(self):
        train = {"subjects": np.array([1, 1, 2])}
        val = {"subjects": np.array([2, 3])}
        with pytest.raises(AssertionError):
            assert_no_leakage(train=train, val=val)


    def test_assert_no_leakage_passes_when_disjoint(self):
        train = {"subjects": np.array([1, 1, 2])}
        val = {"subjects": np.array([3, 3])}
        assert_no_leakage(train=train, val=val)


    def test_split_train_val_preserves_order_and_counts(self):
        train_part = {
            "X": np.arange(10).reshape(5, 2),
            "y": np.array([0, 1, 2, 3, 4]),
            "subjects": np.array([1, 2, 1, 2, 1]),
        }
        splits = {"val_subjects": [2], "windows": {"train": 3, "val": 2}}

        train, val = split_train_val(train_part, splits)

        assert list(train["y"]) == [0, 2, 4]
        assert list(val["y"]) == [1, 3]


    def test_split_train_val_raises_on_count_mismatch(self):
        train_part = {
            "y": np.array([0, 1, 2]),
            "subjects": np.array([1, 2, 1]),
        }
        splits = {"val_subjects": [2], "windows": {"train": 99, "val": 1}}

        with pytest.raises(AssertionError):
            split_train_val(train_part, splits)


    def test_check_holdout_fails_when_val_subject_missing_class(self):
        val_subject, other_subject = sorted(OFFICIAL_SUBJECTS["train"])[:2]
        subjects = np.array([val_subject] * 5 + [other_subject] * 6)
        y = np.array([0, 1, 2, 3, 4] + [0, 1, 2, 3, 4, 5])
        train_part = {"subjects": subjects, "y": y}

        with pytest.raises(AssertionError):
            check_holdout(train_part, val_subjects={val_subject})


    def test_check_holdout_passes_when_val_subject_has_all_classes(self):
        val_subject, other_subject = sorted(OFFICIAL_SUBJECTS["train"])[:2]
        subjects = np.array([val_subject] * 6 + [other_subject] * 6)
        y = np.array([0, 1, 2, 3, 4, 5] + [0, 1, 2, 3, 4, 5])
        train_part = {"subjects": subjects, "y": y}

        check_holdout(train_part, val_subjects={val_subject})
