"""
Download, load, cache, and verify the UCI HAR dataset.
"""

from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from har.config import Config


URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")

SIGNALS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)


ACTIVITY_NAMES = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                  "SITTING", "STANDING", "LAYING")

SPLITS = ("train", "test")
KEYS = ("X", "signals", "y", "subjects")
EXPECTED_N = {"train": 7352, "test": 2947}
OFFICIAL_SUBJECTS = {
    "train": frozenset({1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21,
                        22, 23, 25, 26, 27, 28, 29, 30}),
    "test": frozenset({2, 4, 9, 10, 12, 13, 18, 20, 24}),
}

VAL_SUBJECTS = frozenset({8, 11, 21, 26, 29})


def download_dataset(raw_dir, zip_dir):
    """Fetch and unzip (twice) into raw_dir. No-op if already present."""
    raw_dir, zip_dir = Path(raw_dir), Path(zip_dir)
    dataset_dir = raw_dir / "UCI HAR Dataset"
    if dataset_dir.exists():
        print("dataset already present, skipping download")
        return dataset_dir

    zip_dir.mkdir(parents=True, exist_ok=True)
    outer = zip_dir / "uci_har_outer.zip"
    if not outer.exists():
        print("downloading...")
        urllib.request.urlretrieve(URL, outer)

    with zipfile.ZipFile(outer) as z:
        inner_name = next(n for n in z.namelist() if n.endswith(".zip"))
        z.extract(inner_name, zip_dir)

    tmp = raw_dir / "_extracting"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_dir / inner_name) as z:
        members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
        z.extractall(tmp, members=members)
    (tmp / "UCI HAR Dataset").rename(dataset_dir)
    shutil.rmtree(tmp)
    return dataset_dir


def _read_txt(path, dtype):
    """Read a whitespace-delimited UCI HAR text file into a numpy array."""
    return pd.read_csv(path, sep=r"\s+", header=None, dtype=dtype).to_numpy()


def load_partition(dataset_dir, split):
    """Load one official partition (train/test) from its raw text files."""
    d = Path(dataset_dir) / split
    X = _read_txt(d / f"X_{split}.txt", np.float32)
    y_raw = _read_txt(d / f"y_{split}.txt", np.int64).ravel()
    subjects = _read_txt(d / f"subject_{split}.txt", np.int64).ravel()
    signals = np.stack(
        [_read_txt(d / "Inertial Signals" / f"{s}_{split}.txt", np.float32)
         for s in SIGNALS],
        axis=-1,  # (N, 128) x 9 -> (N, 128, 9)
    )

    assert set(np.unique(y_raw).tolist()) == set(range(1, 7)), \
        f"{split}: raw labels not 1-6: {np.unique(y_raw)}"
    y = y_raw - 1  # the ONLY place the 1-6 -> 0-5 remap happens

    return {"X": X, "signals": signals, "y": y, "subjects": subjects}


def load_dataset(dataset_dir, cache_path):
    """Parse the text files once, then load from a single .npz on later runs."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path) as z:
            data = {s: {k: z[f"{s}_{k}"] for k in KEYS} for s in SPLITS}
        print(f"loaded cache {cache_path.name}")
        return data

    data = {s: load_partition(dataset_dir, s) for s in SPLITS}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **{f"{s}_{k}": data[s][k]
                                       for s in SPLITS for k in KEYS})
    print(f"parsed text files, wrote cache {cache_path.name}")
    return data


def verify(data):
    """Fail loudly if anything about the dataset is off."""
    for s in SPLITS:
        p, n = data[s], EXPECTED_N[s]
        assert p["X"].shape == (n, 561), f"{s} X: {p['X'].shape}"
        assert p["signals"].shape == (n, 128, len(
            SIGNALS)), f"{s} signals: {p['signals'].shape}"
        assert p["y"].shape == (n,) and p["subjects"].shape == (
            n,), f"{s} y/subjects length"
        assert set(np.unique(p["y"]).tolist()) == set(
            range(6)), f"{s} labels not 0-5"

        ids = set(np.unique(p["subjects"]).tolist())
        assert ids == OFFICIAL_SUBJECTS[s], \
            f"{s} subjects differ: extra {ids - OFFICIAL_SUBJECTS[s]}, missing {OFFICIAL_SUBJECTS[s] - ids}"

        for k in ("X", "signals"):
            assert not np.isnan(p[k]).any(), f"{s} {k} has NaNs"
        lo, hi = float(p["X"].min()), float(p["X"].max())
        assert -1 - 1e-6 <= lo and hi <= 1 + \
            1e-6, f"{s} X outside [-1, 1]: [{lo}, {hi}]"

    tr = set(data["train"]["subjects"].tolist())
    te = set(data["test"]["subjects"].tolist())
    assert not tr & te, f"train/test subjects overlap: {tr & te}"
    total = sum(len(data[s]["y"]) for s in SPLITS)
    assert total == 10_299, f"total windows {total}"

    for s in SPLITS:
        p = data[s]
        print(f"{s:5}  X {p['X'].shape}  signals {p['signals'].shape}  "
              f"subjects {len(set(p['subjects'].tolist()))}")
    print(f"total {total} windows, subjects disjoint, all checks passed")


def check_holdout(train_part, val_subjects=VAL_SUBJECTS, tol=0.03):
    """Every val subject must have all six classes; train/val class mix should be close.

    Uses only the official training partition, never test.
    """
    subj, y = train_part["subjects"], train_part["y"]
    val_subjects = set(val_subjects)
    unknown = val_subjects - OFFICIAL_SUBJECTS["train"]
    assert not unknown, f"not training subjects: {sorted(unknown)}"

    counts = pd.crosstab(pd.Series(subj, name="subject"),
                         pd.Series(y, name="label"))
    counts.columns = [ACTIVITY_NAMES[c] for c in counts.columns]
    missing = {s: [c for c in counts.columns if counts.loc[s, c] == 0]
               for s in sorted(val_subjects)}
    missing = {s: m for s, m in missing.items() if m}
    assert not missing, f"val subjects missing classes: {missing}"

    is_val = np.isin(subj, sorted(val_subjects))
    dist = pd.DataFrame({
        "train": pd.Series(y[~is_val]).value_counts(normalize=True),
        "val": pd.Series(y[is_val]).value_counts(normalize=True),
    }).sort_index()
    dist.index = [ACTIVITY_NAMES[i] for i in dist.index]
    dist["gap"] = (dist["val"] - dist["train"]).abs()

    worst = dist["gap"].max()
    status = "OK" if worst <= tol else "WARNING: consider swapping a subject"
    print(f"val = {len(val_subjects)} subjects, {is_val.mean():.1%} of training windows; "
          f"largest class-proportion gap {worst:.1%} ({status})")
    return dist


def load_or_create_splits(path, data, val_subjects=VAL_SUBJECTS):
    """Read splits.json if it exists; otherwise check the holdout and write it once."""
    path = Path(path)
    if path.exists():
        splits = json.loads(path.read_text())
        assert set(splits["val_subjects"]) == set(val_subjects), (
            f"{path.name} has val {splits['val_subjects']} but VAL_SUBJECTS is "
            f"{sorted(val_subjects)}. If that change is intentional, delete {path.name} "
            "and rerun (and tell your partner).")
        print(f"read {path.name} (created {splits['created']})")
        return splits

    check_holdout(data["train"], val_subjects)
    is_val = np.isin(data["train"]["subjects"], sorted(val_subjects))
    splits = {
        "train_subjects": sorted(OFFICIAL_SUBJECTS["train"] - set(val_subjects)),
        "val_subjects": sorted(val_subjects),
        "test_subjects": sorted(OFFICIAL_SUBJECTS["test"]),
        "windows": {"train": int((~is_val).sum()),
                    "val": int(is_val.sum()),
                    "test": int(len(data["test"]["y"]))},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2))
    print(f"wrote {path.name}")
    return splits


def split_train_val(train_part, splits):
    """Split the official training partition by subject. Window order is preserved."""
    is_val = np.isin(train_part["subjects"], splits["val_subjects"])
    train = {k: v[~is_val] for k, v in train_part.items()}
    val = {k: v[is_val] for k, v in train_part.items()}
    assert len(
        train["y"]) == splits["windows"]["train"], "train window count differs from splits.json"
    assert len(
        val["y"]) == splits["windows"]["val"], "val window count differs from splits.json"
    return train, val


def assert_no_leakage(**parts):
    """Raise if any two partitions share a subject. Call as assert_no_leakage(train=..., val=..., test=...)."""
    ids = {name: set(np.unique(p["subjects"]).tolist())
           for name, p in parts.items()}
    for a, b in combinations(ids, 2):
        overlap = ids[a] & ids[b]
        assert not overlap, f"{a}/{b} share subjects {sorted(overlap)}"
    print("no subject overlap: " +
          ", ".join(f"{n} {len(s)} subjects" for n, s in ids.items()))


def prepare_data():
    """Download, load, split, and leakage-check the dataset in one call."""
    dataset_dir = download_dataset(Config.DATA_RAW, Config.DATA_ZIPS)
    data = load_dataset(dataset_dir, Config.RAW_CACHE_PATH)
    verify(data)
    splits = load_or_create_splits(Config.SPLITS_PATH, data)
    train, val = split_train_val(data["train"], splits)
    test = data["test"]
    assert_no_leakage(train=train, val=val, test=test)
    return data, train, val, test
