from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import pandas as pd

from datadoctor.schema import DatasetArtifact
from datadoctor.extractors.cache import compute_sha1_hash

AG_NEWS_CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


def load_ag_news(
    subsample_train: Optional[int] = 20000,
    seed: int = 42,
    cache_dir: Optional[Union[str, Path]] = None,
) -> DatasetArtifact:
    """Loads the AG News benchmark dataset and constructs a DatasetArtifact.
    
    Standard benchmark setting:
    - 20,000 stratified training samples (5,000 per class from the 120,000 total)
    - 7,600 test samples (untouched)
    - C = 4 classes: World, Sports, Business, Sci/Tech
    """
    from datasets import Dataset, DownloadConfig, load_dataset

    # Prefer an existing local copy.  Besides avoiding needless Hub requests,
    # this makes repeated benchmark runs reproducible in restricted/offline
    # environments.  On a first run we retain the standard download behavior.
    cache_path = str(cache_dir) if cache_dir else None
    # Loading through datasets.load_dataset takes a builder lock even when the
    # prepared Arrow files already exist. A stale lock on shared Windows HF
    # caches can block indefinitely, so use the immutable prepared Arrow splits
    # directly when they are present.
    if cache_dir is not None:
        dataset_cache_root = Path(cache_dir)
    else:
        from datasets.config import HF_DATASETS_CACHE
        dataset_cache_root = Path(HF_DATASETS_CACHE)
    prepared = sorted(
        dataset_cache_root.glob("fancyzhx___ag_news/default/*/*/ag_news-*.arrow"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    train_arrow = next((p for p in prepared if p.name == "ag_news-train.arrow"), None)
    test_arrow = next((p for p in prepared if p.name == "ag_news-test.arrow"), None)
    if train_arrow and test_arrow:
        ds = {"train": Dataset.from_file(str(train_arrow)), "test": Dataset.from_file(str(test_arrow))}
    else:
        try:
            ds = load_dataset(
                "fancyzhx/ag_news",
                cache_dir=cache_path,
                download_config=DownloadConfig(cache_dir=cache_path, local_files_only=True),
            )
        except (FileNotFoundError, ConnectionError, OSError):
            ds = load_dataset("fancyzhx/ag_news", cache_dir=cache_path)
    train_split = ds["train"]
    test_split = ds["test"]

    raw_train_texts = list(train_split["text"])
    raw_train_labels = np.array(train_split["label"], dtype=np.int64)

    raw_test_texts = list(test_split["text"])
    raw_test_labels = np.array(test_split["label"], dtype=np.int64)

    # Stratified subsampling on train split
    # Deduplicate within each class pool by SHA-1 to guarantee unique hashes
    if subsample_train is not None and subsample_train < len(raw_train_labels):
        rng = np.random.default_rng(seed)
        per_class = subsample_train // len(AG_NEWS_CLASSES)
        selected_train_indices = []
        for c in range(len(AG_NEWS_CLASSES)):
            c_indices = np.where(raw_train_labels == c)[0]
            # Remove duplicates: keep only first occurrence of each SHA-1 within this class
            seen_hashes: set = set()
            unique_c_indices = []
            for idx in c_indices:
                h = compute_sha1_hash(raw_train_texts[idx])
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    unique_c_indices.append(idx)
            unique_c_indices = np.array(unique_c_indices, dtype=np.int64)
            chosen = rng.choice(unique_c_indices, size=per_class, replace=False)
            selected_train_indices.extend(chosen)
        selected_train_indices = np.sort(np.array(selected_train_indices, dtype=np.int64))

        train_texts = [raw_train_texts[i] for i in selected_train_indices]
        train_labels = raw_train_labels[selected_train_indices]
    else:
        train_texts = raw_train_texts
        train_labels = raw_train_labels

    n_train = len(train_labels)
    n_test = len(raw_test_labels)
    n_total = n_train + n_test

    all_texts = train_texts + raw_test_texts
    true_labels = np.concatenate([train_labels, raw_test_labels], axis=0)
    given_labels = true_labels.copy()

    split = np.array(["train"] * n_train + ["test"] * n_test)
    sample_ids = np.arange(n_total, dtype=np.int64)
    sha1_hashes = np.array([compute_sha1_hash(t) for t in all_texts], dtype="<U40")
    is_noisy = np.zeros(n_train, dtype=bool)

    artifact = DatasetArtifact(
        dataset_name="ag_news",
        modality="text",
        sample_ids=sample_ids,
        split=split,
        raw_references=all_texts,
        sha1_hashes=sha1_hashes,
        class_names=AG_NEWS_CLASSES,
        given_labels=given_labels,
        true_labels=true_labels,
        is_noisy=is_noisy,
        meta={"subsample_train": subsample_train, "seed": seed},
    )
    artifact.validate("loaded")
    return artifact


def _map_labels(raw_values: List, class_names: Optional[List] = None):
    """Validate and map arbitrary labels to contiguous 0..C-1 integers."""
    if class_names is None:
        try:
            ordered = sorted(set(raw_values))
        except TypeError:
            ordered = sorted(set(raw_values), key=str)
        str_names = [str(v) for v in ordered]
        val_to_idx = {v: i for i, v in enumerate(ordered)}
        str_to_idx = {str(v): i for i, v in enumerate(ordered)}
    else:
        str_names = [str(c) for c in class_names]
        val_to_idx = {c: i for i, c in enumerate(class_names)}
        str_to_idx = {str(c): i for i, c in enumerate(class_names)}

    mapped = []
    offending = []
    for val in raw_values:
        if val in val_to_idx:
            mapped.append(val_to_idx[val])
        elif str(val) in str_to_idx:
            mapped.append(str_to_idx[str(val)])
        else:
            offending.append(val)
    if offending:
        unique_bad = sorted({repr(x) for x in offending})
        raise ValueError(f"Labels not found in class_names {str_names}: {unique_bad}")
    return np.array(mapped, dtype=np.int64), str_names, str_to_idx


def load_from_dataframe(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    split_col: Optional[str] = None,
    true_label_col: Optional[str] = None,
    dataset_name: str = "custom_text",
    class_names: Optional[List[str]] = None,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> DatasetArtifact:
    """Constructs a DatasetArtifact from a pandas DataFrame for text classification."""
    texts = df[text_col].astype(str).tolist()
    labels_raw = df[label_col].tolist()

    numeric_labels, str_class_names, str_to_idx = _map_labels(labels_raw, class_names=class_names)

    n_total = len(texts)
    sample_ids = np.arange(n_total, dtype=np.int64)
    sha1_hashes = np.array([compute_sha1_hash(t) for t in texts], dtype="<U40")

    if split_col is not None:
        if split_col not in df.columns:
            raise KeyError(f"split_col {split_col!r} not found in DataFrame.")
        split = np.array([str(s) for s in df[split_col].tolist()])
        invalid_splits = set(split.tolist()) - {"train", "test"}
        if invalid_splits:
            raise ValueError(f"Invalid split values: {sorted(invalid_splits)}. Expected subset of {{'train', 'test'}}.")
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(n_total)
        n_train = int(n_total * train_ratio)
        split = np.array(["test"] * n_total, dtype="<U5")  # "<U4" would truncate "train" to "trai"
        split[shuffled[:n_train]] = "train"

    train_mask = split == "train"
    if int(np.sum(train_mask)) < 1:
        raise ValueError("Dataset must contain at least 1 training sample.")
    if len(np.unique(numeric_labels[train_mask])) < 2:
        raise ValueError("Training split must contain at least 2 distinct classes.")

    true_labels: Optional[np.ndarray] = None
    is_noisy: Optional[np.ndarray] = None
    if true_label_col is not None:
        if true_label_col not in df.columns:
            raise KeyError(f"true_label_col {true_label_col!r} not found in DataFrame.")
        true_labels, _, _ = _map_labels(df[true_label_col].tolist(), class_names=str_class_names)
        is_noisy = numeric_labels[train_mask] != true_labels[train_mask]

    artifact = DatasetArtifact(
        dataset_name=dataset_name,
        modality="text",
        sample_ids=sample_ids,
        split=split,
        raw_references=texts,
        sha1_hashes=sha1_hashes,
        class_names=str_class_names,
        given_labels=numeric_labels.copy(),
        true_labels=true_labels,
        is_noisy=is_noisy,
        meta={"label_mapping": dict(str_to_idx)},
    )
    artifact.validate("loaded")
    return artifact


def load_from_csv(
    filepath: Union[str, Path],
    text_col: str,
    label_col: str,
    split_col: Optional[str] = None,
    true_label_col: Optional[str] = None,
    dataset_name: Optional[str] = None,
    **kwargs,
) -> DatasetArtifact:
    """Reads a delimited text file into a DatasetArtifact.

    Kept for backward compatibility; parsing goes through the universal reader
    (encoding fallback, delimiter sniffing, every DD4 format).
    """
    from datadoctor.io.universal import inspect_file

    filepath = Path(filepath)
    df = inspect_file(filepath).dataframe
    name = dataset_name or filepath.stem
    return load_from_dataframe(
        df,
        text_col=text_col,
        label_col=label_col,
        split_col=split_col,
        true_label_col=true_label_col,
        dataset_name=name,
        **kwargs,
    )

