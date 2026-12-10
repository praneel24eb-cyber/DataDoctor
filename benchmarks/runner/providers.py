"""Artifact providers isolating dataset loading and embedding caches from the runner."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Protocol

import numpy as np

from datadoctor.schema import DatasetArtifact
from datadoctor.extractors.cache import record_cache_access


def _normalise(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def _content_cache_path(
    artifact: DatasetArtifact, backbone_id: str, cache_dir: Path, fit_scope: Optional[str] = None
) -> Path:
    digest = hashlib.sha1("|".join(artifact.sha1_hashes.tolist()).encode("utf-8")).hexdigest()[:16]
    suffix = f"_{fit_scope}" if fit_scope else ""
    return cache_dir / f"{artifact.dataset_name}_{digest}_{backbone_id}{suffix}.npy"


class ArtifactProvider(Protocol):
    """Protocol returning a clean DatasetArtifact with cached A/B (and C if IDN) embeddings."""

    def load(self, cell: Dict[str, Any], cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact: ...


class SyntheticProvider:
    """Deterministic overlapping-class synthetic provider (non-trivial benchmark fixture)."""

    def __init__(self, dataset_name: str, dataset_cfg: Dict[str, Any]) -> None:
        self.dataset_name = str(dataset_name)
        self.dataset_cfg = dict(dataset_cfg)
        self._base_cache: Optional[DatasetArtifact] = None
        self._knn_cache: Dict[str, Any] = {}

    def _extract_synthetic_embedding(
        self, role: str, labels: np.ndarray, n_classes: int, dim: int, sigma: float, data_seed: int
    ) -> np.ndarray:
        """Small deterministic stand-in for a backbone, patchable in cache tests."""
        role_id = {"A": 101, "B": 211, "C": 307}[role]
        rng = np.random.default_rng(np.random.SeedSequence([data_seed, role_id]))
        centres = rng.standard_normal((n_classes, dim)).astype(np.float32)
        if role == "B":
            centres += 0.35 * rng.standard_normal(centres.shape).astype(np.float32)
        centres = _normalise(centres)
        noise_scale = sigma * (1.1 if role == "B" else 1.0)
        if role == "C":
            noise_scale *= 1.35
        return _normalise(centres[labels] + noise_scale * rng.standard_normal((len(labels), dim)))

    def _load_or_extract_embedding(
        self,
        role: str,
        labels: np.ndarray,
        n_classes: int,
        dim: int,
        sigma: float,
        data_seed: int,
        cache_dir: Path,
        cache_stats: Optional[dict],
    ) -> np.ndarray:
        metadata = {
            "format_version": 1,
            "dataset": self.dataset_name,
            "data_seed": data_seed,
            "role": role,
            "n_samples": len(labels),
            "n_classes": n_classes,
            "dim": dim,
            "overlap_sigma": sigma,
        }
        key = hashlib.sha1(json.dumps(metadata, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        path = cache_dir / f"synthetic_{self.dataset_name}_{key}_{role}.npy"
        metadata_path = path.with_suffix(path.suffix + ".json")
        if path.exists():
            try:
                actual_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if actual_metadata != metadata:
                    raise ValueError("cache metadata mismatch")
                emb = np.load(path).astype(np.float32)
                if emb.shape != (len(labels), dim):
                    raise ValueError("cache shape mismatch")
                record_cache_access(cache_stats, f"synthetic_{role}", "hit")
                return emb
            except (OSError, ValueError) as exc:
                import logging

                logging.getLogger(__name__).warning("Ignoring invalid synthetic embedding cache %s: %s", path, exc)
        record_cache_access(cache_stats, f"synthetic_{role}", "miss")
        emb = self._extract_synthetic_embedding(role, labels, n_classes, dim, sigma, data_seed)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
        np.save(tmp_path, emb.astype(np.float32))
        os.replace(tmp_path, path)
        tmp_meta = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.tmp")
        tmp_meta.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, metadata_path)
        return emb

    def _build_base(self, cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact:
        data_seed = int(self.dataset_cfg.get("data_seed", 42))
        n_train = int(self.dataset_cfg.get("subsample_train") or 240)
        n_test = int(self.dataset_cfg.get("n_test", 80))
        n_classes = int(self.dataset_cfg.get("n_classes", 4))
        dim = int(self.dataset_cfg.get("dim", 24))
        sigma = float(self.dataset_cfg.get("overlap_sigma", 0.80))
        modality = str(self.dataset_cfg.get("modality", "text"))

        rng = np.random.default_rng(data_seed)
        n_total = n_train + n_test
        labels = np.arange(n_total, dtype=np.int64) % n_classes
        rng.shuffle(labels[:n_train])
        rng.shuffle(labels[n_train:])

        emb_a = self._load_or_extract_embedding("A", labels, n_classes, dim, sigma, data_seed, cache_dir, cache_stats)
        emb_b = self._load_or_extract_embedding("B", labels, n_classes, dim, sigma, data_seed, cache_dir, cache_stats)

        split = np.array(["train"] * n_train + ["test"] * n_test)
        class_names = [f"c{c}" for c in range(n_classes)]
        refs = [f"synthetic {class_names[int(y)]} sample {i}" for i, y in enumerate(labels)]
        hashes = np.array(
            [hashlib.sha1(f"{self.dataset_name}:{data_seed}:{i}:{r}".encode("utf-8")).hexdigest() for i, r in enumerate(refs)],
            dtype="<U40",
        )
        artifact = DatasetArtifact(
            dataset_name=self.dataset_name,
            modality="vision" if modality == "vision" else "text",
            sample_ids=np.arange(n_total, dtype=np.int64),
            split=split,
            raw_references=refs,
            sha1_hashes=hashes,
            class_names=class_names,
            given_labels=labels.copy(),
            true_labels=labels.copy(),
            is_noisy=np.zeros(n_train, dtype=bool),
            embeddings={"A": emb_a, "B": emb_b},
            knn_cache=self._knn_cache,
            meta={"data_seed": data_seed},
        )
        # Test-only perturbation used by the isolation regression test. Features,
        # training labels and all detector inputs remain byte-identical.
        if self.dataset_cfg.get("test_label_mutation") and artifact.n_test:
            test = artifact.test_mask
            artifact.true_labels[test] = (artifact.true_labels[test] + 1) % n_classes
            artifact.given_labels[test] = artifact.true_labels[test]
        artifact.validate("loaded")
        return artifact

    def load(self, cell: Dict[str, Any], cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact:
        if self._base_cache is None:
            self._base_cache = self._build_base(cache_dir, cache_stats)
        base = self._base_cache
        if cell.get("noise_type") == "idn" and "C" not in base.embeddings:
            data_seed = int(self.dataset_cfg.get("data_seed", 42))
            base.embeddings["C"] = self._load_or_extract_embedding(
                "C",
                base.given_labels,
                len(base.class_names),
                int(self.dataset_cfg.get("dim", 24)),
                float(self.dataset_cfg.get("overlap_sigma", 0.80)),
                data_seed,
                cache_dir,
                cache_stats,
            )
        roles = ("A", "B", "C") if cell.get("noise_type") == "idn" else ("A", "B")
        embeddings = {role: base.embeddings[role].copy() for role in roles}
        art = DatasetArtifact(
            dataset_name=base.dataset_name,
            modality=base.modality,
            sample_ids=base.sample_ids.copy(),
            split=base.split.copy(),
            raw_references=list(base.raw_references),
            sha1_hashes=base.sha1_hashes.copy(),
            class_names=list(base.class_names),
            given_labels=base.given_labels.copy(),
            true_labels=base.true_labels.copy() if base.true_labels is not None else None,
            is_noisy=base.is_noisy.copy() if base.is_noisy is not None else None,
            embeddings=embeddings,
            knn_cache=self._knn_cache,
            meta=copy.deepcopy(base.meta),
        )
        art.validate("loaded")
        return art


class AGNewsProvider:
    """Real AG News provider using fixed D1 data_seed and cached embeddings."""

    def __init__(self, dataset_cfg: Dict[str, Any]) -> None:
        self.dataset_cfg = dict(dataset_cfg)
        self._base_artifact: Optional[DatasetArtifact] = None
        self._knn_cache: Dict[str, Any] = {}

    def _get_base(self) -> DatasetArtifact:
        if self._base_artifact is None:
            from datadoctor.io.loaders import load_ag_news

            data_seed = int(self.dataset_cfg.get("data_seed", 42))
            subsample = self.dataset_cfg.get("subsample_train", 20000)
            self._base_artifact = load_ag_news(subsample_train=subsample, seed=data_seed)
            self._base_artifact.meta["data_seed"] = data_seed
        return self._base_artifact

    def load(self, cell: Dict[str, Any], cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact:
        from datadoctor.extractors.text import extract_text_embeddings

        base = self._get_base()
        roles = ("A", "B", "C") if cell.get("noise_type") == "idn" else ("A", "B")
        embeddings: Dict[str, np.ndarray] = {}
        for role in roles:
            backbone = str(self.dataset_cfg[f"backbone_{role}"])
            if backbone not in base.embeddings:
                if backbone == "tfidf_svd384":
                    base.embeddings[backbone] = extract_text_embeddings(
                        base.raw_references,
                        backbone,
                        cache_path=_content_cache_path(base, backbone, cache_dir, fit_scope="fit=train"),
                        fit_mask=base.train_mask,
                        model_revision=str(self.dataset_cfg.get(f"backbone_{role}_revision", "main")),
                        batch_size=int(self.dataset_cfg.get(f"backbone_{role}_batch_size", 256)),
                        cache_stats=cache_stats,
                    )
                else:
                    base.embeddings[backbone] = extract_text_embeddings(
                        base.raw_references,
                        backbone,
                        cache_path=_content_cache_path(base, backbone, cache_dir),
                        model_revision=str(self.dataset_cfg.get(f"backbone_{role}_revision", "main")),
                        batch_size=int(self.dataset_cfg.get(f"backbone_{role}_batch_size", 256)),
                        cache_stats=cache_stats,
                    )
            embeddings[role] = base.embeddings[backbone]

        art = DatasetArtifact(
            dataset_name=base.dataset_name,
            modality=base.modality,
            sample_ids=base.sample_ids.copy(),
            split=base.split.copy(),
            raw_references=list(base.raw_references),
            sha1_hashes=base.sha1_hashes.copy(),
            class_names=list(base.class_names),
            given_labels=base.given_labels.copy(),
            true_labels=base.true_labels.copy() if base.true_labels is not None else None,
            is_noisy=base.is_noisy.copy() if base.is_noisy is not None else None,
            embeddings=embeddings,
            knn_cache=self._knn_cache,
            meta=copy.deepcopy(base.meta),
        )
        art.validate("loaded")
        return art


class _CIFARBaseMixin:
    def __init__(self, dataset_cfg: Dict[str, Any], data_root: Path) -> None:
        self.dataset_cfg = dict(dataset_cfg)
        self.data_root = Path(data_root)
        self._images: Optional[np.ndarray] = None
        self._emb_cache: Dict[str, np.ndarray] = {}
        self._knn_cache: Dict[str, Any] = {}

    def _get_images(self) -> np.ndarray:
        if self._images is None:
            from torchvision.datasets import CIFAR10

            tr = CIFAR10(root=str(self.data_root), train=True, download=True).data
            te = CIFAR10(root=str(self.data_root), train=False, download=True).data
            self._images = np.concatenate((tr, te), axis=0)
        return self._images

    def _attach_vision_embeddings(
        self, art: DatasetArtifact, cache_dir: Path, need_c: bool, cache_stats: Optional[dict] = None
    ) -> None:
        from datadoctor.extractors.vision import extract_vision_embeddings

        roles = ("A", "B", "C") if need_c else ("A", "B")
        images: Optional[np.ndarray] = None
        for role in roles:
            backbone = str(self.dataset_cfg[f"backbone_{role}"])
            if backbone not in self._emb_cache:
                cpath = _content_cache_path(art, backbone, cache_dir)
                if images is None:
                    images = self._get_images()
                self._emb_cache[backbone] = extract_vision_embeddings(images, backbone, cache_path=cpath,
                    model_revision=str(self.dataset_cfg.get(f"backbone_{role}_revision", "main")), cache_stats=cache_stats)
            art.embeddings[role] = self._emb_cache[backbone]


class CIFAR10Provider(_CIFARBaseMixin):
    """Clean CIFAR-10 provider for synthetic noise sweeps."""

    def __init__(self, dataset_cfg: Dict[str, Any], data_root: Path = Path("data")) -> None:
        super().__init__(dataset_cfg, data_root)
        self._base: Optional[DatasetArtifact] = None

    def load(self, cell: Dict[str, Any], cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact:
        if self._base is None:
            from datadoctor.io.cifar10n import load_cifar10

            self._base = load_cifar10(root=self.data_root, label_type="clean")
            self._base.meta["data_seed"] = int(self.dataset_cfg.get("data_seed", 42))
        base = self._base
        art = DatasetArtifact(
            dataset_name=base.dataset_name,
            modality=base.modality,
            sample_ids=base.sample_ids.copy(),
            split=base.split.copy(),
            raw_references=list(base.raw_references),
            sha1_hashes=base.sha1_hashes.copy(),
            class_names=list(base.class_names),
            given_labels=base.given_labels.copy(),
            true_labels=base.true_labels.copy() if base.true_labels is not None else None,
            is_noisy=base.is_noisy.copy() if base.is_noisy is not None else None,
            knn_cache=self._knn_cache,
            meta=copy.deepcopy(base.meta),
        )
        # Share cache prefix with cifar10 so CIFAR-10 and CIFAR-10N reuse identical features.
        tmp_for_cache = DatasetArtifact(
            dataset_name="cifar10",
            modality=art.modality,
            sample_ids=art.sample_ids,
            split=art.split,
            raw_references=art.raw_references,
            sha1_hashes=art.sha1_hashes,
            class_names=art.class_names,
            given_labels=art.given_labels,
        )
        from datadoctor.extractors.vision import extract_vision_embeddings

        roles = ("A", "B", "C") if cell.get("noise_type") == "idn" else ("A", "B")
        images: Optional[np.ndarray] = None
        for role in roles:
            backbone = str(self.dataset_cfg[f"backbone_{role}"])
            if backbone not in self._emb_cache:
                cpath = _content_cache_path(tmp_for_cache, backbone, cache_dir)
                if images is None:
                    images = self._get_images()
                self._emb_cache[backbone] = extract_vision_embeddings(images, backbone, cache_path=cpath,
                    model_revision=str(self.dataset_cfg.get(f"backbone_{role}_revision", "main")), cache_stats=cache_stats)
            art.embeddings[role] = self._emb_cache[backbone]
        art.validate("loaded")
        return art


class CIFAR10NProvider(_CIFARBaseMixin):
    """Real human-crowd noise provider for CIFAR-10N label sets."""

    def load(self, cell: Dict[str, Any], cache_dir: Path, cache_stats: Optional[dict] = None) -> DatasetArtifact:
        from datadoctor.io.cifar10n import load_cifar10
        from datadoctor.extractors.vision import extract_vision_embeddings

        label_type = str(cell.get("label_type", "aggre_label"))
        art = load_cifar10(root=self.data_root, label_type=label_type)
        art.meta["data_seed"] = int(self.dataset_cfg.get("data_seed", 42))
        art.knn_cache = self._knn_cache
        tmp_for_cache = DatasetArtifact(
            dataset_name="cifar10",
            modality=art.modality,
            sample_ids=art.sample_ids,
            split=art.split,
            raw_references=art.raw_references,
            sha1_hashes=art.sha1_hashes,
            class_names=art.class_names,
            given_labels=art.given_labels,
        )
        images: Optional[np.ndarray] = None
        for role in ("A", "B"):
            backbone = str(self.dataset_cfg[f"backbone_{role}"])
            if backbone not in self._emb_cache:
                cpath = _content_cache_path(tmp_for_cache, backbone, cache_dir)
                if images is None:
                    images = self._get_images()
                self._emb_cache[backbone] = extract_vision_embeddings(images, backbone, cache_path=cpath,
                    model_revision=str(self.dataset_cfg.get(f"backbone_{role}_revision", "main")), cache_stats=cache_stats)
            art.embeddings[role] = self._emb_cache[backbone]
        art.validate("loaded")
        return art


def make_provider(
    dataset_name: str,
    config: Dict[str, Any],
    *,
    provider_override: Optional[str] = None,
    data_root: Path = Path("data"),
) -> ArtifactProvider:
    """Instantiate the appropriate ArtifactProvider for ``dataset_name``."""
    ds_key = "cifar10" if dataset_name == "cifar10n" else dataset_name
    dataset_cfg = config["datasets"][ds_key]
    if provider_override == "synthetic" or dataset_name.startswith("smoke"):
        return SyntheticProvider(dataset_name, dataset_cfg)
    if dataset_name == "ag_news":
        return AGNewsProvider(dataset_cfg)
    if dataset_name == "cifar10":
        return CIFAR10Provider(dataset_cfg, data_root=data_root)
    if dataset_name == "cifar10n":
        return CIFAR10NProvider(dataset_cfg, data_root=data_root)
    raise ValueError(f"Unsupported dataset provider for {dataset_name!r}.")
