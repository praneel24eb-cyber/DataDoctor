"""Dataset hygiene scanners: exact duplicates, near-duplicates, leakage, and conflicts."""
from datadoctor.hygiene.scanner import NearDupCalibration, scan_dataset_hygiene, calibrate_neardup_threshold
from datadoctor.hygiene.synthetic_dups import make_text_near_duplicates, split_duplicate_pairs

__all__ = [
    "NearDupCalibration",
    "scan_dataset_hygiene",
    "calibrate_neardup_threshold",
    "make_text_near_duplicates",
    "split_duplicate_pairs",
]

