"""Dataset fingerprints: canonical serialization + SHA-256."""

from __future__ import annotations

from collections.abc import Iterable

from eval_engine.core.types import EvaluationSample, canonical_json, sha256_hex

FINGERPRINT_VERSION = "evalbench-dataset-v1"


def sample_hash(sample: EvaluationSample) -> str:
    return sample.content_hash()


def dataset_fingerprint(samples: Iterable[EvaluationSample]) -> str:
    """Order-independent fingerprint of a dataset's content.

    Samples are canonically serialized (sorted keys, NFC unicode, no whitespace), hashed individually and
    the per-sample hashes are sorted by sample id before the final digest. Split assignment is excluded so
    re-splitting does not change the identity of the data.
    """
    rows = sorted((s.id, sample_hash(s)) for s in samples)
    return sha256_hex(canonical_json({"v": FINGERPRINT_VERSION, "samples": rows}))
