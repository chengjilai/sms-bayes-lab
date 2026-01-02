from __future__ import annotations

import io
import random
import urllib.request
from urllib.error import URLError
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .constants import DATASET_FALLBACK_ZIP_URLS, DATASET_ZIP_URL, RAW_FILENAME


@dataclass(frozen=True)
class LabeledText:
    label: str  # "spam" or "ham"
    text: str


def ensure_dataset(data_dir: Path, url: str = DATASET_ZIP_URL) -> Path:
    """Ensure the dataset exists locally.

    Returns the path to the raw data file (tab-separated: label\ttext).
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / RAW_FILENAME
    if raw_path.exists():
        return raw_path

    zip_bytes = _download_with_fallbacks([url, *DATASET_FALLBACK_ZIP_URLS])
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        try:
            member = zf.open(RAW_FILENAME)
        except KeyError as exc:
            raise RuntimeError(
                f"Zip file did not contain expected member {RAW_FILENAME!r}"
            ) from exc
        raw_path.write_bytes(member.read())

    return raw_path


def _download_with_fallbacks(urls: list[str]) -> bytes:
    last_exc: Exception | None = None
    seen: set[str] = set()
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        try:
            return _download_bytes(u)
        except (URLError, TimeoutError) as exc:
            last_exc = exc
            continue
    raise RuntimeError("Failed to download dataset from all candidate URLs") from last_exc


def load_dataset(raw_path: Path) -> list[LabeledText]:
    rows: list[LabeledText] = []
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        # Format: label\ttext
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        label, text = parts[0].strip(), parts[1].strip()
        if label not in {"spam", "ham"}:
            continue
        rows.append(LabeledText(label=label, text=text))
    if not rows:
        raise RuntimeError(f"No usable rows found in {raw_path}")
    return rows


def train_test_split(
    items: list[LabeledText], *, test_ratio: float, seed: int
) -> tuple[list[LabeledText], list[LabeledText]]:
    if not (0.0 < test_ratio < 1.0):
        raise ValueError("test_ratio must be in (0, 1)")
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)
    cut = int(round(len(items) * (1.0 - test_ratio)))
    train_idx, test_idx = indices[:cut], indices[cut:]
    train = [items[i] for i in train_idx]
    test = [items[i] for i in test_idx]
    return train, test


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "sms-bayes-lab/0.1 (+https://example.invalid)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()
