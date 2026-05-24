"""Registry of dataset loaders exposed to Streamlit and run_experiment.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from src.ingest.base import IngestItem
from src.ingest.fakenewsnet_ingest import load_fakenewsnet
from src.ingest.fever_ingest import load_fever
from src.ingest.liar_ingest import load_liar
from src.ingest.multilang_ingest import load_multilang


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata needed to present and load one supported dataset."""

    key: str
    label: str
    splits: List[str]


_DATASETS: Dict[str, DatasetSpec] = {
    "liar": DatasetSpec(key="liar", label="LIAR (claims)", splits=["train", "valid", "test"]),
    "fever": DatasetSpec(key="fever", label="FEVER (claims+evidence)", splits=["train", "dev"]),
    "fakenewsnet_politifact": DatasetSpec(
        key="fakenewsnet_politifact",
        label="FakeNewsNet PolitiFact (news)",
        splits=["real", "fake"],
    ),
    "fakenewsnet_gossipcop": DatasetSpec(
        key="fakenewsnet_gossipcop",
        label="FakeNewsNet GossipCop (news)",
        splits=["real", "fake"],
    ),
    "multilang_test": DatasetSpec(
        key="multilang_test",
        label="Multilang Test (ES/CA/FR/DE/IT/PT)",
        splits=["test"],
    ),
}


def list_dataset_keys() -> List[str]:
    """Return available dataset keys in UI/display order."""
    return list(_DATASETS.keys())


def get_dataset_spec(key: str) -> DatasetSpec:
    """Return metadata for a dataset key."""
    if key not in _DATASETS:
        raise ValueError(f"Unknown dataset: {key}")
    return _DATASETS[key]


def load_dataset_items(
    base_dir: Path,
    key: str,
    split: str,
    max_items: int = 200,
) -> List[IngestItem]:
    """Dispatch to the correct dataset-specific loader."""
    if key == "liar":
        return load_liar(base_dir, split=split, max_items=max_items)
    if key == "fever":
        return load_fever(base_dir, split=split, max_items=max_items)
    if key == "fakenewsnet_politifact":
        return load_fakenewsnet(base_dir, dataset="politifact", split=split, max_items=max_items)
    if key == "fakenewsnet_gossipcop":
        return load_fakenewsnet(base_dir, dataset="gossipcop", split=split, max_items=max_items)
    if key == "multilang_test":
        return load_multilang(base_dir, split=split, max_items=max_items)
    raise ValueError(f"Unknown dataset: {key}")
