"""A small immutable contract keeps stage outputs explicit."""
from dataclasses import dataclass
from pathlib import Path
@dataclass(frozen=True)
class Release:
    model_path: Path
    metadata_path: Path
    model_version: str
