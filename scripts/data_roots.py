"""Resolve configured dataset roots for the manifest builders."""
import json
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = REPOSITORY / 'configs/data_roots.example.json'


def configured_root(roots, source):
    if source not in roots:
        raise ValueError(f'Dataset root not supplied for source {source}')
    path = Path(roots[source]).expanduser()
    return path if path.is_absolute() else REPOSITORY / path


def read_roots(path):
    return json.loads(path.read_text(encoding='utf-8'))
