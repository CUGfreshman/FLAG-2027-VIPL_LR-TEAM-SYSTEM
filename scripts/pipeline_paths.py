"""Working-directory-relative paths shared by the README pipeline."""
from pathlib import Path


TRAINING_MANIFEST = 'data_lists/mavceleb_english_training_rows.csv'
ENGLISH_ROWS = 'data/english198.csv'
ENGLISH_FEATURES = 'features/english198.npz'
VOX_ROWS = 'data/vox.csv'
VOX_FEATURES = 'features/vox.npz'
PREPARED_HEAD = 'features/embedding_head_english198'
HEAD_OUTPUT = 'outputs/embedding_head'
HEAD_CHECKPOINT = f'{HEAD_OUTPUT}/epoch0300.pth'
TRAINING_PROJECTIONS = 'features/embedding_head_training_embeddings.npz'
HEAD_INLP = f'{HEAD_OUTPUT}/inlp198.npz'
CCA_OUTPUT_DIR = 'outputs/cca'
SCORES = 'outputs/scores.zip'


def features_for_manifest(manifest):
    return Path('features') / f'{Path(manifest).stem}.npz'


def require_default_input(parser, path, producer):
    if not Path(path).exists():
        parser.error(f'Missing {path}; run {producer} first')


def require_new_default_outputs(parser, *paths):
    for path in paths:
        if Path(path).exists():
            parser.error(f'Output already exists: {path}')
