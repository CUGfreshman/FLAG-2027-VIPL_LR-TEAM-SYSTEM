#!/usr/bin/env python3
"""Resolve released training media keys beneath caller-supplied dataset roots."""
from pathlib import Path
import argparse
import csv
import gzip
import json

from data_roots import DEFAULT_ROOTS, configured_root, read_roots
from pipeline_paths import ENGLISH_ROWS, TRAINING_MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=Path, help=f'Training row CSV (default: {TRAINING_MANIFEST})')
    parser.add_argument('--roots', type=Path, default=DEFAULT_ROOTS,
        help='JSON dataset roots (default: configs/data_roots.example.json)')
    parser.add_argument('--output', type=Path, default=ENGLISH_ROWS,
        help=f'New resolved media CSV (default: {ENGLISH_ROWS})')
    parser.add_argument('--subset', default='training', help='Output subset label (default: training)')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    default_rows = args.rows is None
    if default_rows:
        args.rows = Path(TRAINING_MANIFEST)
        if not args.rows.exists():
            parser.error(f'Missing {args.rows}. Run from the repository root or supply --rows.')
    roots = read_roots(args.roots)
    open_rows = gzip.open if args.rows.suffix == '.gz' else open
    with open_rows(args.rows, 'rt', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('empty training row manifest')
    result = []
    for index, row in enumerate(rows):
        source = row.get('source', 'vox')
        base = configured_root(roots, source)
        face = row.get('face_path') or row.get('canonical_key') or row.get('utterance_key')
        voice = row.get('voice_path') or row.get('audio_path') or face
        if not face or not voice:
            raise ValueError('row has no explicit media path/key')
        paths = []
        for key in (face, voice):
            p = Path(key)
            if '..' in p.parts:
                raise ValueError('media key contains parent traversal')
            p = p if p.is_absolute() else base / p
            if not p.is_file():
                if default_rows:
                    parser.error(f'Missing {p}. Place the training media under the configured dataset roots '
                                 'or set --roots to the matching roots JSON.')
                raise FileNotFoundError(p)
            paths.append(p.as_posix())
        result.append({**row, 'trial_id': str(row.get('row_index', index)), 'subset': args.subset,
                       'face_path': paths[0], 'voice_path': paths[1], 'audio_path': paths[1]})
    fields = list(dict.fromkeys(['trial_id', 'subset', *rows[0].keys(), 'face_path', 'voice_path', 'audio_path']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(result)
    print(json.dumps({'rows': len(result), 'output': str(args.output), 'media_exist': True}))


if __name__ == '__main__':
    main()
