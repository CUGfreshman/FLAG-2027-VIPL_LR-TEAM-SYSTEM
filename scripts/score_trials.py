#!/usr/bin/env python3
"""Score trial-aligned encoder features with the released system."""
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flag2027.submission import read_trials, write_submission, BRANCH_NAMES
from pipeline_paths import SCORES, features_for_manifest, require_default_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', help='trial_id,subset,face_path,audio_path CSV (required)')
    parser.add_argument('--features', help='NPZ emitted by extract_features.py (default: features/<manifest stem>.npz)')
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/system.json'),
        help='System configuration (default: configs/system.json in the repository)')
    parser.add_argument('--output', default=SCORES, help=f'New official-format ZIP; never overwrite (default: {SCORES})')
    parser.add_argument('--device', default='cpu', help='Scoring device (default: cpu)')
    parser.add_argument('--components', help='optional new per-branch distance CSV')
    args = parser.parse_args()
    if args.manifest is None:
        parser.error('--manifest is required. Provide the same trial CSV used by scripts/extract_features.py.')
    rows = read_trials(args.manifest)
    if Path(args.output).exists() or (args.components and Path(args.components).exists()):
        raise FileExistsError('requested output already exists')
    if args.features is None:
        args.features = str(features_for_manifest(args.manifest))
        require_default_input(parser, args.features, f'scripts/extract_features.py --manifest {args.manifest}')
    from flag2027.inference import score_features
    with np.load(args.features, allow_pickle=False) as archive:
        if 'trial_id' not in archive or 'subset' not in archive:
            raise ValueError('feature archive requires explicit trial_id and subset arrays')
        expected = [(row['subset'], row['trial_id']) for row in rows]
        actual = list(zip(archive['subset'].astype(str), archive['trial_id'].astype(str)))
        if actual != expected:
            raise ValueError('feature rows do not match the trial manifest; positional guessing is forbidden')
        for key in ('face_path', 'audio_path'):
            if key in archive and archive[key].astype(str).tolist() != [row[key] for row in rows]:
                raise ValueError('feature media keys do not match the trial manifest: ' + key)
        distances, components = score_features(archive, rows, args.config, device=args.device)
    receipt = write_submission(rows, distances, args.output)
    if args.components:
        with Path(args.components).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['subset', 'trial_id', *BRANCH_NAMES, 'distance'])
            writer.writeheader()
            for row, part, value in zip(rows, components, distances):
                writer.writerow({'subset': row['subset'], 'trial_id': row['trial_id'],
                    **{name: format(float(d), '.17g') for name, d in zip(BRANCH_NAMES, part)},
                    'distance': format(float(value), '.17g')})
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
