#!/usr/bin/env python3
"""Fit one or all fixed CCA192/ridge10/sqrt heads using training-only identity means."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from flag2027.cca.data import english_deployment, identity_prototypes, separate_domain_prototypes
from flag2027.cca.fitting import fit_complete
from flag2027.cca.runtime import BRANCH_VIEWS
from pipeline_paths import (
    CCA_OUTPUT_DIR, ENGLISH_FEATURES, ENGLISH_ROWS, VOX_FEATURES, VOX_ROWS,
    require_default_input,
)


def default_output(branch):
    return Path(CCA_OUTPUT_DIR) / f'{branch}.npz'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--branch', choices=(*BRANCH_VIEWS, 'all'),
        help='CCA branch, or all to fit the five branches in the order listed')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--prototypes', type=Path,
        help='NPZ: face_prototypes, voice_prototypes, identities, identity_weights; no prototype L2')
    selection.add_argument('--fit-features', type=Path, help='Selected Vox+English training feature NPZ')
    selection.add_argument('--vox-features', type=Path,
        help=f'Vox feature NPZ (default without a source option: {VOX_FEATURES}); '
             'its prototypes are formed separately from English to avoid a mixed media array')
    parser.add_argument('--fit-rows', type=Path,
        help='Required with --fit-features; aligned CSV also has domain=vox/competition, split=train')
    parser.add_argument('--vox-rows', type=Path,
        help=f'Vox rows aligned to --vox-features (default without a source option: {VOX_ROWS})')
    parser.add_argument('--training-features', type=Path,
        help=f'Strict-English198 feature NPZ (default: {ENGLISH_FEATURES})')
    parser.add_argument('--training-rows', type=Path,
        help=f'CSV aligned to features: identity, gender, language, face_path, voice_path; split=train '
             f'(default: {ENGLISH_ROWS})')
    parser.add_argument('--output', type=Path,
        help=f'New model NPZ (default: {CCA_OUTPUT_DIR}/<branch>.npz)')
    args = parser.parse_args()
    if args.branch is None:
        parser.error('choose --branch <name> or --branch all; see --help for available branches')
    if args.branch == 'all' and args.output is not None:
        parser.error('--branch all cannot be combined with --output')

    branches = tuple(BRANCH_VIEWS) if args.branch == 'all' else (args.branch,)
    outputs = [default_output(branch) for branch in branches] if args.output is None else [args.output]
    if args.output is None:
        existing = [path for output in outputs
                    for path in (output, output.with_suffix('.fit.json')) if path.exists()]
        if existing:
            parser.error('requested output already exists: ' + ', '.join(map(str, existing)))
    elif args.output.exists():
        raise FileExistsError(args.output)

    if args.prototypes is None and args.fit_features is None and args.vox_features is None:
        args.vox_features = Path(VOX_FEATURES)
        if args.vox_rows is None:
            args.vox_rows = Path(VOX_ROWS)
            require_default_input(parser, args.vox_rows, 'scripts/prepare_vox.py --check-exists')
        require_default_input(parser, args.vox_features,
                              f'scripts/extract_features.py --manifest {args.vox_rows} '
                              f'--encoders cca --output {args.vox_features}')
    if args.training_rows is None:
        args.training_rows = Path(ENGLISH_ROWS)
        require_default_input(parser, args.training_rows, 'scripts/build_media_manifest.py')
    if args.training_features is None:
        args.training_features = Path(ENGLISH_FEATURES)
        require_default_input(parser, args.training_features,
                              f'scripts/extract_features.py --manifest {args.training_rows} '
                              f'--output {args.training_features}')

    for branch, output in zip(branches, outputs):
        fit_branch(parser, args, branch, output)


def fit_branch(parser, args, branch, output):
    if args.prototypes:
        with np.load(args.prototypes, allow_pickle=False) as data:
            prototypes = {key: data[key] for key in data.files}
    elif args.vox_features:
        if not args.vox_rows:
            parser.error('--vox-features requires --vox-rows')
        prototypes = separate_domain_prototypes(args.vox_features, args.vox_rows,
            args.training_features, args.training_rows, branch)
    else:
        if not args.fit_rows:
            parser.error('--fit-features requires --fit-rows')
        prototypes = identity_prototypes(args.fit_features, args.fit_rows, branch)
    weights = np.asarray(prototypes['identity_weights'], np.float64)
    if len(weights) != 6058 or np.sum(weights == 1) != 5860 or np.sum(weights == 10) != 198:
        raise ValueError('production pool requires 5860 Vox identities x1 and 198 English identities x10')
    train, identities, genders = english_deployment(args.training_features, args.training_rows, branch)
    model, rounds, diagnostics = fit_complete(prototypes['face_prototypes'], prototypes['voice_prototypes'], weights,
        train['face'], train['voice'], identities['face'], identities['voice'], genders,
        identities=prototypes['identities'], rank=192, ridge=10.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez_compressed(stream, **model)
    audit = {'branch': branch, 'rank': 192, 'ridge': 10, 'spectrum': 'sqrt',
             'prototype_identities': 6058, 'deployment_identities': len(genders),
             'fit_inputs': {'prototypes': str(args.prototypes) if args.prototypes else None,
                            'fit_features': str(args.fit_features) if args.fit_features else None,
                            'fit_rows': str(args.fit_rows) if args.fit_rows else None,
                            'vox_features': str(args.vox_features) if args.vox_features else None,
                            'vox_rows': str(args.vox_rows) if args.vox_rows else None,
                            'training_features': str(args.training_features),
                            'training_rows': str(args.training_rows)},
             'rounds': rounds, 'diagnostics': diagnostics,
             'parameters_estimated_from': 'training data only; no evaluation media or scores'}
    output.with_suffix('.fit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'COMPLETE', 'output': str(output), 'branch': branch}))


if __name__ == '__main__':
    main()
