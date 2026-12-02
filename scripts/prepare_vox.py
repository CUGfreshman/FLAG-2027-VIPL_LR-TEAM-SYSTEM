"""Restore the exact frozen Vox selection using public utterance keys.

This command does not reselect identities/utterances. The default omits
the all-zero-audio row (union_index=104443). Use --keep-zero-audio to
restore the selection used for the released FaceNet-WeSpeaker parameters.
"""
from pathlib import Path
import argparse,csv,gzip,json

from data_roots import DEFAULT_ROOTS, REPOSITORY, configured_root, read_roots
from pipeline_paths import VOX_ROWS, require_new_default_outputs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mp4-root', type=Path, help='Override the VoxCeleb2 MP4 root')
    p.add_argument('--roots', type=Path, default=DEFAULT_ROOTS,
        help='JSON dataset roots (default: configs/data_roots.example.json)')
    p.add_argument('--selection', type=Path, default=REPOSITORY/'data_lists/vox_selected.csv.gz',
        help='Frozen selection manifest (default: data_lists/vox_selected.csv.gz in the repository)')
    p.add_argument('--excluded-identities',type=Path,
        help='Optional owner-provided exclusion CSV for an alternative selection')
    p.add_argument('--split', choices=['train', 'held', 'all'], default='train',
        help='Selection split (default: train)')
    zero_audio = p.add_mutually_exclusive_group()
    zero_audio.add_argument('--keep-zero-audio', action='store_true',
        help='Keep union_index=104443 for the released FaceNet-WeSpeaker fitting recipe')
    zero_audio.add_argument('--drop-zero-audio', action='store_true',
        help='Compatibility alias for the default: omit the all-zero-audio row')
    p.add_argument('--output', type=Path, help=f'New selected Vox CSV (default: {VOX_ROWS})')
    p.add_argument('--check-exists',action='store_true')
    args = p.parse_args()
    if args.output is None:
        args.output = Path(VOX_ROWS)
        require_new_default_outputs(p, args.output, args.output.with_suffix('.json'))
    mp4_root = args.mp4_root
    if mp4_root is None:
        mp4_root = configured_root(read_roots(args.roots), 'vox')
    open_selection = gzip.open if args.selection.suffix == '.gz' else open
    with open_selection(args.selection,'rt',encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    excluded=set()
    if args.excluded_identities:
        with args.excluded_identities.open(encoding='utf-8-sig',newline='') as stream:
            excluded={r['identity'] for r in csv.DictReader(stream)}
    output=[];dropped=[]
    for row in rows:
        held=row['split']=='held'
        if args.split=='train' and held:continue
        if args.split=='held' and not held:continue
        if row['identity'] in excluded or row['lid_status']!='ok' or row['top1_language'] in {'bn','as'}:
            raise ValueError('Frozen selected row violates its original filtering rules')
        if not args.keep_zero_audio and row.get('audio_all_zero', '').lower() == 'true':
            dropped.append(row['union_index']);continue
        key=Path(row['canonical_key'])
        if key.is_absolute() or '..' in key.parts:
            raise ValueError('Vox canonical key must be relative to the media root')
        path=mp4_root/key
        if args.check_exists and not path.is_file():raise FileNotFoundError(path)
        output.append({'trial_id':row['union_index'],'subset':'vox_held' if held else 'vox_train',
            'face_path':str(path),'audio_path':str(path),'identity':row['identity'],
            'gender':row['gender'],'source':'vox','language':row['top1_language'],
            'canonical_key':row['canonical_key'],'union_index':row['union_index']})
    if not output:raise ValueError('No rows for the requested Vox selection')
    if args.output.exists():raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    info={'rows':len(output),'identities':len({r['identity'] for r in output}),'split':args.split,
          'dropped_zero_audio_union_indices':dropped,'selection_resampled':False}
    args.output.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info))

if __name__=='__main__':main()
