import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_vox.py'


class PrepareVoxRecipeTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix='flag-vox-recipe-')
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.selection = self.root / 'selection.csv'
        rows = [
            {
                'split': 'train', 'identity': 'id0', 'gender': 'f',
                'lid_status': 'ok', 'top1_language': 'en',
                'canonical_key': f'id0/video/{index}.mp4', 'union_index': index,
                'audio_all_zero': 'true' if index == 104443 else 'false',
            }
            for index in (104441, 104442, 104443, 104444, 104445)
        ]
        with self.selection.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def prepare(self, name, *options):
        return subprocess.run(
            [sys.executable, '-B', str(SCRIPT), '--selection', str(self.selection),
             '--mp4-root', str(self.root / 'mp4'), '--output', str(self.root / name), *options],
            capture_output=True, text=True, timeout=15,
        )

    def result(self, name, *options):
        process = self.prepare(name, *options)
        self.assertEqual(process.returncode, 0, process.stderr)
        with (self.root / name).open(encoding='utf-8', newline='') as stream:
            indices = [row['union_index'] for row in csv.DictReader(stream)]
        return json.loads(process.stdout), indices

    def test_default_skips_the_all_zero_audio_row(self):
        result, indices = self.result('default.csv')
        self.assertEqual(result['rows'], 4)
        self.assertEqual(result['dropped_zero_audio_union_indices'], ['104443'])
        self.assertEqual(indices, ['104441', '104442', '104444', '104445'])

    def test_keep_zero_audio_reproduces_the_released_selection(self):
        result, indices = self.result('keep.csv', '--keep-zero-audio')
        self.assertEqual(result['rows'], 5)
        self.assertEqual(result['dropped_zero_audio_union_indices'], [])
        self.assertEqual(indices[2], '104443')

    def test_legacy_drop_flag_matches_default(self):
        default, _ = self.result('default.csv')
        legacy, _ = self.result('legacy.csv', '--drop-zero-audio')
        self.assertEqual(default, legacy)
        self.assertEqual((self.root / 'default.csv').read_bytes(),
                         (self.root / 'legacy.csv').read_bytes())

    def test_zero_audio_options_cannot_be_combined(self):
        process = self.prepare('conflict.csv', '--drop-zero-audio', '--keep-zero-audio')
        self.assertEqual(process.returncode, 2)
        self.assertIn('not allowed with argument', process.stderr)
        self.assertFalse((self.root / 'conflict.csv').exists())
