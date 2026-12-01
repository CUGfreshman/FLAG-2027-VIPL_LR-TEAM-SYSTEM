import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPTS = ('data_roots.py', 'build_media_manifest.py', 'prepare_vox.py')
ROOTS = {
    'v1': 'data/MAV-Celeb',
    'v2': 'data/MAV-Celeb',
    'v4': 'data/MAV-Celeb/V4',
    'vox': 'data/VoxCeleb2/dev/mp4',
}


class DataRootsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='flag-data-roots-')
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name) / 'repo'
        self.caller = Path(temp.name) / 'caller'
        self.caller.mkdir()
        (self.repo / 'scripts').mkdir(parents=True)
        for script in SCRIPTS:
            shutil.copy2(REPOSITORY / 'scripts' / script, self.repo / 'scripts')
        roots = self.repo / 'configs/data_roots.example.json'
        roots.parent.mkdir()
        shutil.copy2(REPOSITORY / 'configs/data_roots.example.json', roots)
        self.assertEqual(json.loads(roots.read_text(encoding='utf-8')), ROOTS)

        media_rows = []
        for i, source in enumerate(('v1', 'v2', 'v4')):
            prefix = '' if source == 'v4' else f'{source}/'
            face, voice = f'{prefix}faces/{i}.jpg', f'{prefix}voices/{i}.wav'
            for key in (face, voice):
                path = self.repo / ROOTS[source] / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            media_rows.append(dict(row_index=i, source=source, face_path=face, voice_path=voice))
        self.csv(self.caller / 'training.csv', media_rows)
        vox_rows = []
        for i in range(3):
            key = f'id{i}/video/clip.mp4'
            path = self.repo / ROOTS['vox'] / key
            path.parent.mkdir(parents=True)
            path.touch()
            vox_rows.append(dict(split='train', identity=f'id{i}', gender='f', lid_status='ok',
                                 top1_language='en', canonical_key=key, union_index=i))
        default_selection = self.repo / 'data_lists/vox_selected.csv.gz'
        default_selection.parent.mkdir()
        import gzip
        with gzip.open(default_selection, 'wt', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=vox_rows[0])
            writer.writeheader()
            writer.writerows(vox_rows)
        absolute = {key: str(self.repo / path) for key, path in ROOTS.items()}
        (self.caller / 'roots.json').write_text(json.dumps(absolute), encoding='utf-8')

    @staticmethod
    def csv(path, rows):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def run_builder(self, name, *args):
        result = subprocess.run(
            [sys.executable, '-B', str(self.repo / 'scripts' / name), *map(str, args)],
            cwd=self.caller, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)['rows'], 3)

    def test_media_default_and_explicit_roots_match(self):
        name = 'build_media_manifest.py'
        self.run_builder(name, '--rows', 'training.csv', '--output', 'default.csv')
        self.run_builder(name, '--rows', 'training.csv', '--roots', 'roots.json', '--output', 'explicit.csv')
        self.assertEqual((self.caller / 'default.csv').read_bytes(),
                         (self.caller / 'explicit.csv').read_bytes())

    def test_vox_default_and_explicit_roots_match(self):
        name = 'prepare_vox.py'
        self.run_builder(name, '--check-exists', '--output', 'default.csv')
        self.run_builder(name, '--check-exists', '--roots', 'roots.json', '--output', 'config.csv')
        self.run_builder(name, '--check-exists', '--mp4-root', self.repo / ROOTS['vox'],
                         '--output', 'explicit.csv')
        expected = (self.caller / 'default.csv').read_bytes()
        for output in ('config.csv', 'explicit.csv'):
            self.assertEqual((self.caller / output).read_bytes(), expected)

    def test_vox_explicit_relative_root_is_caller_relative(self):
        path = self.caller / 'vox'
        shutil.copytree(self.repo / ROOTS['vox'], path)
        self.run_builder('prepare_vox.py', '--mp4-root', 'vox', '--check-exists', '--output', 'vox.csv')
        with (self.caller / 'vox.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(Path(rows[0]['face_path']), Path('vox/id0/video/clip.mp4'))


if __name__ == '__main__':
    unittest.main()
