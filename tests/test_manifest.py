import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from eurosat.config import BASE_CLASSES, CLASSES, Config
from eurosat.preprocessing.manifest import select_episodes, validate_manifest


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).resolve().parents[1] / 'splits_manifest.json'
        cls.manifest = json.loads(cls.path.read_text(encoding='utf-8'))
        records = []
        for label, name in enumerate(CLASSES):
            section = cls.manifest['base'] if name in BASE_CLASSES else cls.manifest['novel']
            for pool in section.values():
                for filename in pool[name]:
                    path = f'{name}/{filename}'
                    records.append({'path': path, 'label': label, 'pixels_sha256': path})
        cls.source = SimpleNamespace(root=Path('.'), records=records, source_id='fixture',
                                     archive_sha256='fixture-archive', integrity={}, inventory=[])
        cls.validated = validate_manifest(cls.path, cls.source)

    def test_selected_indices_preserve_committed_episode_filenames(self):
        for mode in ['smoke', 'full']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                config = Config.for_mode(mode, trials=2, shots=[5, 10])
                data = select_episodes(self.source, self.validated, config, folder)
                for phase in ['dev', 'test']:
                    referenced = set()
                    for shot, episodes in data.episodes[phase].items():
                        committed = self.manifest['episodes'][phase][f'{shot}shot']
                        for index, episode in enumerate(episodes):
                            for role in ['support', 'query']:
                                expected = [f'{name}/{filename}' for name in self.manifest['meta']['novel_classes']
                                            for filename in committed[index][name][role]]
                                actual = [data.records[item]['path'] for item in episode[role]]
                                self.assertEqual(expected, actual)
                                referenced.update(episode[role])
                    self.assertEqual(data.split[phase], sorted(referenced))
                self.assertFalse(set(data.split['dev']) & set(data.split['test']))


if __name__ == '__main__':
    unittest.main()
