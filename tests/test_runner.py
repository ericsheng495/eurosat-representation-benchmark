import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from eurosat.cache import key, write_json
from eurosat.config import Config
from eurosat.experiments import Results, runner
from eurosat.experiments.costs import (classifier_totals, measurement_context, measurement_source,
                                       record_embedding_measurement, reference_embedding_measurement)
from eurosat.preprocessing.manifest import selection_id
from eurosat.reporting.tables import t2_models


class RunnerTests(unittest.TestCase):
    def make_data(self, root, config):
        records = []
        for index in range(16):
            label = [2, 5, 6, 8][index % 8 // 2]
            name = f'{index}.png'
            Image.new('RGB', (8, 8), (label * 20, index * 10, 30)).save(root / name)
            records.append({'path': name, 'label': label, 'pixels_sha256': f'pixels-{index}'})
        episodes = {}
        for phase, offset in [('dev', 0), ('test', 8)]:
            episodes[phase] = {'1': [{'support': list(range(offset, offset + 8, 2)),
                                      'query': list(range(offset + 1, offset + 8, 2))} for _ in range(2)]}
        return SimpleNamespace(root=root, records=records, episodes=episodes,
                               dataset_id='tiny-images', selection_id=selection_id(config),
                               split={'dev': list(range(8)), 'test': list(range(8, 16))}, provenance={})

    def test_resume_reuses_results_and_preserves_total_classifier_cost(self):
        config = Config(models=['resnet18'], baselines=['pretrained'], tracks=[1], shots=[1],
                        view_sweep=False, workers=0, jobs=1, classifier_cs=[0.1, 1.0])
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = self.make_data(root, config)
            network = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512)).eval()
            with patch.object(runner, 'load_backbone', return_value=network) as load:
                first = runner.run(config, root, data, device=torch.device('cpu'))
                first_meta = json.loads(Path(first['results_path']).read_text(encoding='utf-8'))
                second = runner.run(config, root, data, device=torch.device('cpu'))
                second_meta = json.loads(Path(second['results_path']).read_text(encoding='utf-8'))
            self.assertEqual(load.call_count, 1)
            self.assertEqual(first_meta['groups'], second_meta['groups'])
            self.assertEqual(first_meta['costs'][0]['fits'], second_meta['costs'][0]['fits'])
            self.assertGreater(first_meta['costs'][0]['fits'], 0)
            self.assertEqual(second_meta['costs'][0]['embedding_this_execution']['computed_images'], 0)
            self.assertEqual(second_meta['costs'][0]['embedding_reference_source'], 'earlier execution')
            self.assertEqual(first_meta['model_info']['resnet18']['parameters'], 2048)

    def small_config(self):
        return Config(models=['resnet18'], baselines=['pretrained'], tracks=[1], shots=[1],
                      view_sweep=False, workers=0, jobs=1, classifier_cs=[0.1, 1.0])

    def context(self, hardware='cpu-a'):
        prepared = SimpleNamespace(dataset_id='dataset', selection_id='selection')
        return measurement_context({'model': 'resnet18'}, prepared, Config(), hardware)

    def test_partial_measurement_does_not_replace_a_larger_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            storage = Path(folder)
            context = self.context()
            record_embedding_measurement(storage, context, {'computed_images': 10, 'computed_seconds': 2.0}, 100, {})
            record_embedding_measurement(storage, context, {'computed_images': 2, 'computed_seconds': 1.0}, 100, {})
            self.assertEqual(len(list((storage / 'cache/costs').glob('*/*.json'))), 2)
            self.assertEqual(reference_embedding_measurement(storage, context['backbone'])['computed_images'], 10)

    def test_reference_keeps_its_hardware_label_across_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            storage = Path(folder)
            context = self.context('cuda:0: Tesla T4')
            recorded = record_embedding_measurement(storage, context, {'computed_images': 10, 'computed_seconds': 2.0},
                                                    100, {})
            reference = reference_embedding_measurement(storage, context['backbone'])
            self.assertEqual(reference['context']['hardware'], 'cuda:0: Tesla T4')
            self.assertEqual(measurement_source(reference, recorded), 'this execution')
            self.assertEqual(measurement_source(reference, None), 'earlier execution')
            self.assertIsNone(reference_embedding_measurement(storage, {'model': 'vit_b_16'}))

    def test_measurement_saved_by_the_previous_code_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            storage = Path(folder)
            backbone = {'model': 'resnet18', 'baseline': 'pretrained'}
            write_json(storage / 'cache/costs' / f'{key(backbone)}.json',
                       {'parameters': 100, 'computed_images': 50, 'computed_seconds': 5.0, 'embedding_memory': {}})
            reference = reference_embedding_measurement(storage, backbone)
            self.assertEqual(reference['computed_images'], 50)
            self.assertEqual(measurement_source(reference, None), 'earlier execution (legacy record)')

    def test_rerun_over_measurements_from_the_previous_code_keeps_t2_costs(self):
        config = self.small_config()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = self.make_data(root, config)
            network = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512)).eval()
            with patch.object(runner, 'load_backbone', return_value=network):
                runner.run(config, root, data, device=torch.device('cpu'))
                # Leave only what the previous code saved on Drive: cache/costs/<backbone key>.json.
                measurement = json.loads(next((root / 'cache/costs').rglob('*.json')).read_text(encoding='utf-8'))
                shutil.rmtree(root / 'cache/costs')
                write_json(root / 'cache/costs' / f"{key(measurement['context']['backbone'])}.json",
                           {name: measurement[name] for name in
                            ['parameters', 'computed_images', 'computed_seconds', 'embedding_memory']})
                second = runner.run(config, root, data, device=torch.device('cpu'))
            results = Results(second['results_path'])
            table, _ = t2_models(results)
            self.assertEqual(results.meta['model_info']['resnet18']['parameters'], 2048)
            self.assertNotEqual(table.iloc[0]['Images / s'], '—')

    def test_parameters_are_counted_when_no_measurement_exists(self):
        config = self.small_config()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = self.make_data(root, config)
            network = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512)).eval()
            with patch.object(runner, 'load_backbone', return_value=network):
                runner.run(config, root, data, device=torch.device('cpu'))
            shutil.rmtree(root / 'cache/costs')  # Every embedding is cached, but no measurement survives.
            with patch.object(runner, 'load_backbone', return_value=network), \
                    patch.object(runner, 'parameter_count', return_value=2048):
                second = runner.run(config, root, data, device=torch.device('cpu'))
            meta = json.loads(Path(second['results_path']).read_text(encoding='utf-8'))
            self.assertEqual(meta['model_info']['resnet18']['parameters'], 2048)

    def test_classifier_totals_include_previously_completed_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            storage = Path(folder)
            for name in ['first.npz', 'second.npz']:
                np.savez(storage / name, fit_seconds=1.5, fits=3)
            totals = classifier_totals(storage, [{'file': 'first.npz'}, {'file': 'second.npz'}])
            self.assertEqual(totals['fits'], 6)
            self.assertEqual(totals['fit_seconds'], 3.0)
            self.assertIn('unrecorded (legacy group)', totals['classifier_hardware'])


if __name__ == '__main__':
    unittest.main()
