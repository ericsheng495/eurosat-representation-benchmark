import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from eurosat.cache import write_json
from eurosat.config import Config
from eurosat.experiments import results as result_module
from eurosat.reporting import build_report
from eurosat.reporting.figures import baseline_pairs
from eurosat.reporting.tables import t2_models


class ReportingTests(unittest.TestCase):
    def make_results(self, storage):
        path = storage / 'outputs/tiny/results.json'
        groups = []
        for condition in ['none', 'all']:
            for shots in [1, 5]:
                filename = f'{condition}-{shots}.npz'
                confusion = np.tile(np.eye(4, dtype=np.int32) * (shots + 1) + 1, (6, 1, 1))
                np.savez(storage / filename, confusion=confusion)
                groups.append({'baseline': 'pretrained', 'model': 'resnet18', 'condition': condition,
                               'shots': shots, 'track': '1' if condition == 'none' else '2',
                               'rows': 1 if condition == 'none' else 9, 'control': False,
                               'file': filename, 'episodes': 6, 'dev_accuracy': 0.5})
        from dataclasses import asdict
        write_json(path, {'config': asdict(Config()), 'classes': ['a', 'b', 'c', 'd'],
                          'groups': groups, 'costs': []})
        return result_module.Results(path)

    def test_summary_is_computed_once_and_returns_independent_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            results = self.make_results(Path(folder))
            with patch.object(result_module, 'bootstrap_ci', wraps=result_module.bootstrap_ci) as bootstrap:
                first = results.summary()
                calls = bootstrap.call_count
                first.loc[:, 'mean'] = -999
                second = results.summary()
                self.assertEqual(bootstrap.call_count, calls)
                self.assertTrue((second['mean'] >= 0).all())

    def test_report_uses_saved_information_without_constructing_models(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            results = self.make_results(Path(folder))
            with patch('eurosat.models.build_backbone', side_effect=AssertionError('Unexpected model construction')), \
                    patch('torch.hub.load', side_effect=AssertionError('Unexpected model download')):
                table, numbers = t2_models(results)
                self.assertIsNone(numbers.iloc[0]['parameters_millions'])
                report = build_report(results)
            self.assertIn('T2', report.tables)
            self.assertIn('F2', report.figures)
            self.assertTrue(report.figures['F2'].is_file())
            self.assertTrue(report.figures['F2'].with_suffix('.pdf').is_file())
            manifest = json.loads((report.output / 'report.json').read_text(encoding='utf-8'))
            self.assertTrue(manifest['items'])

    def test_results_reject_a_baseline_this_code_does_not_know(self):
        """Results from before 2026-12-03 used 'untrained'; they must fail, not lose those rows."""
        with tempfile.TemporaryDirectory() as folder:
            results = self.make_results(Path(folder))
            meta = json.loads(results.path.read_text(encoding='utf-8'))
            meta['groups'][0]['baseline'] = 'untrained'
            write_json(results.path, meta)
            with self.assertRaisesRegex(ValueError, 'untrained'):
                result_module.Results(results.path)

    def test_constant_embeddings_are_saved_and_shown_without_dimensions(self):
        """All-equal embeddings have no variance: the check must still be saved, and T5 must still be made."""
        from joblib import Parallel
        from eurosat.experiments.feature_check import feature_check
        from eurosat.reporting.tables import t5_many_label_check
        labels = np.repeat(np.arange(4), 4)
        with Parallel(n_jobs=1) as parallel:
            check = feature_check(parallel, np.zeros((16, 8)), labels,
                                  {'dev': list(range(0, 16, 2)), 'test': list(range(1, 16, 2))}, [0.1, 1.0], 42)
        self.assertIsNone(check['effective_dimensions'])
        self.assertIsNone(check['top_variance_share'])
        with tempfile.TemporaryDirectory() as folder:
            results = self.make_results(Path(folder))
            write_json(Path(folder) / 'check.json', check)  # Raised on NaN before.
            results.meta['feature_checks'] = [{'baseline': 'pretrained', 'model': 'resnet18', **check}]
            table, _ = t5_many_label_check(results)
            self.assertEqual(table.iloc[0]['Effective dimensions'], '—')

    def test_f11_compares_each_pair_of_present_baselines(self):
        pairs = baseline_pairs(['sat_trained', 'pretrained', 'finetuned'])
        self.assertEqual([(left, right) for left, right, _ in pairs],
                         [('finetuned', 'sat_trained'), ('finetuned', 'pretrained'), ('pretrained', 'sat_trained')])
        self.assertEqual([(left, right) for left, right, _ in baseline_pairs(['pretrained', 'finetuned'])],
                         [('finetuned', 'pretrained')])

    def test_t2_reports_both_trained_baselines(self):
        with tempfile.TemporaryDirectory() as folder:
            results = self.make_results(Path(folder))

            def record(rate):
                return {'chosen_learning_rate': rate, 'val_accuracy': .9, 'test_accuracy': .8,
                        'runs': [{'minutes': 6.0}]}

            results.meta['model_info'] = {'resnet18': {'parameters': 100, 'embedding_dim': 512, 'training': {
                'sat_trained': record(1e-3), 'finetuned': record(2e-5)}}}
            table, _ = t2_models(results)
            self.assertEqual(table.iloc[0]['Sat-trained learning rate'], '0.001')
            self.assertEqual(table.iloc[0]['Fine-tuned learning rate'], '2e-05')

    def test_t2_uses_another_baseline_when_pretrained_has_no_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            results = self.make_results(Path(folder))
            measurement = {'id': 'm', 'computed_images': 100, 'computed_seconds': 2.0, 'embedding_memory': {},
                           'context': {'hardware': 'gpu-x'}}
            results.meta['costs'] = [
                {'baseline': 'pretrained', 'model': 'resnet18', 'embedding_reference': None,
                 'embedding_reference_source': None},
                {'baseline': 'finetuned', 'model': 'resnet18', 'embedding_reference': measurement,
                 'embedding_reference_source': 'earlier execution'}]
            table, _ = t2_models(results)
            self.assertEqual(table.iloc[0]['Images / s'], '50')
            self.assertEqual(table.iloc[0]['Measured on'], 'gpu-x')


if __name__ == '__main__':
    unittest.main()
