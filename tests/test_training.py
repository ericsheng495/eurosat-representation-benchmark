import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset

from eurosat import models
from eurosat.training import train as training


class TinyImages(Dataset):
    """Six-class inputs with stable indices, small enough for CPU regression tests."""

    def __init__(self, root, records, items, seed=42, augmentation=None):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return torch.eye(6)[index % 6] + index / 1000, self.records[index]['label']


class FakeModelFile:
    """Stands in for models/<name>.py and records how each backbone was initialized."""

    def __init__(self):
        self.pretrained = []

    def backbone(self, pretrained):
        self.pretrained.append(pretrained)
        return nn.Sequential(nn.Flatten(), nn.Linear(6, models.EMBEDDING_DIMENSIONS['resnet18']))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.recipe = copy.deepcopy(training.RECIPE)
        self.recipe.update(epochs=2, batch_size=6, learning_rates=[0.01, 0.02])
        self.parts = {part: [{'label': i % 6} for i in range(18)] for part in ['train', 'val', 'test']}
        self.device = torch.device('cpu')

    def test_training_identity_tracks_inputs_but_not_candidate_list(self):
        def identity_of(baseline='finetuned', split='split-a', max_batches=None, recipe=self.recipe):
            return training.training_identity('resnet18', baseline, recipe, split, max_batches)

        identity = identity_of()
        self.assertEqual(identity, identity_of(recipe={**self.recipe, 'learning_rates': [0.01]}))
        self.assertNotEqual(identity, identity_of(baseline='sat_trained'))
        self.assertNotEqual(identity, identity_of(split='split-b'))
        self.assertNotEqual(identity, identity_of(max_batches=2))
        with patch.dict(training.MODEL_IDS, resnet18='changed-checkpoint'):
            self.assertNotEqual(identity, identity_of())

    def test_sat_trained_starts_from_random_weights_and_finetuned_from_imagenet(self):
        model_file = FakeModelFile()
        with patch.object(models, '_module', return_value=model_file):
            models.training_network('resnet18', 'sat_trained')
            models.training_network('resnet18', 'finetuned')
        self.assertEqual(model_file.pretrained, [False, True])

    def save_trained(self, weights_dir, network, folder_baseline, **changes):
        """Save weights and a training record as train_model does; a change set to None drops that field."""
        weights, path = models.trained_files('resnet18', folder_baseline, weights_dir)
        training.save_weights(weights, network.state_dict())
        record = {'model': 'resnet18', 'baseline': folder_baseline,
                  'start': models.training_start('resnet18', folder_baseline),
                  'weights_sha256': training.digest_file(weights), **changes}
        path.write_text(json.dumps({k: v for k, v in record.items() if v is not None}), encoding='utf-8')
        return weights

    def test_trained_baselines_load_their_saved_weights(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(models, '_module', return_value=FakeModelFile()):
            weights_dir = Path(folder)
            network = models.training_network('resnet18', 'sat_trained')
            weights = self.save_trained(weights_dir, network, 'sat_trained')
            backbone = models.build_backbone('resnet18', 'sat_trained', weights_dir)
            self.assertTrue(torch.equal(backbone[1].weight, network[0][1].weight))
            identity = models.backbone_identity('resnet18', 'sat_trained', weights_dir)
            self.assertEqual(identity['weights_sha256'], training.digest_file(weights))

    def test_a_backbone_refuses_weights_trained_for_another_model_baseline_or_start(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(models, '_module', return_value=FakeModelFile()):
            weights_dir = Path(folder)
            network = models.training_network('resnet18', 'finetuned')
            # start=None is a record written before 2026-12-03, by the old fine-tuning code.
            for wrong in [{'model': 'vit_b_16'}, {'baseline': 'sat_trained'},
                          {'start': 'random initialization'}, {'start': None}]:
                with self.subTest(wrong=wrong):
                    self.save_trained(weights_dir, network, 'finetuned', **wrong)
                    with self.assertRaises(ValueError):
                        models.build_backbone('resnet18', 'finetuned', weights_dir)
                    with self.assertRaises(ValueError):
                        models.backbone_identity('resnet18', 'finetuned', weights_dir)

    def test_every_learning_rate_starts_from_the_same_untrained_network(self):
        starts = []

        def fresh_network(name, baseline):
            network = nn.Linear(6, 6)
            starts.append({k: v.clone() for k, v in network.state_dict().items()})
            return network

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(training, 'Images', TinyImages), \
                patch.object(training, 'training_network', side_effect=fresh_network):
            weights_dir = Path(folder)
            training.train_model('resnet18', 'sat_trained', (weights_dir, self.parts, 'split-a'), weights_dir,
                                 self.device, self.recipe, workers=0)
            trained = torch.load(next(weights_dir.glob('runs/*/resnet18_lr0.01.pt')), weights_only=True)
        first, second = starts[0], starts[1]  # One network per learning rate, then one for the test check.
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]))
        self.assertFalse(torch.equal(trained['weight'], second['weight']))  # Not the previous run's result.

    def train_quietly(self, weights_dir, recipe, network):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(training, 'Images', TinyImages), \
                patch.object(training, 'training_network', side_effect=network):
            return training.train_model('resnet18', 'sat_trained', (weights_dir, self.parts, 'split-a'), weights_dir,
                                        self.device, recipe, workers=0)

    def test_a_diverged_run_is_saved_and_training_goes_on(self):
        def diverged(name, baseline):
            network = nn.Linear(6, 6)
            nn.init.constant_(network.weight, float('nan'))
            return network

        with tempfile.TemporaryDirectory() as folder:
            record = self.train_quietly(Path(folder), {**self.recipe, 'learning_rates': [0.01]}, diverged)
        self.assertIsNone(record['runs'][0]['history']['train_loss'][0])

    def test_a_saved_run_is_reused_only_for_the_same_learning_rate(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(training, 'train_run',
                                                                   wraps=training.train_run) as run:
            for rate in [0.0001000001, 0.0001]:  # Both are saved as resnet18_lr0.0001.pt.
                self.train_quietly(Path(folder), {**self.recipe, 'learning_rates': [rate]},
                                   lambda name, baseline: nn.Linear(6, 6))
            self.assertEqual([call.args[2] for call in run.call_args_list], [0.0001000001, 0.0001])

    def test_candidates_and_resumed_runs_use_the_same_image_order(self):
        orders = []
        actual_train_run = training.train_run

        def record_order(name, baseline, lr, loaders, device, recipe, max_batches):
            # Read the actual shuffled loader, then restore its RNG before training.
            generator = loaders['train'].generator
            state = generator.get_state()
            orders.append([images.tolist() for images, _ in loaders['train']])
            generator.set_state(state)
            return actual_train_run(name, baseline, lr, loaders, device, recipe, max_batches)

        def train(data):
            return training.train_model('resnet18', 'finetuned', data, weights_dir, self.device, self.recipe, workers=0)

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            weights_dir = Path(folder)
            data = (weights_dir, self.parts, 'split-a')
            with patch.object(training, 'Images', TinyImages), \
                    patch.object(training, 'training_network', side_effect=lambda name, baseline: nn.Linear(6, 6)), \
                    patch.object(training, 'train_run', side_effect=record_order) as run:
                first = train(data)
                self.assertEqual(run.call_count, 2)
                self.assertEqual(orders[0], orders[1])
                _, record_path = training.trained_files('resnet18', 'finetuned', weights_dir)
                record_path.unlink()  # Simulate interruption before the final record was published.
                resumed = train(data)
                self.assertEqual(run.call_count, 2)
                self.assertEqual(first['weights_sha256'], resumed['weights_sha256'])
                self.assertEqual(first['test_accuracy'], resumed['test_accuracy'])
                for saved in weights_dir.glob('runs/*/*lr0.02.json'):
                    saved.unlink()  # Resume with only one candidate saved.
                record_path.unlink()
                train(data)
                self.assertEqual(run.call_count, 3)
                self.assertEqual(orders[0], orders[2])
                train((weights_dir, self.parts, 'split-b'))
                self.assertEqual(run.call_count, 5)

    def test_weight_corruption_prevents_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / 'weights.pt'
            weights.write_bytes(b'original')
            record = {'training_id': 'same', 'weights_sha256': training.digest_file(weights)}
            self.assertTrue(training.saved_training_matches(record, weights, 'same'))
            weights.write_bytes(b'corrupt')
            self.assertFalse(training.saved_training_matches(record, weights, 'same'))

    def test_atomic_weight_saves_have_stable_content_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / 'first.pt', Path(folder) / 'second.pt'
            state = {'weight': torch.eye(3)}
            training.save_weights(first, state)
            training.save_weights(second, state)
            self.assertEqual(training.digest_file(first), training.digest_file(second))


if __name__ == '__main__':
    unittest.main()
