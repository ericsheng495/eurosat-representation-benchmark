import unittest
from unittest.mock import patch

from eurosat.config import Config, default_augmentation, validate_augmentation
from eurosat.preprocessing.manifest import prepare_manifest_data
from eurosat.training.train import RECIPE, train_baselines, validate_recipe


class ConfigTests(unittest.TestCase):
    def test_classifier_values_must_be_finite_positive_numbers(self):
        for value in [float('nan'), float('inf'), -float('inf'), 0, -1, True, '1']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(classifier_cs=[value]).validate()
        Config(classifier_cs=[0.1, 1, 10.0]).validate()

    def test_counts_and_parallelism_reject_invalid_types(self):
        for field, value in [('trials', 1.5), ('batch_size', True), ('workers', -1),
                             ('seed', -1), ('jobs', 0), ('jobs', 1.5), ('view_sweep', 'false')]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                Config(**{field: value}).validate()

    def test_augmentation_ranges_include_the_low_end_only_for_fill(self):
        def settings(method, **values):
            augmentation = default_augmentation()
            augmentation[method].update(values)
            return augmentation

        validate_augmentation(settings('erasing', fill=0.0))
        validate_augmentation(settings('noise', std=1.0))
        for method, values in [('noise', {'std': 0.0}), ('noise', {'std': 1.5}), ('erasing', {'fill': -0.1}),
                               ('scale_up', {'min_zoom': 1.3, 'max_zoom': 1.1})]:
            with self.subTest(method=method, values=values), self.assertRaises(ValueError):
                validate_augmentation(settings(method, **values))

    def test_mode_and_episode_override(self):
        with self.assertRaises(ValueError):
            Config.for_mode('typo')
        self.assertEqual(Config.for_mode('full', trials=10).trials, 10)

    def test_invalid_config_is_rejected_before_data_acquisition(self):
        with patch('eurosat.preprocessing.manifest.load_source') as load:
            with self.assertRaises(ValueError):
                prepare_manifest_data('.', '.', Config(classifier_cs=[float('nan')]), 'unused.json')
            load.assert_not_called()

    def test_invalid_training_recipe_is_rejected_before_data_acquisition(self):
        for changes in [{'learning_rates': [float('nan')]}, {'batch_size': 0}, {'epochs': True},
                        {'warmup_epochs': 10}, {'weight_decay': float('inf')}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_recipe({**RECIPE, **changes})
        with patch('eurosat.training.train.base_class_data') as load:
            with self.assertRaises(ValueError):
                train_baselines(['resnet18'], ['finetuned'], '.', '.', 'unused.json',
                                recipe_overrides={'learning_rates': [0]})
            load.assert_not_called()

    def test_learning_rates_must_have_distinct_file_names(self):
        """Runs are saved as <model>_lr<rate:g>.pt, so two rates must not print the same."""
        with self.assertRaises(ValueError):
            validate_recipe({**RECIPE, 'learning_rates': [0.0001, 0.0001000001]})

    def test_recipe_rejects_settings_the_training_code_does_not_read(self):
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            validate_recipe({**RECIPE, 'optimizer': 'SGD'})

    def test_only_trained_baselines_can_be_trained(self):
        with patch('eurosat.training.train.base_class_data') as load:
            with self.assertRaises(ValueError):
                train_baselines(['resnet18'], ['pretrained'], '.', '.', 'unused.json')
            load.assert_not_called()

    def test_a_model_is_never_listed_for_training_twice(self):
        with patch('eurosat.training.train.base_class_data') as load:
            for models, baselines in [(['resnet18', 'resnet18'], ['finetuned']),
                                      (['resnet18'], ['sat_trained', 'sat_trained'])]:
                with self.subTest(models=models, baselines=baselines), self.assertRaises(ValueError):
                    train_baselines(models, baselines, '.', '.', 'unused.json', overwrite=True)
            load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
