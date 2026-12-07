import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from eurosat.preprocessing.images import Images, view_seed
from eurosat.preprocessing.transforms import image_tensor


class PreprocessingTests(unittest.TestCase):
    def test_noise_views_are_repeatable_without_changing_global_torch_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new('RGB', (8, 8), (80, 120, 150)).save(root / 'tile.png')
            records = [{'path': 'tile.png', 'label': 0, 'pixels_sha256': 'tile'}]
            dataset = Images(root, records, [(0, 'noise', 0), (0, 'noise', 1)])
            state = torch.random.get_rng_state()
            first, _ = dataset[0]
            other, _ = dataset[1]
            repeated, _ = dataset[0]
            self.assertTrue(torch.equal(first, repeated))
            self.assertFalse(torch.equal(first, other))
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            self.assertEqual(first.shape, (3, 224, 224))
            self.assertTrue(np.isfinite(first.numpy()).all())

    def test_dataset_views_use_the_shared_view_seed(self):
        """F1 draws views with view_seed, so they must equal what the classifiers were given."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new('RGB', (8, 8), (80, 120, 150)).save(root / 'tile.png')
            record = {'path': 'tile.png', 'label': 0, 'pixels_sha256': 'tile'}
            params = {'std': 0.05}
            dataset = Images(root, [record], [(0, 'noise', 1)], seed=7, augmentation={'noise': params})
            expected = image_tensor(root / 'tile.png', 'noise', view_seed(7, record, 'noise'), params, 1)
            self.assertTrue(torch.equal(dataset[0][0], expected))

    def test_distinct_flip_operations_can_have_identical_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'symmetric.png'
            Image.new('RGB', (8, 8), (80, 120, 150)).save(path)
            self.assertTrue(torch.equal(image_tensor(path, 'flip', seed=42, view=0),
                                        image_tensor(path, 'flip', seed=42, view=1)))


if __name__ == '__main__':
    unittest.main()
