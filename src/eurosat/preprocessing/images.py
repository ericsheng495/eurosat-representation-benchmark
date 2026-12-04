"""PyTorch dataset of model inputs, with deterministic augmentation views."""
from torch.utils.data import Dataset

from ..cache import key
from .transforms import image_tensor


def view_seed(seed, record, policy):
    """Seed for one image and method. It ignores the model, baseline and batch order, so every backbone gets
    the same views; the view number then picks the operation or draw within the method."""
    return int(key([seed, record['pixels_sha256'], policy])[:15], 16)


class Images(Dataset):
    """Model inputs for items (image index, policy, view); augmentation maps each method to its settings."""

    def __init__(self, root, records, items, seed=42, augmentation=None):
        self.root, self.records, self.items, self.seed = root, records, items, seed
        self.augmentation = augmentation or {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image_id, policy, view = self.items[index]
        record = self.records[image_id]
        tensor = image_tensor(self.root / record['path'], policy, view_seed(self.seed, record, policy),
                              self.augmentation.get(policy), view)
        return tensor, record['label']
