"""Training for the two trained baselines (sat-trained and fine-tuned) on the six base classes."""
from .train import RECIPE, train_baselines

__all__ = ['RECIPE', 'train_baselines']
