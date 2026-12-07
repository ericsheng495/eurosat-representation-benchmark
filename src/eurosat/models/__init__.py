"""Backbones for the three baselines. One file per model; this module builds every baseline the same way.

  sat_trained  random initialization, then trained on the six base classes (weights file from training)
  pretrained   the official ImageNet-1K weights
  finetuned    ImageNet-1K weights, then trained on the six base classes (weights file from training)

Every call builds a new model instance. Each backbone returns embeddings: its classification head is removed.
"""
import json
from importlib import import_module
from pathlib import Path

import torch
from torch import nn

from ..cache import digest_file
from ..config import BASE_CLASSES, BASELINES, EMBEDDING_DIMENSIONS, MODEL_IDS, TRAINED_WEIGHTS_DIR


def _module(name):
    if name not in MODEL_IDS:
        raise ValueError(f'Unknown model {name!r}; choose from {", ".join(MODEL_IDS)}')
    return import_module(f'{__name__}.{name}')


def parameter_count(name):
    """Parameters of the backbone architecture, without a head."""
    return sum(parameter.numel() for parameter in _module(name).backbone(pretrained=False).parameters())


def training_network(name, baseline):
    """Where a trained baseline starts: a backbone plus a new six-class head that starts at zero.

    sat_trained starts from random weights (the caller seeds them); finetuned starts from ImageNet-1K.
    The zero head gives every model the same starting loss (ln 6), whatever its embedding size.
    """
    head = nn.Linear(EMBEDDING_DIMENSIONS[name], len(BASE_CLASSES))
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return nn.Sequential(_module(name).backbone(pretrained=baseline == 'finetuned'), head)


def training_start(name, baseline):
    """What a trained baseline starts from; training saves it in the record and loading checks it."""
    return MODEL_IDS[name] if baseline == 'finetuned' else 'random initialization'


def trained_weights_dir(storage, baseline, smoke=False):
    """<storage>/cache/weights/<baseline>/. Smoke runs use a subfolder and never touch the real weights."""
    folder = Path(storage) / TRAINED_WEIGHTS_DIR / baseline
    return folder / 'smoke' if smoke else folder


def trained_files(name, baseline, weights_dir):
    """The weights and the JSON record (recipe, history, SHA256) that training saves for one model."""
    stem = Path(weights_dir) / f'{name}_{baseline}'
    return stem.with_suffix('.pt'), stem.with_suffix('.json')


def _trained_record(name, baseline, weights_dir):
    weights, record = trained_files(name, baseline, weights_dir)
    if not weights.is_file() or not record.is_file():
        raise FileNotFoundError(f'No {baseline} {name} in {Path(weights_dir)}: run training (Section 4) first '
                                f'(expected {weights.name} and {record.name})')
    saved = json.loads(record.read_text(encoding='utf-8'))
    # Each of the 12 backbones uses only weights trained for that model, baseline and start.
    expected = {'model': name, 'baseline': baseline, 'start': training_start(name, baseline)}
    found = {field: saved.get(field) for field in expected}
    if found != expected:
        raise ValueError(f'{record} was trained as {found}, not {expected}: run training (Section 4) again')
    return weights, saved


def build_backbone(name, baseline, weights_dir=None):
    """A new, unfrozen backbone instance for one baseline (on the CPU)."""
    if baseline not in BASELINES:
        raise ValueError(f'Unknown baseline {baseline!r}; choose from {", ".join(BASELINES)}')
    module = _module(name)
    if baseline == 'pretrained':
        return module.backbone(pretrained=True)
    weights, record = _trained_record(name, baseline, weights_dir)
    if digest_file(weights) != record['weights_sha256']:
        raise ValueError(f'{weights} does not match the SHA256 in its record: wrong or partly copied file')
    network = nn.Sequential(module.backbone(pretrained=False),
                            nn.Linear(EMBEDDING_DIMENSIONS[name], len(BASE_CLASSES)))
    network.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return network[0]  # Drop the six-class head; the backbone returns embeddings.


def load_backbone(name, device, baseline, weights_dir=None):
    """A new frozen backbone in evaluation mode, ready to extract embeddings."""
    model = build_backbone(name, baseline, weights_dir)
    model.requires_grad_(False)
    return model.to(device).eval()


def backbone_identity(name, baseline, weights_dir=None):
    """Everything that decides a backbone's embeddings. Used to name caches and to label results."""
    identity = {'model': name, 'baseline': baseline, 'architecture': MODEL_IDS[name]}
    if baseline == 'pretrained':
        identity['checkpoint'] = MODEL_IDS[name]
    else:
        identity['weights_sha256'] = _trained_record(name, baseline, weights_dir)[1]['weights_sha256']
    return identity
