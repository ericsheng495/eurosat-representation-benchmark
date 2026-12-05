"""Training for the two trained baselines on the six base classes (research_info.md, section 4.3).

sat_trained starts from random weights and finetuned from ImageNet-1K; everything else is the same.
The whole network and a zero-initialized six-class head train on the 10,200 base-class train images with
AdamW (no weight decay on biases, normalization weights, layer scale, position embeddings or class tokens),
mixed precision on CUDA, and no augmentation or random regularizer. The learning rate warms up in the first
epoch, then follows a cosine. Each candidate learning rate is one run; the run and epoch with the best
validation accuracy are kept (ties keep the smaller rate), and their six-class test accuracy is a check.
The four evaluated classes are never used.

Each run is saved when it finishes, so an interrupted job resumes. A saved run is reused only when its
training identity and its weights checksum still match.
"""
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..cache import atomic, digest_file, key, prepare_storage, write_json
from ..config import BASE_CLASSES, MODEL_IDS, TRAINED_BASELINES, is_number
from ..models import trained_files, trained_weights_dir, training_network, training_start
from ..preprocessing import Images, load_source, validate_manifest
from ..runtime import hardware_name

# The values the training code reads; the module docstring describes the rest of the recipe.
RECIPE = {
    'learning_rates': [1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
    'epochs': 10, 'warmup_epochs': 1, 'warmup_start_factor': 0.1,
    'batch_size': 64, 'weight_decay': 0.05, 'seed': 42,
}
NO_DECAY = ('layer_scale', 'pos_embedding', 'class_token', 'pos_embed', 'cls_token')
# Bump when a change to the training code means saved runs must not be reused.
TRAINING_VERSION = 3


def recipe_id(recipe):
    """Identifies how one learning-rate run was trained (the list of candidate rates is not part of a run)."""
    return key({name: value for name, value in recipe.items() if name != 'learning_rates'})


def training_identity(name, baseline, recipe, manifest_sha, max_batches):
    """Conditions shared by the learning-rate runs of one model and baseline."""
    return key({'version': TRAINING_VERSION, 'model': name, 'baseline': baseline, 'architecture': MODEL_IDS[name],
                'recipe': recipe_id(recipe), 'manifest_sha256': manifest_sha, 'max_batches': max_batches})


def saved_training_matches(record, weights, training_id):
    return (record.get('training_id') == training_id
            and record.get('weights_sha256') == digest_file(weights))


def save_weights(path, state):
    def write(temporary):
        # A stream gives torch.save a stable archive name despite the random temporary filename.
        with temporary.open('wb') as stream:
            torch.save(state, stream)
    atomic(path, write)


def validate_recipe(recipe):
    unknown, missing = sorted(set(recipe) - set(RECIPE)), sorted(set(RECIPE) - set(recipe))
    if unknown or missing:
        raise ValueError(f'Recipe settings not read by the training code: {unknown}; missing: {missing}')
    for name, minimum in [('epochs', 1), ('batch_size', 1), ('warmup_epochs', 0), ('seed', 0)]:
        if type(recipe[name]) is not int or recipe[name] < minimum:
            raise ValueError(f'{name} must be an integer of at least {minimum}')
    rates = recipe['learning_rates']
    if not rates or any(not is_number(rate) or rate <= 0 for rate in rates) or len(set(rates)) != len(rates):
        raise ValueError('learning_rates must be distinct, finite, positive numbers')
    if len({f'{rate:g}' for rate in rates}) != len(rates):
        raise ValueError('learning_rates must differ within six digits: each run is saved as lr<rate:g>')
    if not is_number(recipe['weight_decay']) or recipe['weight_decay'] < 0:
        raise ValueError('weight_decay must be finite and nonnegative')
    if not is_number(recipe['warmup_start_factor']) or not 0 < recipe['warmup_start_factor'] <= 1:
        raise ValueError('warmup_start_factor must be in (0, 1]')
    if recipe['warmup_epochs'] >= recipe['epochs']:
        raise ValueError('warmup_epochs must be smaller than epochs')


def finite_or_none(value):
    """JSON has no NaN, so a diverged run's losses are saved as null instead of stopping the training."""
    return value if math.isfinite(value) else None


def parameter_groups(network, weight_decay):
    decay, no_decay = [], []
    for name, parameter in network.named_parameters():
        skip = parameter.ndim <= 1 or name.rsplit('.', 1)[-1] in NO_DECAY
        (no_decay if skip else decay).append(parameter)
    return [{'params': decay, 'weight_decay': weight_decay}, {'params': no_decay, 'weight_decay': 0.0}]


def base_class_data(storage, scratch, manifest_path):
    """Image root and records (label 0-5 in BASE_CLASSES order) for the base train / val / test parts."""
    source = load_source(storage, scratch)
    saved = validate_manifest(manifest_path, source).payload
    by_path = {row['path']: row for row in source.records}
    parts = {}
    for part in ['train', 'val', 'test']:
        parts[part] = [dict(by_path[f'{cls}/{name}'], label=label)
                       for label, cls in enumerate(BASE_CLASSES) for name in saved['base'][part][cls]]
    return source.root, parts, digest_file(manifest_path)


def make_loader(root, records, batch_size, seed, workers, device):
    """Shuffled with a fixed seed: the same order in every run. Records are sorted by class, so without the
    shuffle the few batches of a smoke run would hold one class only."""
    dataset = Images(root, records, [(i, 'none', 0) for i in range(len(records))], seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, pin_memory=device.type == 'cuda', persistent_workers=workers > 0)


def evaluate(network, loader, device, use_amp, max_batches=None):
    network.eval()
    loss_sum, correct, seen = 0.0, 0, 0
    with torch.inference_mode():
        for batch, (images, labels) in enumerate(loader):
            if max_batches and batch >= max_batches:
                break
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = network(images)
            loss_sum += nn.functional.cross_entropy(logits.float(), labels, reduction='sum').item()
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.numel()
    return loss_sum / seen, correct / seen


def epoch_factor(epoch, recipe):
    """Learning-rate multiplier for a 0-based epoch: linear warmup from the start factor, then cosine."""
    warmup, epochs, start = recipe['warmup_epochs'], recipe['epochs'], recipe['warmup_start_factor']
    if epoch < warmup:
        return start + (1 - start) * epoch / warmup
    return .5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


def train_run(name, baseline, lr, loaders, device, recipe, max_batches=None):
    """One learning rate. Returns the best-validation state (on the CPU) and the run record."""
    use_amp = device.type == 'cuda'
    torch.manual_seed(recipe['seed'])  # Same random state, and the same sat-trained start, for every rate.
    network = training_network(name, baseline).to(device)
    optimizer = torch.optim.AdamW(parameter_groups(network, recipe['weight_decay']), lr=lr)
    steps = min(len(loaders['train']), max_batches or len(loaders['train']))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: epoch_factor(epoch, recipe))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    history = {metric: [] for metric in ['train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr']}
    best_state, best_acc, best_epoch, started = None, -1.0, 0, time.perf_counter()

    for epoch in range(1, recipe['epochs'] + 1):
        network.train()
        history['lr'].append(optimizer.param_groups[0]['lr'])
        loss_sum, correct, seen = 0.0, 0, 0
        for batch, (images, labels) in enumerate(loaders['train']):
            if batch >= steps:
                break
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = network(images)
                loss = nn.functional.cross_entropy(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.numel()
        schedule.step()
        val_loss, val_acc = evaluate(network, loaders['val'], device, use_amp, max_batches)
        for metric, value in [('train_loss', loss_sum / seen), ('train_acc', correct / seen),
                              ('val_loss', val_loss), ('val_acc', val_acc)]:
            history[metric].append(finite_or_none(value))
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in network.state_dict().items()}
    del network, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return best_state, {'learning_rate': lr, 'best_epoch': best_epoch, 'best_val_accuracy': best_acc,
                        'minutes': round((time.perf_counter() - started) / 60, 2), 'history': history}


def train_model(name, baseline, data, weights_dir, device, recipe, workers=4, max_batches=None, overwrite=False):
    """Run every learning rate (resuming finished runs), keep the best, and write <name>_<baseline>.pt/.json."""
    weights_path, record_path = trained_files(name, baseline, weights_dir)
    root, parts, manifest_sha = data
    training_id = training_identity(name, baseline, recipe, manifest_sha, max_batches)
    if record_path.is_file() and weights_path.is_file() and not overwrite:
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if (saved_training_matches(record, weights_path, training_id)
                and record['recipe']['learning_rates'] == recipe['learning_rates']):
            print(f'{baseline} {name}: already trained (lr {record["chosen_learning_rate"]:g}, '
                  f'val {record["val_accuracy"]:.4f}, test {record["test_accuracy"]:.4f}). Skipped.', flush=True)
            return record
        print(f'{baseline} {name}: saved weights or training conditions changed. Checking learning-rate runs.',
              flush=True)
    runs_dir = Path(weights_dir) / 'runs' / training_id[:16]
    runs_dir.mkdir(parents=True, exist_ok=True)

    def loader(part):
        return make_loader(root, parts[part], recipe['batch_size'], recipe['seed'], workers, device)

    runs = []
    for lr in recipe['learning_rates']:
        run_state, run_record = runs_dir / f'{name}_lr{lr:g}.pt', runs_dir / f'{name}_lr{lr:g}.json'
        saved = json.loads(run_record.read_text(encoding='utf-8')) if run_record.is_file() else {}
        reusable = (not overwrite and run_state.is_file() and saved.get('learning_rate') == lr
                    and saved_training_matches(saved, run_state, training_id))
        if reusable:
            runs.append(saved)
            note = 'finished earlier, reused'
        else:
            loaders = {'train': loader('train'), 'val': loader('val')}
            state, record = train_run(name, baseline, lr, loaders, device, recipe, max_batches)
            del loaders
            save_weights(run_state, state)
            record.update(training_id=training_id, weights_sha256=digest_file(run_state))
            write_json(run_record, record)
            runs.append(record)
            note = f'{record["minutes"]:.1f} min'
        print(f'  {baseline} {name} lr {lr:g}: best val {runs[-1]["best_val_accuracy"]:.4f} '
              f'at epoch {runs[-1]["best_epoch"]} ({note})', flush=True)

    best = max(runs, key=lambda run: (run['best_val_accuracy'], -run['learning_rate']))
    atomic(weights_path, lambda temporary: shutil.copyfile(
        runs_dir / f'{name}_lr{best["learning_rate"]:g}.pt', temporary))
    network = training_network(name, baseline)
    network.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    network.to(device)
    test_loss, test_acc = evaluate(network, loader('test'), device, device.type == 'cuda', max_batches)
    rates = recipe['learning_rates']
    record = {
        'model': name, 'baseline': baseline,
        'start': training_start(name, baseline),
        'weights_file': weights_path.name, 'weights_sha256': digest_file(weights_path), 'training_id': training_id,
        'chosen_learning_rate': best['learning_rate'],
        'learning_rate_at_edge': best['learning_rate'] in (min(rates), max(rates)),
        'best_epoch': best['best_epoch'], 'val_accuracy': best['best_val_accuracy'],
        'test_accuracy': test_acc, 'test_loss': finite_or_none(test_loss),
        'recipe': recipe, 'smoke_max_batches': max_batches, 'runs': runs,
        'classes': BASE_CLASSES, 'images': {part: len(rows) for part, rows in parts.items()},
        'manifest_sha256': manifest_sha, 'device': hardware_name(device), 'torch': torch.__version__,
        'trained_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    write_json(record_path, record)
    print(f'{baseline} {name}: chose lr {best["learning_rate"]:g} (epoch {best["best_epoch"]}), '
          f'val {best["best_val_accuracy"]:.4f}, test {test_acc:.4f}. Saved {weights_path.name}', flush=True)
    del network
    return record


def train_baselines(models, baselines, storage, scratch, manifest_path, device=None, workers=4, smoke=False,
                    overwrite=False, recipe_overrides=None):
    """Train each model for each trained baseline. smoke=True runs a few batches into separate folders."""
    recipe = {**RECIPE, **(recipe_overrides or {})}
    validate_recipe(recipe)
    if not models or any(model not in MODEL_IDS for model in models):
        raise ValueError('Choose models from: ' + ', '.join(MODEL_IDS))
    if not baselines or any(baseline not in TRAINED_BASELINES for baseline in baselines):
        raise ValueError('Only these baselines are trained: ' + ', '.join(TRAINED_BASELINES))
    if len(set(models)) != len(models) or len(set(baselines)) != len(baselines):
        raise ValueError('List each model and baseline once: a model must never be trained twice')
    storage = prepare_storage(storage)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    max_batches = 2 if smoke else None
    data = base_class_data(storage, scratch, manifest_path)
    print('Base-class images:', {part: len(rows) for part, rows in data[1].items()}, flush=True)
    records = []
    for baseline in baselines:
        weights_dir = trained_weights_dir(storage, baseline, smoke)
        print(f'Training {baseline} on {device}: {", ".join(models)} -> {weights_dir}', flush=True)
        records += [train_model(name, baseline, data, weights_dir, device, recipe, workers, max_batches, overwrite)
                    for name in models]
    return records
