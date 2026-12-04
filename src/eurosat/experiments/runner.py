"""Evaluate fixed episodes, reuse completed result groups, and save run metadata."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import time

import numpy as np
import torch
from joblib import Parallel
from joblib.externals.loky import get_reusable_executor

from ..cache import key, prepare_storage, write_json, write_npz
from ..config import CLASSES, TRAINED_BASELINES
from ..models import (EMBEDDING_DIMENSIONS, backbone_identity, load_backbone, parameter_count, trained_files,
                      trained_weights_dir)
from ..preprocessing.manifest import selection_id
from ..runtime import check_device, environment, hardware_name, memory_usage
from .classifier import evaluate_condition
from .conditions import build_conditions, needed_views
from .costs import (classifier_totals, measurement_context, measurement_source, record_embedding_measurement,
                    reference_embedding_measurement)
from .embeddings import PREPROCESS, EmbeddingStore
from .feature_check import FOLDS, feature_check


def support_images(episodes, shots):
    """Unique support indices used at these shot budgets, across development and test."""
    indices = set()
    for phase in ['dev', 'test']:
        for shot in shots:
            for episode in episodes[phase][str(shot)]:
                indices.update(episode['support'])
    return sorted(indices)


def label_usage(episodes, shots):
    """Episodes and distinct labeled images per phase and shot budget (an image in many episodes counts once)."""
    usage = {}
    for phase in ['dev', 'test']:
        usage[phase] = {}
        for shot in [*map(str, shots), 'all']:
            if shot == 'all':
                chosen = [episode for budget in shots for episode in episodes[phase][str(budget)]]
            else:
                chosen = episodes[phase][shot]
            support = {index for episode in chosen for index in episode['support']}
            query = {index for episode in chosen for index in episode['query']}
            usage[phase][shot] = {'episodes': len(chosen), 'distinct_support': len(support),
                                  'distinct_query': len(query), 'distinct_images': len(support | query)}
            if shot != 'all':
                usage[phase][shot].update(support_per_episode=len(chosen[0]['support']),
                                          query_per_episode=len(chosen[0]['query']))
    return usage


def plan_result_groups(config, storage, prepared, plan, baseline, model, backbone):
    """Result metadata and the subset whose files have not been saved."""
    groups, pending = [], []
    for condition, shots in plan:
        params = {method: config.augmentation[method] for method in condition.methods}
        for shot in shots:
            identity = {'backbone': backbone, 'dataset': prepared.dataset_id, 'selection': prepared.selection_id,
                        'condition': asdict(condition), 'shot': shot, 'augmentation': params,
                        'cs': sorted(config.classifier_cs), 'seed': config.seed, 'preprocess': PREPROCESS}
            path = storage / 'cache/results' / f'{key(identity)}.npz'
            groups.append({'baseline': baseline, 'model': model, 'condition': condition.name,
                           'track': condition.track, 'control': condition.control, 'rows': condition.rows,
                           'shots': shot, 'file': path.relative_to(storage).as_posix()})
            if not path.is_file():
                pending.append((condition, shot, path))
    return groups, pending


def extract_embeddings(store, prepared, pending, views_needed):
    items = sorted({item for condition, _, _ in pending for item in condition.views})
    requests = [(np.arange(len(prepared.records)), 'none', 0)]
    supports = {}
    for item in items:
        supports[item] = support_images(prepared.episodes, views_needed[item])
        requests.append((supports[item], *item))
    arrays = store.get_many(requests)
    views = {}
    for item, array in zip(items, arrays[1:]):
        row_of_image = {image: row for row, image in enumerate(supports[item])}
        views[item] = (array, row_of_image)
    return arrays[0], views


def evaluate_backbone(parallel, config, storage, prepared, plan, baseline, model, backbone,
                      weights_dir, device, hardware):
    groups, pending = plan_result_groups(config, storage, prepared, plan, baseline, model, backbone)
    print(f'\n{baseline} / {model}: {len(groups) - len(pending)} of {len(groups)} groups saved earlier, '
          f'{len(pending)} to compute', flush=True)
    cost = {'baseline': baseline, 'model': model,
            'embedding_this_execution': {'computed_images': 0, 'computed_seconds': 0.0}}
    parameters = recorded = None
    if pending:
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        store = EmbeddingStore(storage, backbone, model,
                               lambda: load_backbone(model, device, baseline, weights_dir), prepared, config, device)
        try:
            original, views = extract_embeddings(store, prepared, pending, needed_views(plan))
            if store.model is not None:  # The model loads only when some embeddings were missing.
                parameters = sum(parameter.numel() for parameter in store.model.parameters())
                context = measurement_context(backbone, prepared, config, hardware)
                recorded = record_embedding_measurement(storage, context, store.stats, parameters,
                                                        memory_usage(device))
            cost['embedding_this_execution'] = dict(store.stats)
        finally:
            store.release()
        labels = np.array([row['label'] for row in prepared.records])
        label_order = sorted(set(labels.tolist()))
        for condition, shot, path in pending:
            result = evaluate_condition(parallel, original, views, labels, label_order, prepared.episodes,
                                        condition, shot, config.classifier_cs, config.seed)
            write_npz(path, **result, fit_hardware=np.array(hardware))
        print(f'  embeddings: {store.stats["computed_images"]:,} images computed; '
              f'{store.stats["cached_sets"]} sets reused', flush=True)
    reference = reference_embedding_measurement(storage, backbone)
    cost.update(classifier_totals(storage, groups), embedding_reference=reference,
                embedding_reference_source=measurement_source(reference, recorded),
                parameters=parameters or (reference or {}).get('parameters'))
    return groups, cost


def run_feature_checks(parallel, config, storage, prepared, pairs, backbones, weights, device):
    checks, computed = [], 0
    started = time.perf_counter()
    labels = np.array([row['label'] for row in prepared.records])
    for (baseline, model), backbone in zip(pairs, backbones):
        identity = {'check': 'many-label', 'backbone': backbone, 'dataset': prepared.dataset_id,
                    'selection': prepared.selection_id, 'cs': sorted(config.classifier_cs), 'folds': FOLDS,
                    'seed': config.seed, 'preprocess': PREPROCESS}
        path = storage / 'cache/results' / f'{key(identity)}.json'
        if not path.is_file():
            store = EmbeddingStore(storage, backbone, model,
                                   lambda: load_backbone(model, device, baseline, weights[baseline]),
                                   prepared, config, device)
            try:
                original = store.get_many([(np.arange(len(prepared.records)), 'none', 0)])[0]
            finally:
                store.release()
            check = feature_check(parallel, original, labels, prepared.split, config.classifier_cs, config.seed)
            write_json(path, {'baseline': baseline, 'model': model, **check})
            computed += 1
        checks.append(json.loads(path.read_text(encoding='utf-8')))
    print(f'\nMany-label check: {len(checks)} backbones ({computed} computed) '
          f'in {time.perf_counter() - started:.0f}s', flush=True)
    return checks


def collect_results(storage, groups):
    """Include cached groups in the final summary as well as newly computed groups."""
    for entry in groups:
        with np.load(storage / entry['file']) as saved:
            confusion = saved['confusion']
            entry.update({'c': float(saved['c']), 'c_at_edge': bool(saved['c_at_edge']),
                          'dev_accuracy': float(saved['dev_accuracy_by_c'].max()),
                          'test_accuracy': float(np.trace(confusion, axis1=1, axis2=2).sum() / confusion.sum()),
                          'episodes': int(confusion.shape[0]),
                          'nonconverged_fits': int(saved['nonconverged_fits'])})
    return groups


def model_metadata(config, costs, backbones, weights):
    """Snapshot model information during the experiment so reporting needs no models or weight files."""
    metadata = {}
    for model in config.models:
        # A run that reuses every embedding never loads the model, so count the architecture instead.
        parameters = next((cost['parameters'] for cost in costs if cost['model'] == model and cost['parameters']),
                          None) or parameter_count(model)
        info = {'parameters': parameters, 'embedding_dim': EMBEDDING_DIMENSIONS[model], 'training': {}}
        for baseline in [b for b in config.baselines if b in TRAINED_BASELINES]:
            _, path = trained_files(model, baseline, weights[baseline])
            record = json.loads(path.read_text(encoding='utf-8'))
            backbone = next(item for item in backbones if item['model'] == model and item['baseline'] == baseline)
            if record['weights_sha256'] != backbone['weights_sha256']:
                raise ValueError(f'{baseline} {model}: trained weights changed during this run')
            info['training'][baseline] = record
        metadata[model] = info
    return metadata


def run(config, storage, prepared, target='local', device=None):
    """Run or resume the benchmark; prepared contains the checked images and episodes."""
    config.validate()
    if prepared is None or prepared.selection_id != selection_id(config):
        raise ValueError('Run the data check (Section 3) with the current settings before the experiment')
    storage = prepare_storage(storage)
    device = device or check_device(target)
    hardware = hardware_name(device)
    plan = build_conditions(config.tracks, config.view_sweep, config.shots)
    weights = {baseline: trained_weights_dir(storage, baseline, smoke=config.mode == 'smoke')
               for baseline in config.baselines}  # Used by the trained baselines only.
    pairs = [(baseline, model) for baseline in config.baselines for model in config.models]
    backbones = [backbone_identity(model, baseline, weights[baseline]) for baseline, model in pairs]
    run_id = key({'config': asdict(config), 'dataset': prepared.dataset_id, 'selection': prepared.selection_id,
                  'backbones': backbones})
    output = storage / 'outputs' / run_id
    groups, costs = [], []
    try:
        with Parallel(n_jobs=config.jobs, max_nbytes=None) as parallel:
            for (baseline, model), backbone in zip(pairs, backbones):
                entries, cost = evaluate_backbone(parallel, config, storage, prepared, plan, baseline, model,
                                                   backbone, weights[baseline], device, hardware)
                groups.extend(entries)
                costs.append(cost)
            checks = run_feature_checks(parallel, config, storage, prepared, pairs, backbones, weights, device)
    finally:
        get_reusable_executor().shutdown(wait=True)
    label_order = sorted({row['label'] for row in prepared.records})
    results = {'config': asdict(config), 'run_id': run_id, 'dataset_id': prepared.dataset_id,
               'selection_id': prepared.selection_id, 'episode_source': prepared.provenance,
               'classes': [CLASSES[label] for label in label_order], 'backbones': backbones,
               'model_info': model_metadata(config, costs, backbones, weights),
               'groups': collect_results(storage, groups), 'feature_checks': checks,
               'labels': label_usage(prepared.episodes, config.shots), 'costs': costs,
               'environment': environment(), 'device': str(device), 'hardware': hardware,
               'finished_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    write_json(output / 'results.json', results)
    print(f'\nFinished. Results: {output / "results.json"}', flush=True)
    return {'output': str(output), 'results_path': str(output / 'results.json')}
