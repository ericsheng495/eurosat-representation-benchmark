"""Check the shared splits_manifest.json against the images, then pick the episodes this run uses."""
from dataclasses import dataclass
import json
from pathlib import Path

from ..cache import digest_file, key, write_json
from ..config import BASE_CLASSES, CLASSES, NOVEL_CLASSES
from .data import load_source


# What validate_manifest checks; it raises on the first failure, so a returned manifest passed them all.
MANIFEST_CHECKS = ['Class order, shot budgets and query count',
                   'Full image coverage and unique pool membership',
                   'Development/test filename and decoded-pixel isolation',
                   'Support/query separation in every committed episode']


@dataclass
class ValidatedManifest:
    payload: dict
    sha256: str
    pools: list
    episode_counts: list


@dataclass
class EpisodeData:
    root: Path
    records: list
    split: dict
    dataset_id: str
    episodes: dict
    provenance: dict
    selection_id: str
    audit_dir: Path


def validate_manifest(path, source):
    """Check every listed file and episode, including those outside a smoke run."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Copy the committed splits_manifest.json to {path}')

    saved = json.loads(path.read_text(encoding='utf-8'))
    meta = saved['meta']
    if meta['base_classes'] != BASE_CLASSES or meta['novel_classes'] != NOVEL_CLASSES:
        raise ValueError('Manifest class membership/order differs from this project')
    if meta['shots'] != [1, 5, 10] or meta['n_query'] != 15:
        raise ValueError('Expected 1/5/10-shot episodes and 15 queries per class')

    inventory = {name: {} for name in CLASSES}
    for row in source.records:
        cls, filename = row['path'].split('/', 1)
        inventory[cls][filename] = row['pixels_sha256']

    pools, rows, counts = {}, [], []
    for cls in CLASSES:
        names = ['train', 'val', 'test'] if cls in BASE_CLASSES else ['dev_pool', 'test_pool']
        group = saved['base'] if cls in BASE_CLASSES else saved['novel']
        used = set()

        for name in names:
            filenames = group[name][cls]
            members = set(filenames)
            if len(members) != len(filenames):
                raise ValueError(f'Duplicate filenames in {cls}/{name}')
            if members - inventory[cls].keys():
                raise ValueError(f'Missing or deduplicated files in {cls}/{name}')
            if used & members:
                raise ValueError(f'Image overlap between pools for {cls}')

            used.update(members)
            pools[cls, name] = members
            rows.append({'class': cls, 'role': 'base (training)' if cls in BASE_CLASSES else 'novel (evaluated)',
                         'pool': name, 'images': len(members)})

        if used != set(inventory[cls]):
            raise ValueError(f'Manifest does not cover the validated source images for {cls}')

    dev_pixels = {inventory[c][f] for c in NOVEL_CLASSES for f in pools[c, 'dev_pool']}
    test_pixels = {inventory[c][f] for c in NOVEL_CLASSES for f in pools[c, 'test_pool']}
    if dev_pixels & test_pixels:
        raise ValueError('Decoded pixels overlap between novel development and test pools')

    for phase, pool in [('dev', 'dev_pool'), ('test', 'test_pool')]:
        for shots in meta['shots']:
            episodes = saved['episodes'][phase][f'{shots}shot']
            if not episodes:
                raise ValueError(f'Empty {phase}/{shots}-shot episode list')

            for number, episode in enumerate(episodes):
                if set(episode) != set(NOVEL_CLASSES):
                    raise ValueError(f'{phase}/{shots}/{number}: expected four novel classes')
                for cls, parts in episode.items():
                    support, query = parts['support'], parts['query']
                    if (len(support) != shots or len(set(support)) != shots or
                            len(query) != meta['n_query'] or len(set(query)) != meta['n_query'] or
                            set(support) & set(query) or not set(support + query) <= pools[cls, pool]):
                        raise ValueError(f'{phase}/{shots}/{number}/{cls}: invalid support/query assignments')

            counts.append({'phase': phase, 'shots': shots, 'episodes': len(episodes),
                           'support_per_episode': len(NOVEL_CLASSES) * shots,
                           'query_per_episode': len(NOVEL_CLASSES) * meta['n_query']})

    return ValidatedManifest(saved, digest_file(path), rows, counts)


def select_episodes(source, validated, config, storage):
    """Resolve committed filenames to stable record indices; never resample or rewrite splits."""
    saved = validated.payload
    if config.seed != saved['meta']['seed']:
        raise ValueError('Use the seed recorded in the committed manifest')

    selected, referenced = {}, set()
    for phase, limit in [('dev', 2 if config.mode == 'smoke' else None), ('test', config.trials)]:
        selected[phase] = {}
        for shots in config.shots:
            episodes = saved['episodes'][phase][f'{shots}shot']
            if limit and not 1 <= limit <= len(episodes):
                raise ValueError('Requested episode count exceeds the committed manifest')
            selected[phase][str(shots)] = episodes[:limit]
            for episode in selected[phase][str(shots)]:
                for cls, parts in episode.items():
                    for name in parts['support'] + parts['query']:
                        referenced.add(f'{cls}/{name}')

    available = {row['path']: row for row in source.records}
    records = [available[name] for name in sorted(referenced)]
    lookup = {row['path']: i for i, row in enumerate(records)}

    def indices(episode, role):
        return [lookup[f'{cls}/{name}'] for cls in NOVEL_CLASSES for name in episode[cls][role]]

    episodes = {}
    for phase, groups in selected.items():
        episodes[phase] = {}
        for shots, items in groups.items():
            episodes[phase][shots] = [{'support': indices(ep, 'support'), 'query': indices(ep, 'query')}
                                      for ep in items]
    split = {}
    for phase, groups in episodes.items():
        image_indices = set()
        for items in groups.values():
            for episode in items:
                image_indices.update(episode['support'])
                image_indices.update(episode['query'])
        split[phase] = sorted(image_indices)
    provenance = {'sha256': validated.sha256, 'dev_episodes': len(next(iter(episodes['dev'].values()))),
                  'test_episodes': config.trials, 'query_per_class': saved['meta']['n_query']}
    dataset_id = key({'source_dataset': source.source_id, 'manifest': validated.sha256, 'records': records})
    selection = selection_id(config)
    audit_dir = Path(storage) / 'cache/data-audits' / validated.sha256 / selection
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(audit_dir / 'audit.json', {
        'archive_sha256': source.archive_sha256, 'manifest_sha256': validated.sha256,
        'source_integrity': source.integrity, 'class_inventory': source.inventory, 'pool_counts': validated.pools,
        'episode_counts': validated.episode_counts, 'checks': MANIFEST_CHECKS, 'selection': provenance,
        'selected_unique_images': len(records)})
    write_json(audit_dir / 'selected-records.json', records)
    write_json(audit_dir / 'selected-episodes.json', episodes)

    return EpisodeData(root=source.root, records=records, split=split, dataset_id=dataset_id,
                       episodes=episodes, provenance=provenance, selection_id=selection, audit_dir=audit_dir)


def selection_id(config):
    """Identifies which episodes a run uses (smoke or full, how many, which shots)."""
    return key({'mode': config.mode, 'seed': config.seed, 'shots': config.shots, 'trials': config.trials})


def prepare_manifest_data(storage, scratch, config, path):
    config.validate()
    source = load_source(storage, scratch)
    validated = validate_manifest(path, source)
    return select_episodes(source, validated, config, storage)
