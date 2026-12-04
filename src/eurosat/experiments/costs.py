"""Embedding measurements and classifier totals with their measurement scope."""
from datetime import datetime, timezone
import json
import uuid

import numpy as np

from ..cache import key, write_json
from ..runtime import environment
from .embeddings import PREPROCESS

LEGACY = 'legacy'


def measurement_context(backbone, prepared, config, hardware):
    return {'backbone': backbone, 'dataset': prepared.dataset_id, 'selection': prepared.selection_id,
            'augmentation': config.augmentation, 'seed': config.seed, 'preprocess': PREPROCESS,
            'batch_size': config.batch_size, 'workers': config.workers,
            'hardware': hardware, 'environment': environment()}


def measurement_folder(storage, backbone):
    """cache/costs/<backbone key>/. The previous code kept one file per backbone: <backbone key>.json."""
    return storage / 'cache/costs' / key(backbone)


def record_embedding_measurement(storage, context, stats, parameters, memory):
    """Append a measurement of the missing sets actually computed in this extraction."""
    measurement = {'id': uuid.uuid4().hex, 'context': context,
                   'measured_utc': datetime.now(timezone.utc).isoformat(),
                   'scope': 'missing embedding sets computed in this extraction',
                   'parameters': parameters, **stats, 'embedding_memory': memory}
    write_json(measurement_folder(storage, context['backbone']) / f'{measurement["id"]}.json', measurement)
    return measurement


def reference_embedding_measurement(storage, backbone):
    """The measurement to report for a backbone: the one that timed the most images.

    A partial extraction times only a few images, so it never replaces a larger measurement.
    Measurements are not filtered by hardware; each keeps its context so reports can show where it was made.
    """
    folder = measurement_folder(storage, backbone)
    measurements = [json.loads(path.read_text(encoding='utf-8')) for path in folder.glob('*.json')]
    legacy = folder.with_suffix('.json')
    if legacy.is_file():
        measurements.append({**json.loads(legacy.read_text(encoding='utf-8')), 'id': LEGACY, 'context': {},
                             'measured_utc': '', 'scope': 'legacy record: data, settings and hardware unrecorded'})
    return max(measurements, key=lambda m: (m['computed_images'], m['measured_utc']), default=None)


def measurement_source(reference, recorded):
    """Where the reference measurement came from, relative to this execution."""
    if reference is None:
        return None
    if recorded is not None and reference['id'] == recorded['id']:
        return 'this execution'
    return 'earlier execution (legacy record)' if reference['id'] == LEGACY else 'earlier execution'


def classifier_totals(storage, groups):
    """Sum the selected group files, including groups completed before a resumed run."""
    seconds, fits = 0.0, 0
    hardware = set()
    for group in groups:
        with np.load(storage / group['file']) as saved:
            seconds += float(saved['fit_seconds'])
            fits += int(saved['fits'])
            hardware.add(str(saved['fit_hardware']) if 'fit_hardware' in saved else 'unrecorded (legacy group)')
    return {'fit_seconds': seconds, 'fits': fits, 'classifier_scope': 'all selected result groups',
            'classifier_hardware': sorted(hardware)}
