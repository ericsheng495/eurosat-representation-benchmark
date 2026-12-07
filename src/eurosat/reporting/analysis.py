"""Result selection and paired gains shared by figures and tables."""
import pandas as pd

from ..config import BASELINES, MODEL_IDS


class MissingData(Exception):
    """The run does not contain the data needed by a report item."""


def baselines_in(results):
    present = set(results.groups['baseline'].astype(str))
    return [baseline for baseline in BASELINES if baseline in present]


def models_in(results):
    present = set(results.groups['model'].astype(str))
    return [model for model in MODEL_IDS if model in present]


def shots_in(results):
    return sorted(set(results.groups['shots']))


def conditions_in(results):
    return set(results.groups['condition'])


def episodes_in(results):
    return int(results.groups['episodes'].max())


def gains(results, conditions, metric='accuracy'):
    """Paired gain over no augmentation, in percentage points."""
    frames = []
    for condition in conditions:
        frame = results.paired({'condition': condition}, {'condition': 'none'}, metric)
        frame.insert(0, 'condition', condition)
        frames.append(frame)
    return pd.concat(frames) if frames else pd.DataFrame()
