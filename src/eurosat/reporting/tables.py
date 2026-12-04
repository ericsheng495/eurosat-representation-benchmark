"""The report tables T1-T5 (figure_n_table_sug.md). Each returns (table to read, numbers for CSV)."""
import pandas as pd

from ..config import (AUGMENTATION_METHODS, BASELINE_LABELS, EMBEDDING_DIMENSIONS,
                      MODEL_LABELS, MODEL_PRETRAINING, MODEL_ROLES, TRAINED_BASELINES)
from .analysis import MissingData, baselines_in, conditions_in, gains, models_in, shots_in
from .style import METHOD_LABELS


def _interval(value, low, high, signed=False):
    form = '+.1f' if signed else '.1f'
    value, low, high = (round(v, 1) + 0.0 for v in (value, low, high))  # Avoid "-0.0".
    return format(value, form) if pd.isna(low) else f'{value:{form}} [{low:{form}}, {high:{form}}]'


def t1_main_results(results):
    """Accuracy (%) per baseline, model and shot without augmentation, with Macro-F1."""
    accuracy, f1 = results.summary(), results.summary('macro_f1')
    accuracy, f1 = accuracy[accuracy.condition == 'none'], f1[f1.condition == 'none']
    numbers = accuracy.merge(f1[['baseline', 'model', 'shots', 'mean']].rename(columns={'mean': 'macro_f1'}),
                             on=['baseline', 'model', 'shots']).drop(columns='condition')
    numbers = numbers.rename(columns={'mean': 'accuracy'})
    rows = []
    for baseline in baselines_in(results):
        for model in models_in(results):
            row = {'Baseline': BASELINE_LABELS[baseline], 'Model': MODEL_LABELS[model]}
            for shot in shots_in(results):
                match = numbers[(numbers.baseline == baseline) & (numbers.model == model) & (numbers.shots == shot)]
                if len(match):
                    r = match.iloc[0]
                    row[f'{shot}-shot accuracy (%)'] = _interval(r.accuracy, r.ci_low, r.ci_high)
                    row[f'{shot}-shot Macro-F1 (%)'] = f'{r.macro_f1:.1f}'
            rows.append(row)
    return pd.DataFrame(rows).set_index(['Baseline', 'Model']), numbers


def t5_many_label_check(results):
    """Few labels against all development labels, and how many directions the embeddings use."""
    checks = results.meta.get('feature_checks')
    if not checks:
        raise MissingData('needs a results file with the many-label check (rerun Section 5)')
    shot = max(shots_in(results))
    few = results.summary()
    few = few[(few.condition == 'none') & (few.shots == shot)].set_index(['baseline', 'model'])
    top, train = checks[0]['top_directions'], checks[0]['train_images']
    rows, numbers = [], []
    for baseline in baselines_in(results):
        for model in models_in(results):
            check = next((c for c in checks if c['baseline'] == baseline and c['model'] == model), None)
            if check is None:
                continue
            r = few.loc[(baseline, model)] if (baseline, model) in few.index else None
            dimensions, share = check['effective_dimensions'], check['top_variance_share']
            scalars = {k: v for k, v in check.items() if k not in ('baseline', 'model') and not isinstance(v, list)}
            numbers.append({'baseline': baseline, 'model': model, 'shots': shot,
                            'few_shot_accuracy': r['mean'] if r is not None else None, **scalars})
            rows.append({'Baseline': BASELINE_LABELS[baseline], 'Model': MODEL_LABELS[model],
                         f'{shot}-shot accuracy (%)': (_interval(r['mean'], r.ci_low, r.ci_high)
                                                       if r is not None else '—'),
                         f'All {train:,} development labels (%)': f'{check["probe_accuracy"] * 100:.1f}',
                         'Effective dimensions': f'{dimensions:.1f}' if dimensions is not None else '—',
                         f'Variance in top {top} directions (%)': f'{share * 100:.0f}' if share is not None else '—'})
    return pd.DataFrame(rows).set_index(['Baseline', 'Model']), pd.DataFrame(numbers)


def _embedding_measurement(cost):
    """New results keep the measurement under embedding_reference; older results.json files stored it directly."""
    if 'embedding_reference' in cost:
        return cost['embedding_reference']
    return cost if cost.get('computed_seconds') else None


def _training_columns(baseline, record):
    """T2 numbers and display columns for one trained baseline; record is None when it did not run."""
    label, record = BASELINE_LABELS[baseline], record or {}
    rate, val, test = record.get('chosen_learning_rate'), record.get('val_accuracy'), record.get('test_accuracy')
    minutes = sum(run['minutes'] for run in record.get('runs', [])) or None
    edge = ' (edge)' if record.get('learning_rate_at_edge') else ''
    numbers = {f'{baseline}_learning_rate': rate, f'{baseline}_learning_rate_at_edge': bool(edge),
               f'{baseline}_val_accuracy': val, f'{baseline}_test_accuracy': test, f'{baseline}_minutes': minutes}
    display = {f'{label} learning rate': f'{rate:g}{edge}' if record else '—',
               f'{label} val / test, 6 classes (%)': f'{val * 100:.1f} / {test * 100:.1f}' if record else '—',
               f'{label} training (min)': f'{minutes:.0f}' if minutes else '—'}
    return numbers, display


def t2_models(results):
    """Model size, compute cost (embeddings, classifiers, GPU memory) and the base-class training outcome.

    Uses only what results.json saved. Costs come from the pretrained backbone, or from another baseline
    when pretrained has no embedding measurement.
    """
    trained = [baseline for baseline in TRAINED_BASELINES if baseline in results.meta['config']['baselines']]
    rows, numbers = [], []
    for model in models_in(results):
        costs = sorted((c for c in results.meta.get('costs', []) if c['model'] == model),
                       key=lambda cost: cost['baseline'] != 'pretrained')
        timed = next((cost for cost in costs if _embedding_measurement(cost)), costs[0] if costs else {})
        measurement = _embedding_measurement(timed) or {}
        info = results.meta.get('model_info', {}).get(model, {})
        parameters = info.get('parameters') or next((cost['parameters'] for cost in costs if cost.get('parameters')),
                                                    None)
        speed = (measurement['computed_images'] / measurement['computed_seconds']
                 if measurement.get('computed_seconds') else None)
        memory = (measurement.get('embedding_memory') or {}).get('cuda_peak_allocated_bytes')
        source = timed.get('embedding_reference_source', 'legacy measurement') if measurement else None
        hardware = measurement.get('context', {}).get('hardware')
        number = {'model': model, 'parameters_millions': parameters / 1e6 if parameters else None,
                  'embedding_dim': info.get('embedding_dim', EMBEDDING_DIMENSIONS[model]),
                  'embedding_measurement_source': source,
                  'embedding_measured_images': measurement.get('computed_images'),
                  'embedding_measurement_scope': (measurement.get('scope', 'unrecorded (legacy measurement)')
                                                  if measurement else None),
                  'embedding_hardware': hardware,
                  'classifier_scope': timed.get('classifier_scope', 'unrecorded (legacy measurement)'),
                  'images_per_second': speed, 'classifier_fits': timed.get('fits'),
                  'classifier_fit_seconds': timed.get('fit_seconds'),
                  'peak_gpu_memory_gb': memory / 1e9 if memory else None}
        row = {'Model': MODEL_LABELS[model], 'Type': MODEL_ROLES[model], 'Pretraining': MODEL_PRETRAINING[model],
               'Params (M)': f'{number["parameters_millions"]:.1f}' if parameters else '—',
               'Embedding': number['embedding_dim'],
               'Embedding measurement': source or '—',
               'Measured on': hardware or '—',
               'Measured images': f'{measurement["computed_images"]:,}' if measurement else '—',
               'Images / s': f'{speed:,.0f}' if speed else '—',
               'Classifier fitting (s)': (f'{number["classifier_fit_seconds"]:,.0f}'
                                          if number['classifier_fits'] else '—'),
               'Peak GPU memory (GB)': f'{number["peak_gpu_memory_gb"]:.1f}' if memory else '—'}
        for baseline in trained:
            training_numbers, display = _training_columns(baseline, info.get('training', {}).get(baseline))
            number.update(training_numbers)
            row.update(display)
        numbers.append(number)
        rows.append(row)
    return pd.DataFrame(rows).set_index('Model'), pd.DataFrame(numbers)


def t3_preferred_augmentation(results):
    """Per baseline, model and shot: the single method chosen on development episodes, checked on test."""
    methods = [m for m in AUGMENTATION_METHODS if m in conditions_in(results)]
    if not methods:
        raise MissingData('needs track 3')
    dev = results.groups.set_index(['baseline', 'model', 'condition', 'shots'])['dev_accuracy']
    test = gains(results, methods).set_index(['condition', 'baseline', 'model', 'shots'])
    rows, numbers = [], []
    for baseline in baselines_in(results):
        for model in models_in(results):
            for shot in shots_in(results):
                if (baseline, model, 'none', shot) not in dev.index:
                    continue
                reference = dev[(baseline, model, 'none', shot)]
                scores = {method: dev[(baseline, model, method, shot)] for method in methods
                          if (baseline, model, method, shot) in dev.index}
                if not scores:
                    continue
                best = max(scores, key=lambda method: (scores[method], -methods.index(method)))
                chosen = best if scores[best] > reference else 'none'
                number = {'baseline': baseline, 'model': model, 'shots': shot, 'method': chosen,
                          'dev_gain': (scores[best] - reference) * 100 if chosen != 'none' else None}
                row = {'Baseline': BASELINE_LABELS[baseline], 'Model': MODEL_LABELS[model], 'Shots': shot,
                       'Dev-selected method': METHOD_LABELS.get(chosen, 'none (no method beat no augmentation)')}
                if chosen == 'none':
                    row.update({'Dev gain (pp)': '—', 'Test gain (pp) [95% CI]': '—',
                                'Episodes with no gain': '—'})
                else:
                    r = test.loc[(chosen, baseline, model, shot)]
                    number.update(test_gain=r.difference, ci_low=r.ci_low, ci_high=r.ci_high,
                                  share_not_better=r.share_not_better)
                    row.update({'Dev gain (pp)': f'{number["dev_gain"]:+.1f}',
                                'Test gain (pp) [95% CI]': _interval(r.difference, r.ci_low, r.ci_high, signed=True),
                                'Episodes with no gain': f'{r.share_not_better * 100:.0f}%'})
                rows.append(row)
                numbers.append(number)
    return pd.DataFrame(rows).set_index(['Baseline', 'Model', 'Shots']), pd.DataFrame(numbers)


def t4_labels_used(results):
    """Labeled images by role. The shot budget fits each classifier; development labels only choose settings."""
    usage = results.meta.get('labels')
    if not usage:
        raise MissingData('needs a results file that records label use (rerun Section 5)')
    rows, numbers = [], []
    for k in [*map(str, shots_in(results)), 'all']:
        dev, test = usage['dev'][k], usage['test'][k]
        rows.append({'Labels': f'{k}-shot' if k != 'all' else 'All shots',
                     'Train (per classifier)': (f'{test["support_per_episode"]} support images'
                                                if k != 'all' else '—'),
                     'Choose settings': f'{dev["distinct_images"]:,} development images, {dev["episodes"]} episodes',
                     'Score only': f'{test["distinct_query"]:,} test images, {test["episodes"]} episodes'})
        numbers += [{'shots': k, 'phase': phase, **usage[phase][k]} for phase in ['dev', 'test']]
    records = [record for info in results.meta.get('model_info', {}).values()
               for record in info.get('training', {}).values()]
    if records:
        images = records[0]['images']  # Both trained baselines use the same base-class images.
        trained = [BASELINE_LABELS[b] for b in TRAINED_BASELINES if any(r['baseline'] == b for r in records)]
        rows.append({'Labels': f'Training on the 6 base classes ({", ".join(trained)})',
                     'Train (per classifier)': f'{images["train"]:,} train images',
                     'Choose settings': f'{images["val"]:,} val images (learning rate, epoch)',
                     'Score only': f'{images["test"]:,} test images (a check)'})
        numbers.append({'shots': 'base-class training', 'phase': 'base classes', **images})
    return pd.DataFrame(rows).set_index('Labels'), pd.DataFrame(numbers)
