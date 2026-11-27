from __future__ import annotations

import csv
import logging
import pathlib
import shutil

from joblib import dump, load
from numpy import asarray, int64, ndarray
from sklearn.model_selection import LeaveOneGroupOut

from cognitodraw_model.logic.data import (
    METADATA_FIELDS,
    PREPROCESSING,
    TASKS,
    file_hash,
    load_prepared,
    metadata_matrix,
    preprocess_image,
    read_final_frame,
    read_json,
    write_json,
)
from cognitodraw_model.logic.experiments.backbones import (
    encode,
    encoder_spec,
    experimental_features,
    load_backbone,
    source_hashes,
)
from cognitodraw_model.logic.experiments.tuning import tune_classifier
from cognitodraw_model.logic.facades import (
    classification_metrics,
    held_out_predictions,
    write_report,
)
from cognitodraw_model.logic.facades import predict as predict_baseline
from cognitodraw_model.logic.model import feature_variants, runtime_versions

LOGGER = logging.getLogger(__name__)


def require_new_output(output: pathlib.Path) -> None:
    if output.exists():
        raise ValueError(
            f'Output directory already exists; choose a new experiment output: {output}'
        )


def nested_predictions(
    rows: list[dict],
    features: ndarray,
    image_count: int,
    context: str,
) -> tuple[list[int], list[float], list[dict]]:
    labels = asarray([row['label'] for row in rows], dtype=int64)
    groups = asarray([row['sessionId'] for row in rows])
    predictions = [0] * len(rows)
    scores = [0.0] * len(rows)
    searches = []
    splitter = LeaveOneGroupOut()
    for fold, (train, valid) in enumerate(splitter.split(features, labels, groups), start=1):
        LOGGER.info(f'{context}: outer fold {fold}/{splitter.get_n_splits(groups=groups)}')
        classifier, search = tune_classifier(features[train], labels[train], image_count)
        positive = list(classifier.classes_).index(1)
        predicted = classifier.predict(features[valid])
        probabilities = classifier.predict_proba(features[valid])[:, positive]
        for index, label, score in zip(valid, predicted, probabilities, strict=True):
            predictions[index], scores[index] = int(label), float(score)
        searches.append(
            {
                'held_out_sessions': sorted(set(groups[valid].tolist())),
                'training_record_ids': [rows[index]['id'] for index in train],
                **search,
            }
        )
    return predictions, scores, searches


def read_baseline(directory: pathlib.Path | None, manifest: dict) -> dict | None:
    if directory is None:
        return None
    evaluation = read_json(directory / 'evaluation.json')
    for key in ('dataset_fingerprint', 'label_fingerprint'):
        if evaluation.get(key) != manifest[key]:
            raise ValueError(f'Baseline comparison has a different {key}')
    sessions = sorted({row['sessionId'] for row in manifest['rows']})
    if evaluation.get('held_out_sessions') != sessions:
        raise ValueError('Baseline comparison has different held-out sessions')
    return read_json(directory / 'metrics.json')


def write_experimental_report(
    output: pathlib.Path,
    experiment: str,
    metrics: dict,
    predictions: list[dict],
    baseline: dict | None,
) -> None:
    write_report(output, metrics, predictions)
    path = output / 'report.md'
    lines = [
        path.read_text(),
        '## Experiment',
        '',
        f'Profile: `{experiment}`.',
        '',
        'Regularization and optional whitened PCA were selected inside each outer training set.',
        'Inner selection maximized balanced accuracy. No outer labels selected hyperparameters.',
        'Per-fold selections and complete candidate scores are in `search_results.json`.',
        'Encoder comparison is descriptive; no automatic winning model is promoted.',
        '',
    ]
    if baseline is not None:
        lines.extend(
            [
                '## Primary model comparison',
                '',
                '| Task | Original balanced accuracy | Experimental balanced accuracy |',
                '| --- | ---: | ---: |',
            ]
        )
        for task in TASKS:
            old = baseline[task]['combined']['balanced_accuracy']
            new = metrics[task]['combined']['balanced_accuracy']
            lines.append(f'| {task} | {old:.3f} | {new:.3f} |')
    path.write_text('\n'.join(lines) + '\n')


def evaluate(
    directory: pathlib.Path,
    cache: pathlib.Path,
    output: pathlib.Path,
    device_name: str,
    experiment: str,
    baseline_evaluation: pathlib.Path | None = None,
) -> dict:
    require_new_output(output)
    manifest = load_prepared(directory)
    baseline = read_baseline(baseline_evaluation, manifest)
    images, encoder_directory, spec = experimental_features(
        directory,
        manifest,
        cache,
        experiment,
        device_name,
    )
    metrics, searches, predictions = {}, {}, []
    for task in TASKS:
        indices = [i for i, row in enumerate(manifest['rows']) if row['taskType'] == task]
        rows = [manifest['rows'][index] for index in indices]
        variants = feature_variants(images[indices], metadata_matrix(rows))
        variants['majority'] = variants['metadata_only']
        metrics[task], searches[task] = {}, {}
        for variant, features in variants.items():
            if variant == 'majority':
                predicted, scores = held_out_predictions(rows, features, variant)
            else:
                image_count = 0 if variant == 'metadata_only' else spec['dimension']
                predicted, scores, selections = nested_predictions(
                    rows,
                    features,
                    image_count,
                    f'{experiment}/{task}/{variant}',
                )
                searches[task][variant] = selections
            metrics[task][variant] = classification_metrics(
                [row['label'] for row in rows],
                predicted,
                scores,
            )
            for row, predicted_label, score in zip(rows, predicted, scores, strict=True):
                predictions.append(
                    {
                        **{key: row[key] for key in ('id', 'sessionId', 'taskType', 'label')},
                        'variant': variant,
                        'predicted_label': predicted_label,
                        'positive_score': score,
                    }
                )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'metrics.json', metrics)
    write_json(output / 'search_results.json', searches)
    write_json(
        output / 'evaluation.json',
        {
            'schema_version': 2,
            'experiment': experiment,
            'encoder': spec,
            'encoder_sha256': file_hash(encoder_directory / 'encoder.pt'),
            'source_sha256': source_hashes(encoder_directory),
            'dataset_fingerprint': manifest['dataset_fingerprint'],
            'label_fingerprint': manifest['label_fingerprint'],
            'versions': runtime_versions(),
            'method': 'nested_leave_one_session_out',
            'primary_model': 'combined',
            'held_out_sessions': sorted({row['sessionId'] for row in manifest['rows']}),
        },
    )
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    if baseline is not None:
        write_json(output / 'comparison.json', {'baseline': baseline, 'experimental': metrics})
    write_experimental_report(output, experiment, metrics, predictions, baseline)
    return {'experiment': experiment, 'metrics': metrics, 'output': str(output)}


def train(
    directory: pathlib.Path,
    cache: pathlib.Path,
    output: pathlib.Path,
    device_name: str,
    experiment: str,
) -> dict:
    require_new_output(output)
    manifest = load_prepared(directory)
    images, encoder_directory, spec = experimental_features(
        directory,
        manifest,
        cache,
        experiment,
        device_name,
    )
    models, searches, class_counts = {}, {}, {}
    for task in TASKS:
        indices = [i for i, row in enumerate(manifest['rows']) if row['taskType'] == task]
        rows = [manifest['rows'][index] for index in indices]
        labels = asarray([row['label'] for row in rows], dtype=int64)
        features = feature_variants(images[indices], metadata_matrix(rows))['combined']
        LOGGER.info(f'Selecting final {experiment}/{task} classifier on all participants')
        models[task], searches[task] = tune_classifier(features, labels, spec['dimension'])
        class_counts[task] = {str(label): int((labels == label).sum()) for label in (0, 1)}
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(encoder_directory / 'encoder.pt', output / 'encoder.pt')
    if experiment == 'dinov2-tuned':
        shutil.copytree(
            encoder_directory / 'encoder_source',
            output / 'encoder_source',
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'),
        )
    for task, classifier in models.items():
        dump(classifier, output / f'{task}.joblib')
    write_json(output / 'training_searches.json', searches)
    hashes = source_hashes(output)
    for name in ('encoder.pt', 'clock.joblib', 'cube.joblib', 'training_searches.json'):
        hashes[name] = file_hash(output / name)
    write_json(
        output / 'manifest.json',
        {
            'schema_version': 2,
            'experiment': experiment,
            'encoder': spec,
            'dataset_fingerprint': manifest['dataset_fingerprint'],
            'label_fingerprint': manifest['label_fingerprint'],
            'preprocessing': PREPROCESSING,
            'metadata_fields': METADATA_FIELDS,
            'versions': runtime_versions(),
            'sha256': hashes,
            'selection': {task: search['selected'] for task, search in searches.items()},
            'training_counts': class_counts,
            'label_meaning': {'0': 'no impairment indicated', '1': 'impairment indicated'},
            'label_source': 'comment-derived participant labels; not confirmed diagnoses',
        },
    )
    return {'experiment': experiment, 'tasks': list(models), 'output': str(output)}


def predict(
    models: pathlib.Path,
    task: str,
    image_path: pathlib.Path,
    metadata: dict,
    device_name: str,
    experiment: str | None = None,
) -> dict:
    manifest = read_json(models / 'manifest.json')
    if manifest.get('schema_version') == 1:
        if experiment not in (None, 'baseline'):
            raise ValueError('Requested experiment does not match the baseline artifact')
        return predict_baseline(models, task, image_path, metadata, device_name)
    if manifest.get('schema_version') != 2:
        raise ValueError('Unsupported model artifact schema')
    stored = manifest.get('experiment')
    spec = encoder_spec(stored)
    if experiment is not None and experiment != stored:
        raise ValueError('Requested experiment does not match the model artifact')
    if task not in TASKS or manifest.get('encoder') != spec:
        raise ValueError('Task or encoder identity does not match the model artifact')
    if manifest.get('metadata_fields') != list(METADATA_FIELDS):
        raise ValueError('Model metadata fields do not match this implementation')
    if (
        manifest.get('preprocessing') != PREPROCESSING
        or manifest.get('versions') != runtime_versions()
    ):
        raise ValueError('Model preprocessing or runtime versions do not match')
    for name, expected in manifest['sha256'].items():
        if file_hash(models / name) != expected:
            raise ValueError(f'Model artifact changed: {name}')
    meta = metadata_matrix([metadata])
    encoder = load_backbone(models, stored, device_name, allow_download=False)
    image = preprocess_image(read_final_frame(image_path), task)
    features = feature_variants(encode(encoder, image, spec).reshape(1, -1), meta)['combined']
    classifier = load(models / f'{task}.joblib')
    positive = list(classifier.classes_).index(1)
    return {
        'task': task,
        'label': int(classifier.predict(features)[0]),
        'positive_score': float(classifier.predict_proba(features)[0, positive]),
    }
