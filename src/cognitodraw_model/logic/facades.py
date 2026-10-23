from __future__ import annotations

import csv
import logging
import pathlib
import shutil

from joblib import dump, load
from numpy import asarray, int64, ndarray
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut

from cognitodraw_model.logic.data import (
    METADATA_FIELDS,
    PREPROCESSING,
    TASKS,
    file_hash,
    load_prepared,
    metadata_matrix,
    prepare_dataset,
    preprocess_image,
    read_final_frame,
    read_json,
    write_json,
)
from cognitodraw_model.logic.model import (
    WEIGHTS,
    encode_image,
    feature_variants,
    fit_classifier,
    image_features,
    load_encoder,
    runtime_versions,
)

LOGGER = logging.getLogger(__name__)


def prepare(csv_path: pathlib.Path, gif_dir: pathlib.Path, output: pathlib.Path) -> dict:
    return prepare_dataset(csv_path, gif_dir, output)


def held_out_predictions(
    rows: list[dict],
    features: ndarray,
    variant: str,
) -> tuple[list[int], list[float]]:
    labels = asarray([row['label'] for row in rows], dtype=int64)
    groups = asarray([row['sessionId'] for row in rows])
    predictions = [0] * len(rows)
    scores = [0.0] * len(rows)
    for train_indices, test_indices in LeaveOneGroupOut().split(features, labels, groups):
        if len(set(labels[train_indices])) != 2:
            raise ValueError(
                'Every training fold needs both classes; collect more labeled participants'
            )
        if variant == 'majority':
            classifier = DummyClassifier(strategy='most_frequent').fit(
                features[train_indices],
                labels[train_indices],
            )
        else:
            classifier = fit_classifier(features[train_indices], labels[train_indices])
        positive = list(classifier.classes_).index(1)
        fold_predictions = classifier.predict(features[test_indices])
        fold_scores = classifier.predict_proba(features[test_indices])[:, positive]
        for index, predicted, score in zip(
            test_indices, fold_predictions, fold_scores, strict=True
        ):
            predictions[index] = int(predicted)
            scores[index] = float(score)
    return predictions, scores


def classification_metrics(labels: list[int], predicted: list[int], scores: list[float]) -> dict:
    return {
        'accuracy': float(accuracy_score(labels, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, predicted)),
        'sensitivity': float(recall_score(labels, predicted, pos_label=1, zero_division=0)),
        'specificity': float(recall_score(labels, predicted, pos_label=0, zero_division=0)),
        'roc_auc': float(roc_auc_score(labels, scores)),
        'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def write_report(output: pathlib.Path, metrics: dict, predictions: list[dict]) -> None:
    lines = [
        '# Cognitodraw evaluation',
        '',
        'Leave-one-session-out predictions; each session is one participant in this dataset.',
        'Labels were inferred from narrative drawing assessments, not independent diagnoses.',
        'Scores are uncalibrated classifier outputs. The primary model is combined.',
        'Baselines are descriptive; no model or threshold was selected using these results.',
        'This small pilot cannot establish clinical performance or generalization.',
        '',
        '| Task | Inputs | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for task, variants in metrics.items():
        for variant, result in variants.items():
            lines.append(
                f'| {task} | {variant} | {result["balanced_accuracy"]:.3f} | '
                f'{result["sensitivity"]:.3f} | {result["specificity"]:.3f} | '
                f'{result["roc_auc"]:.3f} |',
            )
    for task in TASKS:
        matrix = metrics[task]['combined']['confusion_matrix']
        errors = [
            row['id']
            for row in predictions
            if row['taskType'] == task
            and row['variant'] == 'combined'
            and row['label'] != row['predicted_label']
        ]
        lines.extend(
            [
                '',
                f'## {task}: primary model',
                '',
                '| Actual / predicted | 0 | 1 |',
                '| --- | ---: | ---: |',
                f'| 0 | {matrix[0][0]} | {matrix[0][1]} |',
                f'| 1 | {matrix[1][0]} | {matrix[1][1]} |',
                '',
                f'Misclassified record IDs: {", ".join(errors) if errors else "none"}.',
            ]
        )
    (output / 'report.md').write_text('\n'.join(lines) + '\n')


def evaluate(
    directory: pathlib.Path,
    cache: pathlib.Path,
    output: pathlib.Path,
    device_name: str,
) -> dict:
    manifest = load_prepared(directory)
    images, _ = image_features(directory, manifest, cache, device_name)
    metrics = {}
    predictions = []
    for task in TASKS:
        indices = [i for i, row in enumerate(manifest['rows']) if row['taskType'] == task]
        rows = [manifest['rows'][i] for i in indices]
        variants = feature_variants(images[indices], metadata_matrix(rows))
        variants['majority'] = variants['metadata_only']
        metrics[task] = {}
        for variant, features in variants.items():
            LOGGER.info(f'Evaluating {task} / {variant} on {len(rows)} participants')
            predicted, scores = held_out_predictions(rows, features, variant)
            metrics[task][variant] = classification_metrics(
                [row['label'] for row in rows],
                predicted,
                scores,
            )
            for row, label, score in zip(rows, predicted, scores, strict=True):
                predictions.append(
                    {
                        **{key: row[key] for key in ('id', 'sessionId', 'taskType', 'label')},
                        'variant': variant,
                        'predicted_label': label,
                        'positive_score': score,
                    }
                )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'metrics.json', metrics)
    write_json(
        output / 'evaluation.json',
        {
            'dataset_fingerprint': manifest['dataset_fingerprint'],
            'label_fingerprint': manifest['label_fingerprint'],
            'versions': runtime_versions(),
            'method': 'leave_one_session_out',
            'primary_model': 'combined',
            'held_out_sessions': sorted({row['sessionId'] for row in manifest['rows']}),
        },
    )
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    write_report(output, metrics, predictions)
    return {'metrics': metrics, 'output': str(output)}


def train(
    directory: pathlib.Path,
    cache: pathlib.Path,
    output: pathlib.Path,
    device_name: str,
) -> dict:
    manifest = load_prepared(directory)
    images, checkpoint = image_features(directory, manifest, cache, device_name)
    models = {}
    class_counts = {}
    for task in TASKS:
        indices = [i for i, row in enumerate(manifest['rows']) if row['taskType'] == task]
        rows = [manifest['rows'][i] for i in indices]
        labels = asarray([row['label'] for row in rows], dtype=int64)
        if set(labels) != {0, 1}:
            raise ValueError(f'Task {task} needs both classes')
        features = feature_variants(images[indices], metadata_matrix(rows))['combined']
        models[task] = fit_classifier(features, labels)
        class_counts[task] = {str(label): int((labels == label).sum()) for label in (0, 1)}
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(checkpoint, output / 'encoder.pt')
    for task, classifier in models.items():
        dump(classifier, output / f'{task}.joblib')
    write_json(
        output / 'manifest.json',
        {
            'schema_version': 1,
            'dataset_fingerprint': manifest['dataset_fingerprint'],
            'label_fingerprint': manifest['label_fingerprint'],
            'preprocessing': PREPROCESSING,
            'metadata_fields': METADATA_FIELDS,
            'weights': WEIGHTS.name,
            'versions': runtime_versions(),
            'sha256': {
                name: file_hash(output / name)
                for name in ('encoder.pt', 'clock.joblib', 'cube.joblib')
            },
            'label_meaning': {'0': 'no impairment indicated', '1': 'impairment indicated'},
            'label_source': 'comment-derived participant labels; not confirmed diagnoses',
            'training_counts': class_counts,
        },
    )
    return {'tasks': list(models), 'output': str(output)}


def predict(
    models: pathlib.Path,
    task: str,
    image_path: pathlib.Path,
    metadata: dict,
    device_name: str,
) -> dict:
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    manifest = read_json(models / 'manifest.json')
    if manifest.get('schema_version') != 1:
        raise ValueError('Unsupported model artifact schema')
    if manifest.get('metadata_fields') != list(METADATA_FIELDS):
        raise ValueError('Model metadata fields do not match this implementation')
    if manifest['preprocessing'] != PREPROCESSING or manifest['weights'] != WEIGHTS.name:
        raise ValueError(
            'Model preprocessing or encoder identity does not match this implementation'
        )
    if manifest['versions'] != runtime_versions():
        raise ValueError(
            'Runtime versions differ from training; install the recorded locked environment'
        )
    for filename, expected in manifest['sha256'].items():
        if file_hash(models / filename) != expected:
            raise ValueError(f'Model artifact changed: {filename}')
    metadata_features = metadata_matrix([metadata])
    encoder = load_encoder(models / 'encoder.pt', device_name)
    image = preprocess_image(read_final_frame(image_path), task)
    images = encode_image(encoder, image).reshape(1, -1)
    features = feature_variants(images, metadata_features)['combined']
    classifier = load(models / f'{task}.joblib')
    positive = list(classifier.classes_).index(1)
    return {
        'task': task,
        'label': int(classifier.predict(features)[0]),
        'positive_score': float(classifier.predict_proba(features)[0, positive]),
    }
