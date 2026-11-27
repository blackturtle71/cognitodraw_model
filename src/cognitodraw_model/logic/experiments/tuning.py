from __future__ import annotations

import dataclasses
import warnings

from numpy import concatenate, isfinite, logspace, mean, ndarray
from numpy.linalg import matrix_rank
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Полный поиск DINOv2 потребовал до 167 итераций; бюджет 1000 проверен на всех 157922 обучениях.
CLASSIFIER_MAX_ITER = 1000


def regularization_grid() -> list[float]:
    # Диапазон и число значений определены контрактом LogisticRegressionCV; C=1 — текущий baseline.
    count = LogisticRegressionCV().Cs
    return sorted(set(logspace(-4, 4, count).tolist()) | {LogisticRegression().C})


@dataclasses.dataclass(frozen=True)
class InnerFold:
    train_images: ndarray
    valid_images: ndarray
    train_components: ndarray
    valid_components: ndarray
    train_metadata: ndarray
    valid_metadata: ndarray
    train_labels: ndarray
    valid_labels: ndarray
    rank: int


def inner_splits(labels: ndarray) -> list[tuple[ndarray, ndarray]]:
    counts = [int((labels == value).sum()) for value in (0, 1)]
    folds = min(StratifiedKFold().n_splits, min(counts))
    if folds < 2:
        raise ValueError('Nested selection requires at least two training participants per class')
    splitter = StratifiedKFold(n_splits=folds)
    return list(splitter.split(labels, labels))


def project_inner_fold(
    features: ndarray,
    labels: ndarray,
    indices: tuple[ndarray, ndarray],
    image_count: int,
) -> InnerFold:
    train, valid = indices
    train_images, valid_images = features[train, :image_count], features[valid, :image_count]
    train_metadata = features[train, image_count:]
    valid_metadata = features[valid, image_count:]
    train_components, valid_components = train_images, valid_images
    rank = 0
    if image_count:
        scaler = StandardScaler().fit(train_images)
        train_images = scaler.transform(train_images)
        valid_images = scaler.transform(valid_images)
        centered = train_images - train_images.mean(axis=0)
        rank = int(matrix_rank(centered))
        if rank:
            projection = PCA(n_components=rank, whiten=True, svd_solver='full').fit(train_images)
            train_components = projection.transform(train_images)
            valid_components = projection.transform(valid_images)
    if train_metadata.shape[1]:
        scaler = StandardScaler().fit(train_metadata)
        train_metadata = scaler.transform(train_metadata)
        valid_metadata = scaler.transform(valid_metadata)
    return InnerFold(
        train_images,
        valid_images,
        train_components,
        valid_components,
        train_metadata,
        valid_metadata,
        labels[train],
        labels[valid],
        rank,
    )


def fold_features(fold: InnerFold, components: int | None) -> tuple[ndarray, ndarray]:
    train, valid = fold.train_images, fold.valid_images
    if components is not None:
        train, valid = fold.train_components[:, :components], fold.valid_components[:, :components]
    return (
        concatenate((train, fold.train_metadata), axis=1),
        concatenate((valid, fold.valid_metadata), axis=1),
    )


def fit_logistic(features: ndarray, labels: ndarray, regularization: float) -> LogisticRegression:
    classifier = LogisticRegression(C=regularization, max_iter=CLASSIFIER_MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        try:
            classifier.fit(features, labels)
        except ConvergenceWarning as error:
            raise ValueError(f'Classifier did not converge for C={regularization}') from error
    return classifier


def build_pipeline(image_count: int, feature_count: int, selection: dict) -> Pipeline:
    transformers = []
    if image_count:
        steps = [('scale', StandardScaler())]
        if selection['pca_components'] is not None:
            steps.append(
                (
                    'pca',
                    PCA(
                        n_components=selection['pca_components'],
                        whiten=True,
                        svd_solver='full',
                    ),
                )
            )
        transformers.append(('image', Pipeline(steps), slice(0, image_count)))
    if image_count < feature_count:
        transformers.append(('metadata', StandardScaler(), slice(image_count, feature_count)))
    return Pipeline(
        [
            ('preprocess', ColumnTransformer(transformers)),
            ('classifier', LogisticRegression(C=selection['C'], max_iter=CLASSIFIER_MAX_ITER)),
        ]
    )


def fit_selected(features: ndarray, labels: ndarray, image_count: int, selection: dict) -> Pipeline:
    pipeline = build_pipeline(image_count, features.shape[1], selection)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        try:
            pipeline.fit(features, labels)
        except ConvergenceWarning as error:
            raise ValueError(f'Selected classifier did not converge: {selection}') from error
    return pipeline


# Последовательный поиск по малым матрицам не должен создавать вложенный параллелизм BLAS.
@threadpool_limits.wrap(limits=1, user_api='blas')
def tune_classifier(features: ndarray, labels: ndarray, image_count: int) -> tuple[Pipeline, dict]:
    if not isfinite(features).all():
        raise ValueError('Classifier features must be finite')
    splits = inner_splits(labels)
    folds = [project_inner_fold(features, labels, indices, image_count) for indices in splits]
    maximum = min(fold.rank for fold in folds)
    dimensions = [*range(1, maximum + 1), None]
    candidates = []
    best = None
    for regularization in regularization_grid():
        for components in dimensions:
            scores = []
            for fold in folds:
                train, valid = fold_features(fold, components)
                classifier = fit_logistic(train, fold.train_labels, regularization)
                scores.append(
                    float(
                        balanced_accuracy_score(
                            fold.valid_labels,
                            classifier.predict(valid),
                        )
                    )
                )
            candidate = {
                'C': regularization,
                'pca_components': components,
                'mean_balanced_accuracy': float(mean(scores)),
                'fold_scores': scores,
            }
            candidates.append(candidate)
            # Порядок перебора разрешает точные равенства в пользу меньшего C, затем размерности.
            if best is None or candidate['mean_balanced_accuracy'] > best['mean_balanced_accuracy']:
                best = candidate
    selection = {'C': best['C'], 'pca_components': best['pca_components']}
    fitted = fit_selected(features, labels, image_count, selection)
    search = {
        'selected': selection,
        'inner_folds': len(splits),
        'inner_validation_indices': [valid.tolist() for _, valid in splits],
        'minimum_training_rank': maximum,
        'scoring': 'balanced_accuracy',
        'classifier_max_iter': CLASSIFIER_MAX_ITER,
        'C_grid': regularization_grid(),
        'candidates': candidates,
    }
    return fitted, search
