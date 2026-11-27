from __future__ import annotations

import importlib

from numpy import arange, array, geomspace, ones, zeros
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal
from pytest import mark, raises, warns
from pytest_mock import MockerFixture
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from cognitodraw_model.logic.experiments.facades import nested_predictions
from cognitodraw_model.logic.experiments.tuning import (
    build_pipeline,
    fit_logistic,
    fit_selected,
    fold_features,
    inner_splits,
    project_inner_fold,
    regularization_grid,
    tune_classifier,
)


def test__project_inner_fold__does_not_fit_on_validation_data() -> None:
    """
    Arrange: Проверочные строки заменены экстремальными значениями без изменения обучения.
    Act: Масштабирование, ранг и PCA вычисляются для обоих вариантов разбиения.
    Assert: Обучающие преобразования не зависят от проверочных строк.
    """
    features = array([[i, i**2, i**3, 30 + i] for i in range(6)], dtype=float)
    labels = array([0, 0, 0, 1, 1, 1])
    indices = (array([0, 1, 3, 4]), array([2, 5]))
    poisoned = features.copy()
    poisoned[indices[1]] = 10000

    original = project_inner_fold(features, labels, indices, 3)
    modified = project_inner_fold(poisoned, labels, indices, 3)

    assert original.rank == modified.rank
    assert_array_equal(original.train_images, modified.train_images)
    assert_array_equal(original.train_components, modified.train_components)
    assert_array_equal(original.train_metadata, modified.train_metadata)


@mark.parametrize('components', [1, 2, None])
def test__fold_features__matches_saved_pipeline_transform(components: int | None) -> None:
    """
    Arrange: Подготовлено внутреннее разбиение с изображением и метаданными.
    Act: Сравниваются переиспользованные PCA-компоненты и преобразование конечного конвейера.
    Assert: Оптимизация перебора не меняет признаки выбранной модели.
    """
    features = array([[i, i**2, i**3, 30 + i] for i in range(6)], dtype=float)
    labels = array([0, 0, 0, 1, 1, 1])
    indices = (array([0, 1, 3, 4]), array([2, 5]))
    selection = {'C': LogisticRegression().C, 'pca_components': components}
    fold = project_inner_fold(features, labels, indices, 3)

    pipeline = fit_selected(features[indices[0]], labels[indices[0]], 3, selection)
    train, valid = fold_features(fold, components)

    assert_allclose(pipeline.named_steps['preprocess'].transform(features[indices[0]]), train)
    assert_allclose(pipeline.named_steps['preprocess'].transform(features[indices[1]]), valid)


def test__tune_classifier__searches_all_feasible_dimensions() -> None:
    """
    Arrange: В каждом внутреннем обучении доступны три независимые компоненты.
    Act: Выполняется полный поиск размерности и регуляризации.
    Assert: Проверяются все допустимые размерности и вариант без PCA.
    """
    features = array([[i, i**2, i**3] for i in range(6)], dtype=float)
    labels = array([0, 0, 0, 1, 1, 1])

    pipeline, search = tune_classifier(features, labels, 3)

    assert search['minimum_training_rank'] == 3
    assert {row['pca_components'] for row in search['candidates']} == {1, 2, 3, None}
    assert {row['C'] for row in search['candidates']} == set(regularization_grid())
    assert pipeline.predict(features).shape == labels.shape


def test__tune_classifier__handles_zero_rank_and_exact_ties() -> None:
    """
    Arrange: Все признаки постоянны, поэтому PCA не имеет допустимых компонент.
    Act: Выполняется выбор классификатора при равных оценках кандидатов.
    Assert: PCA пропускается, а равенство разрешается в пользу сильнейшей регуляризации.
    """
    features, labels = zeros((6, 3)), array([0, 0, 0, 1, 1, 1])

    _, search = tune_classifier(features, labels, 3)

    assert search['minimum_training_rank'] == 0
    assert search['selected'] == {'C': min(regularization_grid()), 'pca_components': None}


def test__inner_splits__rejects_infeasible_class_counts() -> None:
    """
    Arrange: Один класс представлен только одним участником.
    Act: Запрашиваются внутренние разбиения.
    Assert: Поиск отклоняется вместо использования утечки или фиктивной оценки.
    """
    labels = array([0, 0, 1])

    with raises(ValueError, match='at least two'):
        inner_splits(labels)


def test__nested_predictions__excludes_outer_participant_from_all_selection(
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Участники обозначены уникальным значением признака и парными классами.
    Act: Выполняется вложенная оценка с исключением каждого участника.
    Assert: Ни выбор параметров, ни внутренние преобразования не получают внешнюю строку.
    """
    features, labels = arange(6, dtype=float).reshape(-1, 1), [0, 0, 0, 1, 1, 1]
    rows = [{'id': str(i), 'sessionId': f's_{i}', 'label': value} for i, value in enumerate(labels)]
    module = importlib.import_module('cognitodraw_model.logic.experiments.facades')
    mocker.patch(
        'cognitodraw_model.logic.experiments.tuning.regularization_grid',
        return_value=[LogisticRegression().C],
    )
    spy = mocker.spy(module, 'tune_classifier')

    predicted, scores, searches = nested_predictions(rows, features, 0, 'test')

    assert len(predicted) == len(scores) == len(searches) == len(rows)
    for omitted, call in enumerate(spy.call_args_list):
        assert omitted not in call.args[0][:, 0]
        assert len(call.args[0]) == len(rows) - 1


def test__tune_classifier__rejects_nonfinite_features() -> None:
    """
    Arrange: Один признак содержит бесконечное значение.
    Act: Запускается поиск параметров.
    Assert: Некорректные признаки отклоняются до обучения.
    """
    features = ones((6, 1))
    features[0, 0] = float('inf')

    with raises(ValueError, match='finite'):
        tune_classifier(features, array([0, 0, 0, 1, 1, 1]), 1)


def test__tune_classifier__prefers_fewer_components_on_exact_ties(mocker: MockerFixture) -> None:
    """
    Arrange: Всем допустимым вариантам присвоена одинаковая внутренняя оценка.
    Act: Выполняется выбор регуляризации и размерности.
    Assert: Выбираются минимальный C и одна компонента, без произвольного допуска равенства.
    """
    features = array([[i, i**2, i**3] for i in range(6)], dtype=float)
    mocker.patch(
        'cognitodraw_model.logic.experiments.tuning.balanced_accuracy_score',
        return_value=0.5,
    )

    _, search = tune_classifier(features, array([0, 0, 0, 1, 1, 1]), 3)

    assert search['selected'] == {'C': min(regularization_grid()), 'pca_components': 1}


def test__fit_logistic__rejects_nonconvergence_with_candidate_context(
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Обучение кандидата сообщает об отсутствии сходимости.
    Act: Запускается подбор классификатора.
    Assert: Возвращается явная ошибка с параметром кандидата вместо пропуска предупреждения.
    """
    mocker.patch(
        'cognitodraw_model.logic.experiments.tuning.LogisticRegression.fit',
        side_effect=ConvergenceWarning('test convergence failure'),
    )

    with raises(ValueError, match='did not converge for C='):
        fit_logistic(array([[0.0], [1.0]]), array([0, 1]), LogisticRegression().C)


def test__fit_logistic__converges_beyond_original_iteration_limit() -> None:
    """
    Arrange: Синтетические признаки требуют больше стандартных ста итераций при максимальном C.
    Act: Обучаются стандартный классификатор и экспериментальный кандидат.
    Assert: Новый бюджет обеспечивает сходимость, сохраняя решатель и допуск.
    """
    random = default_rng(0)
    features = random.normal(size=(30, 20)) * geomspace(1, 100, 20)
    labels = random.integers(2, size=30)
    regularization = max(regularization_grid())
    original = LogisticRegression(C=regularization)

    with warns(ConvergenceWarning):
        original.fit(features, labels)
    classifier = fit_logistic(features, labels, regularization)

    assert original.max_iter < classifier.n_iter_[0] < classifier.max_iter
    assert classifier.solver == original.solver
    assert classifier.tol == original.tol


def test__build_pipeline__uses_same_budget_as_search_candidates() -> None:
    """
    Arrange: Подготовлены признаки двух классов и параметры без PCA.
    Act: Создаются кандидат и конечный конвейер с одинаковой регуляризацией.
    Assert: Конечная модель использует тот же бюджет итераций, что и внутренний поиск.
    """
    selection = {'C': LogisticRegression().C, 'pca_components': None}

    candidate = fit_logistic(array([[0.0], [1.0]]), array([0, 1]), selection['C'])
    pipeline = build_pipeline(1, 1, selection)

    assert pipeline.named_steps['classifier'].max_iter == candidate.max_iter


def test__fit_selected__rejects_nonconvergence(mocker: MockerFixture) -> None:
    """
    Arrange: Конечный классификатор сообщает об отсутствии сходимости.
    Act: Выполняется обучение выбранного конвейера.
    Assert: Предупреждение остаётся явной ошибкой, а не скрывается новым бюджетом.
    """
    mocker.patch(
        'cognitodraw_model.logic.experiments.tuning.LogisticRegression.fit',
        side_effect=ConvergenceWarning('test convergence failure'),
    )
    selection = {'C': LogisticRegression().C, 'pca_components': None}

    with raises(ValueError, match='Selected classifier did not converge'):
        fit_selected(array([[0.0], [1.0]]), array([0, 1]), 1, selection)
