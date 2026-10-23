from __future__ import annotations

import importlib
import pathlib

from joblib import dump, load
from numpy import array
from numpy.testing import assert_array_equal
from PIL import Image
from pytest import raises
from pytest_mock import MockerFixture
from sklearn.exceptions import ConvergenceWarning
from torch import equal

from cognitodraw_model.logic.data import PREPROCESSING
from cognitodraw_model.logic.facades import held_out_predictions
from cognitodraw_model.logic.model import encode_image, fit_classifier, load_encoder


def test__fit_classifier__scaler_uses_training_rows_only() -> None:
    """
    Arrange: Обучающие признаки и отдельный экстремальный тестовый пример различаются.
    Act: На обучающих строках обучается классификатор и проверяется тестовый пример.
    Assert: Параметры масштабирования соответствуют только обучающим строкам.
    """
    features = array([[0.0], [2.0]])
    held_out = array([[1000.0]])

    classifier = fit_classifier(features, array([0, 1]))
    classifier.predict(held_out)

    assert_array_equal(classifier.named_steps['scale'].mean_, [1.0])
    assert classifier.named_steps['scale'].n_samples_seen_ == 2


def test__held_out_predictions__never_trains_on_test_participant(mocker: MockerFixture) -> None:
    """
    Arrange: Четыре участника представлены уникальными значениями признаков.
    Act: Выполняется оценка с исключением каждого участника.
    Assert: В каждом обучении отсутствует ровно соответствующий тестовый участник.
    """
    rows = [{'sessionId': f's_{i}', 'label': label} for i, label in enumerate((0, 0, 1, 1))]
    features = array([[0.0], [1.0], [2.0], [3.0]])
    facade_module = importlib.import_module('cognitodraw_model.logic.facades')
    spy = mocker.spy(facade_module, 'fit_classifier')

    predictions, scores = held_out_predictions(rows, features, 'combined')

    assert len(predictions) == len(scores) == len(rows)
    for omitted, call in enumerate(spy.call_args_list):
        assert omitted not in call.args[0][:, 0]
        assert len(call.args[0]) == len(rows) - 1


def test__fit_classifier__rejects_nonconvergence(mocker: MockerFixture) -> None:
    """
    Arrange: Обучение сообщает об отсутствии сходимости.
    Act: Запускается обучение классификатора.
    Assert: Предупреждение становится ошибкой, а модель не принимается как готовая.
    """
    mocker.patch(
        'cognitodraw_model.logic.model.LogisticRegression.fit',
        side_effect=ConvergenceWarning,
    )

    with raises(ConvergenceWarning):
        fit_classifier(array([[0.0], [1.0]]), array([0, 1]))


def test__encode_image__keeps_encoder_frozen(test_encoder_cache: pathlib.Path) -> None:
    """
    Arrange: Локальный тестовый энкодер загружен без сетевых запросов.
    Act: Извлекаются признаки изображения.
    Assert: Градиенты выключены, веса и статистика нормализации не изменяются.
    """
    encoder = load_encoder(test_encoder_cache / 'encoder.pt', 'cpu')
    before = {name: tensor.clone() for name, tensor in encoder.state_dict().items()}
    image = Image.new('RGB', (224, 224), tuple(PREPROCESSING['background']))

    features = encode_image(encoder, image)

    assert features.shape == (512,)
    assert not encoder.training
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert all(equal(before[name], tensor) for name, tensor in encoder.state_dict().items())


def test__fit_classifier__preserves_predictions_after_serialization(tmp_path: pathlib.Path) -> None:
    """
    Arrange: На простых признаках обучен классификатор с масштабированием.
    Act: Модель сохраняется и повторно загружается.
    Assert: Метки и вероятностные оценки совпадают с результатами до сохранения.
    """
    features = array([[0.0], [1.0], [2.0], [3.0]])
    labels = array([0, 0, 1, 1])
    classifier = fit_classifier(features, labels)
    before = classifier.predict_proba(features)
    model_path = tmp_path / 'classifier.joblib'

    dump(classifier, model_path)
    restored = load(model_path)

    assert_array_equal(restored.predict_proba(features), before)
    assert_array_equal(restored.predict(features), classifier.predict(features))
