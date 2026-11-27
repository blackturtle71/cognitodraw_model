from __future__ import annotations

import pathlib

from joblib import dump, load
from numpy import ones
from numpy.testing import assert_array_equal
from pytest import mark, raises
from pytest_mock import MockerFixture

from cognitodraw_model.cli import build_parser
from cognitodraw_model.logic.data import PREPROCESSING, file_hash
from cognitodraw_model.logic.experiments.backbones import encoder_spec, experimental_features
from cognitodraw_model.logic.experiments.facades import predict, read_baseline, require_new_output
from cognitodraw_model.logic.model import WEIGHTS, runtime_versions


def test__build_parser__keeps_baseline_default_and_supports_new_options() -> None:
    """
    Arrange: Заданы прежние аргументы обучения и новые варианты эксперимента.
    Act: CLI разбирает команды с флагом и без него.
    Assert: Старые вызовы остаются baseline, новые варианты выбираются явно.
    """
    parser = build_parser()
    arguments = ['train', '--data', 'data', '--cache', 'cache', '--output', 'models']

    baseline = parser.parse_args(arguments)
    resnet = parser.parse_args([*arguments, '--experiment', 'resnet-tuned'])
    dino = parser.parse_args([*arguments, '--experiment', 'dinov2-tuned'])

    assert baseline.experiment == 'baseline'
    assert resnet.experiment == 'resnet-tuned'
    assert dino.experiment == 'dinov2-tuned'


@mark.parametrize(('experiment', 'dimension'), [('resnet-tuned', 512), ('dinov2-tuned', 384)])
def test__encoder_spec__records_encoder_contract(experiment: str, dimension: int) -> None:
    """
    Arrange: Выбран один из поддерживаемых замороженных энкодеров.
    Act: Получается описание входа и выхода.
    Assert: Идентификатор и размерность следуют контракту соответствующей архитектуры.
    """
    spec = encoder_spec(experiment)

    assert spec['dimension'] == dimension
    assert spec['input_size'] == PREPROCESSING['input_size']
    assert spec['mean'] == WEIGHTS.transforms().mean


def test__experimental_features__reuses_baseline_read_only(
    test_encoder_cache: pathlib.Path,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Baseline-кэш содержит проверенные признаки и замороженный энкодер.
    Act: Два раза запрашиваются признаки нового ResNet-эксперимента.
    Assert: Признаки переиспользуются, а файлы исходного кэша не изменяются.
    """
    cache = test_encoder_cache
    manifest = {'dataset_fingerprint': 'dataset', 'preprocessing': PREPROCESSING, 'rows': [{}]}
    values = ones((1, 512))
    identity = {
        'dataset_fingerprint': 'dataset',
        'encoder_sha256': file_hash(cache / 'encoder.pt'),
        'weights': WEIGHTS.name,
        'versions': runtime_versions(),
    }
    dump({'identity': identity, 'values': values}, cache / 'features.joblib')
    before = {name: file_hash(cache / name) for name in ('encoder.pt', 'features.joblib')}
    blocked = mocker.patch(
        'cognitodraw_model.logic.experiments.backbones.encode',
        side_effect=AssertionError('Unexpected feature extraction'),
    )

    first, directory, _ = experimental_features(tmp_path, manifest, cache, 'resnet-tuned', 'cpu')
    second, _, _ = experimental_features(tmp_path, manifest, cache, 'resnet-tuned', 'cpu')

    assert_array_equal(first, values)
    assert_array_equal(second, values)
    assert directory == cache / 'resnet-tuned'
    assert before == {name: file_hash(cache / name) for name in before}
    blocked.assert_not_called()


def test__predict__delegates_version_one_without_modifying_artifacts(
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Манифест имеет прежнюю схему, а эксперимент не указан.
    Act: Запрашивается предсказание через новый диспетчер.
    Assert: Управление передаётся существующему baseline-предиктору с теми же аргументами.
    """
    (tmp_path / 'manifest.json').write_text('{"schema_version": 1}')
    image = tmp_path / 'image.gif'
    expected = {'task': 'clock', 'label': 0, 'positive_score': 0.25}
    delegated = mocker.patch(
        'cognitodraw_model.logic.experiments.facades.predict_baseline',
        return_value=expected,
    )

    result = predict(tmp_path, 'clock', image, {}, 'cpu')

    assert result == expected
    delegated.assert_called_once_with(tmp_path, 'clock', image, {}, 'cpu')


def test__predict__rejects_wrong_experiment_for_version_one(tmp_path: pathlib.Path) -> None:
    """
    Arrange: Для старого baseline-артефакта явно выбран DINOv2.
    Act: Выполняется диспетчеризация предсказания.
    Assert: Несовпадение эксперимента отклоняется до загрузки весов.
    """
    (tmp_path / 'manifest.json').write_text('{"schema_version": 1}')

    with raises(ValueError, match='does not match'):
        predict(tmp_path, 'clock', tmp_path / 'image.gif', {}, 'cpu', 'dinov2-tuned')


def test__require_new_output__rejects_existing_directory(tmp_path: pathlib.Path) -> None:
    """
    Arrange: Каталог результата уже существует.
    Act: Проверяется возможность записи нового эксперимента.
    Assert: Перезапись существующих артефактов запрещается.
    """
    with raises(ValueError, match='already exists'):
        require_new_output(tmp_path)


def test__read_baseline__rejects_mismatched_dataset(tmp_path: pathlib.Path) -> None:
    """
    Arrange: Предыдущий отчёт относится к другому набору данных.
    Act: Загружается сравнение с baseline.
    Assert: Несопоставимые результаты не объединяются в один отчёт.
    """
    (tmp_path / 'evaluation.json').write_text('{"dataset_fingerprint": "other"}')

    with raises(ValueError, match='different dataset_fingerprint'):
        read_baseline(tmp_path, {'dataset_fingerprint': 'current'})


def test__experimental_features__rejects_wrong_encoder_cache_identity(
    test_encoder_cache: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """
    Arrange: Экспериментальный кэш подменён признаками с другой идентичностью энкодера.
    Act: Повторно запрашиваются признаки ResNet.
    Assert: Подмена не принимается, восстанавливаются проверенные исходные признаки.
    """
    cache = test_encoder_cache
    manifest = {'dataset_fingerprint': 'dataset', 'preprocessing': PREPROCESSING, 'rows': [{}]}
    values = ones((1, 512))
    identity = {
        'dataset_fingerprint': 'dataset',
        'encoder_sha256': file_hash(cache / 'encoder.pt'),
        'weights': WEIGHTS.name,
        'versions': runtime_versions(),
    }
    dump({'identity': identity, 'values': values}, cache / 'features.joblib')
    _, directory, _ = experimental_features(tmp_path, manifest, cache, 'resnet-tuned', 'cpu')
    stored = load(directory / 'features.joblib')
    stored['identity']['encoder']['name'] = 'wrong-encoder'
    stored['values'] *= 0
    dump(stored, directory / 'features.joblib')

    actual, _, spec = experimental_features(tmp_path, manifest, cache, 'resnet-tuned', 'cpu')

    assert_array_equal(actual, values)
    assert load(directory / 'features.joblib')['identity']['encoder'] == spec
