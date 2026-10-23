from __future__ import annotations

import importlib
import pathlib

from pytest import raises
from pytest_mock import MockerFixture

from cognitodraw_model.logic.data import file_hash, read_json, write_json
from cognitodraw_model.logic.facades import evaluate, predict, prepare, train


def test__workflow__prepares_evaluates_and_predicts_offline(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    test_encoder_cache: pathlib.Path,
    tmp_path: pathlib.Path,
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Созданы парные GIF и изолированный энкодер с тестовыми весами.
    Act: Данные подготавливаются, оцениваются, модели сохраняются и загружаются повторно.
    Assert: Исходные данные сохранены, отчёт содержит все модели, предсказание воспроизводится.
    """
    csv_path, gifs = source_dataset
    original_hash = file_hash(csv_path)
    prepared = tmp_path / 'prepared'
    report = tmp_path / 'report'
    models = tmp_path / 'models'
    metadata = {'age': 30, 'sex': 'male', 'timeToComplete': 30, 'repeatTaps': 0}
    model_module = importlib.import_module('cognitodraw_model.logic.model')
    encoder_spy = mocker.spy(model_module, 'encode_image')

    prepare(csv_path, gifs, prepared)
    evaluation = evaluate(prepared, test_encoder_cache, report, 'cpu')
    encoding_calls = encoder_spy.call_count
    train(prepared, test_encoder_cache, models, 'cpu')
    reused_features = encoder_spy.call_count == encoding_calls
    first = predict(models, 'clock', gifs / '0.gif', metadata, 'cpu')
    second = predict(models, 'clock', gifs / '0.gif', metadata, 'cpu')

    assert file_hash(csv_path) == original_hash
    assert set(evaluation['metrics']['clock']) == {
        'combined',
        'image_only',
        'metadata_only',
        'majority',
    }
    assert first == second
    assert reused_features
    assert first['label'] in (0, 1)
    assert 0 <= first['positive_score'] <= 1
    assert (report / 'report.md').exists()
    assert (prepared / 'cube_contact_sheet.png').exists()
    assert read_json(models / 'manifest.json')['label_source'].startswith('comment-derived')


def test__predict__rejects_changed_artifact(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    test_encoder_cache: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """
    Arrange: После обучения повреждён файл классификатора.
    Act: Запрашивается предсказание.
    Assert: Проверка отпечатка отклоняет артефакт до десериализации.
    """
    csv_path, gifs = source_dataset
    prepared = tmp_path / 'prepared'
    models = tmp_path / 'models'
    prepare(csv_path, gifs, prepared)
    train(prepared, test_encoder_cache, models, 'cpu')
    (models / 'clock.joblib').write_bytes(b'changed')

    with raises(ValueError, match='Model artifact changed'):
        predict(models, 'clock', gifs / '0.gif', {}, 'cpu')


def test__predict__rejects_incompatible_versions(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    test_encoder_cache: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """
    Arrange: В манифесте модели указана другая версия библиотеки обучения.
    Act: Запрашивается предсказание в текущем окружении.
    Assert: Несовместимое окружение отклоняется до загрузки классификатора.
    """
    csv_path, gifs = source_dataset
    prepared = tmp_path / 'prepared'
    models = tmp_path / 'models'
    prepare(csv_path, gifs, prepared)
    train(prepared, test_encoder_cache, models, 'cpu')
    manifest = read_json(models / 'manifest.json')
    manifest['versions']['scikit-learn'] = 'incompatible'
    write_json(models / 'manifest.json', manifest)

    with raises(ValueError, match='Runtime versions differ'):
        predict(models, 'clock', gifs / '0.gif', {}, 'cpu')
