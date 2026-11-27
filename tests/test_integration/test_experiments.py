from __future__ import annotations

import csv
import json
import pathlib
import shutil

from PIL import Image
from pytest import fixture, mark, raises
from pytest_mock import MockerFixture
from torch import Tensor, ones, save
from torch.nn import Module, Parameter

from cognitodraw_model.logic.data import (
    PREPROCESSING,
    file_hash,
    load_prepared,
    prepare_dataset,
    read_json,
)
from cognitodraw_model.logic.experiments.backbones import (
    DINO_REVISION,
    encode,
    encoder_spec,
    load_backbone,
)
from cognitodraw_model.logic.experiments.facades import evaluate, predict, train
from cognitodraw_model.logic.model import image_features


class TestDinoEncoder(Module):
    __test__ = False

    def __init__(self) -> None:
        super().__init__()
        self.weight = Parameter(ones(384))

    def forward(self, images: Tensor) -> Tensor:
        return images.mean(dim=(1, 2, 3)).unsqueeze(1) * self.weight.unsqueeze(0)


@fixture()
def experimental_data(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> pathlib.Path:
    # Три участника каждого класса позволяют выполнить внешнее исключение и внутреннее разбиение.
    csv_path, gifs = source_dataset
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for participant, originals in [(4, rows[:2]), (5, rows[4:6])]:
        for original in originals:
            index = len(rows)
            name = f'{index}.gif'
            shutil.copyfile(gifs / original['fileName'], gifs / name)
            rows.append(
                {
                    **original,
                    'id': str(index),
                    'sessionId': f's_{participant}',
                    'attemptId': f'a_{index}',
                    'fileName': name,
                }
            )
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    prepared = tmp_path / 'prepared'
    prepare_dataset(csv_path, gifs, prepared)
    return prepared


@fixture()
def mocked__dino_cache(tmp_path: pathlib.Path, mocker: MockerFixture) -> pathlib.Path:
    cache = tmp_path / 'dino-cache'
    profile = cache / 'dinov2-tuned'
    source = profile / 'encoder_source'
    source.mkdir(parents=True)
    (source / 'REVISION').write_text(f'{DINO_REVISION}\n')
    (source / 'LICENSE').write_text('Test source fixture')
    (source / 'hubconf.py').write_text('')
    save(TestDinoEncoder().state_dict(), profile / 'encoder.pt')
    mocker.patch(
        'cognitodraw_model.logic.experiments.backbones.load_hub',
        side_effect=lambda *args, **kwargs: TestDinoEncoder(),
    )
    mocker.patch(
        'cognitodraw_model.logic.experiments.backbones.load_state_dict_from_url',
        side_effect=AssertionError('Unexpected network access'),
    )
    mocker.patch(
        'cognitodraw_model.logic.experiments.backbones.urllib.request.urlretrieve',
        side_effect=AssertionError('Unexpected source download'),
    )
    return cache


def test__load_backbone__dino_is_frozen_and_offline(mocked__dino_cache: pathlib.Path) -> None:
    """
    Arrange: DINOv2 представлен изолированным локальным тестовым энкодером и исходниками.
    Act: Энкодер загружается офлайн и обрабатывает изображение.
    Assert: Размерность соответствует DINOv2, а градиенты и режим обучения выключены.
    """
    directory = mocked__dino_cache / 'dinov2-tuned'
    before = file_hash(directory / 'encoder.pt')

    encoder = load_backbone(directory, 'dinov2-tuned', 'cpu', allow_download=False)
    values = encode(encoder, Image.new('RGB', (224, 224)), encoder_spec('dinov2-tuned'))

    assert values.shape == (384,)
    assert not encoder.training
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert file_hash(directory / 'encoder.pt') == before


@mark.parametrize('experiment', ['resnet-tuned', 'dinov2-tuned'])
def test__experimental_workflow__evaluates_exports_and_predicts_offline(
    experimental_data: pathlib.Path,
    test_encoder_cache: pathlib.Path,
    mocked__dino_cache: pathlib.Path,
    tmp_path: pathlib.Path,
    experiment: str,
    mocker: MockerFixture,
) -> None:
    """
    Arrange: Подготовлены парные данные и отдельные тестовые кэши двух энкодеров.
    Act: Выполняются вложенная оценка, обучение и предсказание после переноса модели.
    Assert: Артефакты содержат настройки поиска, а офлайн-предсказание воспроизводимо.
    """
    mocker.patch(
        'cognitodraw_model.logic.experiments.tuning.regularization_grid',
        return_value=[1.0],
    )
    cache = test_encoder_cache if experiment == 'resnet-tuned' else mocked__dino_cache
    before = file_hash(cache / 'encoder.pt') if experiment == 'resnet-tuned' else None
    if experiment == 'resnet-tuned':
        image_features(experimental_data, load_prepared(experimental_data), cache, 'cpu')
    output = tmp_path / 'evaluation'
    models = tmp_path / 'models'
    metadata = {'age': 30, 'sex': 'male', 'timeToComplete': 30, 'repeatTaps': 0}
    image = tmp_path / 'screen.png'
    Image.new('RGB', (343, 548), tuple(PREPROCESSING['background'])).save(image)

    result = evaluate(experimental_data, cache, output, 'cpu', experiment)
    train(experimental_data, cache, models, 'cpu', experiment)
    first = predict(models, 'clock', image, metadata, 'cpu')
    moved = tmp_path / 'moved-models'
    shutil.copytree(models, moved)
    shutil.rmtree(cache)
    second = predict(moved, 'clock', image, metadata, 'cpu', experiment)

    assert first == second
    assert set(result['metrics']) == {'clock', 'cube'}
    assert read_json(models / 'manifest.json')['experiment'] == experiment
    assert read_json(output / 'evaluation.json')['method'] == 'nested_leave_one_session_out'
    assert (output / 'search_results.json').is_file()
    assert before is None or file_hash(models / 'encoder.pt') == before


def test__predict__rejects_encoder_identity_mismatch(
    mocked__dino_cache: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """
    Arrange: Манифест нового формата содержит неверную размерность энкодера.
    Act: Запрашивается предсказание.
    Assert: Несовпадение идентичности отклоняется до загрузки модели.
    """
    spec = {**encoder_spec('dinov2-tuned'), 'dimension': 512}
    manifest = {'schema_version': 2, 'experiment': 'dinov2-tuned', 'encoder': spec}
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))

    with raises(ValueError, match='encoder identity'):
        predict(tmp_path, 'clock', tmp_path / 'screen.png', {}, 'cpu')
