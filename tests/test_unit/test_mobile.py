from __future__ import annotations

import pathlib

from numpy import asarray, concatenate, ones
from numpy.random import default_rng
from numpy.testing import assert_allclose, assert_array_equal
from PIL import Image
from pytest import mark, raises
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cognitodraw_model.cli import build_parser
from cognitodraw_model.logic.data import (
    METADATA_FIELDS,
    PREPROCESSING,
    preprocess_image,
    write_json,
)
from cognitodraw_model.logic.experiments.backbones import encoder_spec
from cognitodraw_model.logic.mobile import affine_head, validate_source
from cognitodraw_model.logic.mobile_preprocessing import (
    reference_mobile_preprocess,
    resampling_tables,
)
from cognitodraw_model.logic.model import runtime_versions


@mark.parametrize('task', ['clock', 'cube'])
def test__reference_mobile_preprocess__matches_pillow_pixels(task: str) -> None:
    """
    Arrange: Случайное RGB-изображение содержит высокочастотные детали и граничные пиксели.
    Act: Выполняются исходная обработка Pillow и мобильный алгоритм с целыми коэффициентами.
    Assert: Каждый байт результата совпадает для обоих заданий.
    """
    pixels = default_rng(0).integers(0, 256, size=(548, 343, 3), dtype='uint8')
    image = Image.fromarray(pixels)

    expected = preprocess_image(image, task)
    actual = reference_mobile_preprocess(image, task, resampling_tables()[task])

    assert_array_equal(asarray(actual), asarray(expected))


def test__reference_mobile_preprocess__rejects_unknown_size() -> None:
    """
    Arrange: Кадр не соответствует обучающему формату.
    Act: Запрашивается мобильная обработка.
    Assert: Изображение отклоняется вместо неявного изменения геометрии.
    """
    image = Image.new('RGB', (224, 224))

    with raises(ValueError, match='Unsupported frame size'):
        reference_mobile_preprocess(image, 'clock', resampling_tables()['clock'])


@mark.parametrize('components', [None, 2])
def test__affine_head__preserves_predictions_with_scaling_and_whitening(
    components: int | None,
) -> None:
    """
    Arrange: Обучен конвейер с раздельным масштабированием и необязательным отбеливанием PCA.
    Act: На новых строках сравниваются исходная модель и свёрнутая линейная голова.
    Assert: Оценки и бинарные решения совпадают, включая постоянный признак метаданных.
    """
    random = default_rng(0)
    features = concatenate((random.normal(size=(30, 4)), ones((30, 1))), axis=1)
    labels = (features[:, 0] > 0).astype(int)
    image_steps = [('scale', StandardScaler())]
    if components is not None:
        image_steps.append(('pca', PCA(n_components=components, whiten=True)))
    preprocess = ColumnTransformer(
        [
            ('image', Pipeline(image_steps), slice(0, 3)),
            ('metadata', StandardScaler(), slice(3, 5)),
        ]
    )
    pipeline = Pipeline([('preprocess', preprocess), ('classifier', LogisticRegression())])
    pipeline.fit(features, labels)
    unseen = random.normal(size=(10, 5))

    head = affine_head(pipeline, 5)
    logits = unseen @ asarray(head['weights']) + head['intercept']

    assert_allclose(expit(logits), pipeline.predict_proba(unseen)[:, 1])
    assert_array_equal(logits > 0, pipeline.predict(unseen))


def test__affine_head__rejects_nonlinear_preprocessing() -> None:
    """
    Arrange: Конвейер содержит нелинейное преобразование признаков.
    Act: Запрашивается свёртка в линейную голову.
    Assert: Неподдерживаемая модель отклоняется до экспорта.
    """
    features = default_rng(0).normal(size=(6, 2))
    preprocess = ColumnTransformer([('image', PolynomialFeatures(), slice(0, 2))])
    pipeline = Pipeline([('preprocess', preprocess), ('classifier', LogisticRegression())])
    pipeline.fit(features, [0, 0, 0, 1, 1, 1])

    with raises(ValueError, match='Only affine'):
        affine_head(pipeline, 2)


def test__validate_source__rejects_other_model_profile(tmp_path: pathlib.Path) -> None:
    """
    Arrange: Передан манифест исходной модели ResNet вместо согласованной DINOv2.
    Act: Проверяется источник мобильного экспорта.
    Assert: Экспорт отклоняется без загрузки сериализованных моделей.
    """
    write_json(tmp_path / 'manifest.json', {'schema_version': 1})

    with raises(ValueError, match='dinov2-tuned'):
        validate_source(tmp_path)


def test__validate_source__rejects_changed_artifact(tmp_path: pathlib.Path) -> None:
    """
    Arrange: Манифест корректен, но контрольная сумма файла модели не совпадает.
    Act: Проверяется комплект для мобильного экспорта.
    Assert: Изменённый файл отклоняется до десериализации.
    """
    (tmp_path / 'encoder.pt').write_bytes(b'changed model')
    write_json(
        tmp_path / 'manifest.json',
        {
            'schema_version': 2,
            'experiment': 'dinov2-tuned',
            'versions': runtime_versions(),
            'encoder': encoder_spec('dinov2-tuned'),
            'preprocessing': PREPROCESSING,
            'metadata_fields': list(METADATA_FIELDS),
            'sha256': {'encoder.pt': 'wrong-checksum'},
        },
    )

    with raises(ValueError, match='Source artifact changed'):
        validate_source(tmp_path)


def test__build_parser__mobile_export_requires_original_gifs() -> None:
    """
    Arrange: Заданы источник моделей, подготовленный набор и оригинальные GIF.
    Act: Разбирается команда мобильного экспорта.
    Assert: Пути доступны для проверки пикселей по исходным кадрам.
    """
    arguments = [
        'export-mobile',
        '--models',
        'models',
        '--data',
        'data',
        '--gifs',
        'gifs',
        '--output',
        'mobile',
    ]

    parsed = build_parser().parse_args(arguments)

    assert parsed.gifs == pathlib.Path('gifs')
    assert parsed.output == pathlib.Path('mobile')
