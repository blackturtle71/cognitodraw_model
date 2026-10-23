from __future__ import annotations

import csv
import pathlib

from numpy.testing import assert_array_equal
from PIL import Image, ImageDraw
from pytest import mark, raises

from cognitodraw_model.logic.data import (
    PREPROCESSING,
    load_prepared,
    load_source,
    metadata_matrix,
    prepare_dataset,
    preprocess_image,
    read_final_frame,
)


def test__read_final_frame__uses_exact_last_frame(tmp_path: pathlib.Path) -> None:
    """
    Arrange: GIF содержит рисунок в первом кадре и пустой последний кадр.
    Act: Извлекается последний кадр.
    Assert: Возвращается пустой кадр без подмены предыдущим рисунком.
    """
    path = tmp_path / 'drawing.gif'
    first = Image.new('RGB', (343, 548), 'black')
    final = Image.new('RGB', first.size, 'white')
    first.save(path, save_all=True, append_images=[final])

    actual = read_final_frame(path)

    assert actual.getpixel((170, 200)) == (255, 255, 255)


@mark.parametrize('task', ['clock', 'cube'])
def test__preprocess_image__preserves_canvas_and_masks_ui(task: str) -> None:
    """
    Arrange: На экране выделены панель, кнопки и линия внизу холста между кнопками.
    Act: Выполняется подготовка изображения.
    Assert: Интерфейс удалён, нижняя часть линии и пропорции холста сохранены.
    """
    image = Image.new('RGB', (343, 548), tuple(PREPROCESSING['background']))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 341, 56), fill='red')
    draw.rectangle((0, 502, 95, 546), fill='red')
    draw.rectangle((258, 502, 341, 546), fill='red')
    draw.rectangle((130, 495, 210, 540), fill='black')

    actual = preprocess_image(image, task)

    assert actual.size == (224, 224)
    assert (255, 0, 0) not in set(actual.get_flattened_data())
    assert actual.getpixel((112, 210)) == (0, 0, 0)


def test__metadata_matrix__ignores_excluded_fields() -> None:
    """
    Arrange: Две записи имеют одинаковые разрешённые поля и разные запрещённые поля.
    Act: Формируются признаки метаданных.
    Assert: Жалобы, комментарии, метки и идентификаторы не меняют признаки.
    """
    row = {'age': 40, 'sex': 'male', 'timeToComplete': 20, 'repeatTaps': 0}
    poisoned = {
        **row,
        'complaint': 'diagnosis',
        'comment': 'diagnosis',
        'fullName': 'person',
        'id': '999',
        'label': 1,
        'createdAt': 'tomorrow',
        'fileName': 'positive.gif',
    }

    actual = metadata_matrix([row, poisoned])

    assert_array_equal(actual[0], actual[1])
    assert_array_equal(actual[0], [40, 20, 0, 0, 1])


@mark.parametrize(
    ('field', 'value'),
    [('age', 0), ('sex', 'other'), ('timeToComplete', -1), ('repeatTaps', 0.5), ('age', True)],
)
def test__metadata_matrix__rejects_invalid_values(field: str, value: object) -> None:
    """
    Arrange: Обязательное поле содержит недопустимое значение.
    Act: Выполняется подготовка метаданных.
    Assert: Некорректный ввод явно отклоняется.
    """
    row = {'age': 40, 'sex': 'male', 'timeToComplete': 20, 'repeatTaps': 0, field: value}

    with raises(ValueError):
        metadata_matrix([row])


@mark.parametrize('problem', ['duplicate', 'missing_image', 'inconsistent_label', 'missing_task'])
def test__load_source__rejects_invalid_dataset(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    problem: str,
) -> None:
    """
    Arrange: В исходном наборе повреждены идентификаторы, файл либо парность записей.
    Act: Загружается исходный набор.
    Assert: Ошибка выявляется до подготовки обучающих данных.
    """
    csv_path, gifs = source_dataset
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if problem == 'duplicate':
        rows[1]['attemptId'] = rows[0]['attemptId']
    elif problem == 'missing_image':
        (gifs / rows[0]['fileName']).unlink()
    elif problem == 'inconsistent_label':
        rows[0]['label'] = '1'
    else:
        rows.pop()
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with raises(ValueError):
        load_source(csv_path, gifs)


def test__load_prepared__rejects_changed_image(
    source_dataset: tuple[pathlib.Path, pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    """
    Arrange: После подготовки изменён один PNG.
    Act: Загружается подготовленный набор.
    Assert: Несовпадение отпечатка изображения блокирует дальнейшую работу.
    """
    csv_path, gifs = source_dataset
    output = tmp_path / 'prepared'
    prepare_dataset(csv_path, gifs, output)
    Image.new('RGB', (224, 224), 'black').save(output / 'images/0.png')

    with raises(ValueError, match='Prepared image changed'):
        load_prepared(output)


def test__preprocess_image__rejects_unknown_dimensions() -> None:
    """
    Arrange: Изображение имеет размер, для которого не измерена геометрия интерфейса.
    Act: Выполняется подготовка изображения.
    Assert: Вместо предположений о границах возвращается ошибка.
    """
    image = Image.new('RGB', (224, 224))

    with raises(ValueError, match='Unsupported frame size'):
        preprocess_image(image, 'clock')
