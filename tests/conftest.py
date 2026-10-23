from __future__ import annotations

import csv
import pathlib

from PIL import Image, ImageDraw
from pytest import fixture
from torch import save
from torch.nn import Identity
from torchvision.models import resnet18


@fixture()
def source_dataset(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    gifs = tmp_path / 'gifs'
    gifs.mkdir()
    rows = []
    for participant, label in enumerate((0, 0, 1, 1)):
        for task in ('clock', 'cube'):
            index = len(rows)
            first = Image.new('RGB', (343, 548), (255, 253, 231))
            last = first.copy()
            ImageDraw.Draw(last).line((170, 140, 170, 480), fill='black', width=5)
            first.save(gifs / f'{index}.gif', save_all=True, append_images=[last])
            rows.append(
                {
                    'id': str(index),
                    'sessionId': f's_{participant}',
                    'attemptId': f'a_{index}',
                    'taskType': task,
                    'label': str(label),
                    'fileName': f'{index}.gif',
                    'age': str(30 + participant),
                    'sex': 'female' if participant % 2 else 'male',
                    'timeToComplete': '30',
                    'repeatTaps': '0',
                    'complaint': 'unused',
                    'comment': 'unused',
                    'fullName': 'unused',
                    'gifPath': '/unusable/device/path',
                }
            )
    csv_path = tmp_path / 'source.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path, gifs


@fixture()
def test_encoder_cache(tmp_path: pathlib.Path) -> pathlib.Path:
    cache = tmp_path / 'cache'
    cache.mkdir()
    # Случайные веса используются только в изолированных проверках без загрузок из сети.
    encoder = resnet18(weights=None)
    encoder.fc = Identity()
    save(encoder.state_dict(), cache / 'encoder.pt')
    return cache
