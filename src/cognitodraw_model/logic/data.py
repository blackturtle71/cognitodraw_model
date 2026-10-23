from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import pathlib

from numpy import asarray, float64, ndarray
from PIL import Image, ImageDraw, ImageFont

TASKS = ('clock', 'cube')
METADATA_FIELDS = ('age', 'sex', 'timeToComplete', 'repeatTaps')

# Границы измерены на экспортах 343 × 548; размер входа задан контрактом ResNet-18.
PREPROCESSING = {
    'frame_size': [343, 548],
    'canvas_boxes': {'clock': [0, 57, 342, 547], 'cube': [0, 115, 342, 547]},
    'button_boxes': [[0, 502, 96, 547], [258, 502, 342, 547]],
    'background': [255, 253, 231],
    'input_size': 224,
}


def file_hash(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: pathlib.Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_json(path: pathlib.Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object: {path}')
    return value


def integer_field(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f'{name} must be an integer')
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f'{name} must be an integer') from error


def validated_metadata(row: dict) -> dict:
    missing = set(METADATA_FIELDS) - row.keys()
    if missing:
        raise ValueError(f'Missing metadata fields: {sorted(missing)}')
    age = integer_field(row['age'], 'age')
    elapsed = integer_field(row['timeToComplete'], 'timeToComplete')
    repeats = integer_field(row['repeatTaps'], 'repeatTaps')
    if age <= 0 or elapsed < 0 or repeats < 0:
        raise ValueError('Age must be positive; completion time and repeat count nonnegative')
    if row['sex'] not in ('female', 'male'):
        raise ValueError('Sex must be female or male')
    return {'age': age, 'sex': row['sex'], 'timeToComplete': elapsed, 'repeatTaps': repeats}


def metadata_matrix(rows: list[dict]) -> ndarray:
    values = []
    for row in rows:
        metadata = validated_metadata(row)
        values.append(
            [
                metadata['age'],
                metadata['timeToComplete'],
                metadata['repeatTaps'],
                metadata['sex'] == 'female',
                metadata['sex'] == 'male',
            ]
        )
    return asarray(values, dtype=float64)


def read_final_frame(path: pathlib.Path) -> Image.Image:
    with Image.open(path) as image:
        if image.format not in ('GIF', 'PNG'):
            raise ValueError('Input image must be an exported GIF or full-screen PNG')
        image.seek(image.n_frames - 1)
        background = Image.new('RGBA', image.size, tuple(PREPROCESSING['background']) + (255,))
        return Image.alpha_composite(background, image.convert('RGBA')).convert('RGB')


def preprocess_image(image: Image.Image, task: str) -> Image.Image:
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    if list(image.size) != PREPROCESSING['frame_size']:
        raise ValueError(f'Unsupported frame size {image.size}; expected 343 x 548')
    image = image.convert('RGB').copy()
    background = tuple(PREPROCESSING['background'])
    for box in PREPROCESSING['button_boxes']:
        image.paste(background, tuple(box))
    canvas = image.crop(tuple(PREPROCESSING['canvas_boxes'][task]))
    side = max(canvas.size)
    square = Image.new('RGB', (side, side), background)
    square.paste(canvas, ((side - canvas.width) // 2, (side - canvas.height) // 2))
    size = PREPROCESSING['input_size']
    return square.resize((size, size), Image.Resampling.BILINEAR)


def validate_pairs(rows: list[dict]) -> None:
    sessions = collections.defaultdict(list)
    for row in rows:
        sessions[row['sessionId']].append(row)
    for session, attempts in sessions.items():
        if collections.Counter(row['taskType'] for row in attempts) != {'clock': 1, 'cube': 1}:
            raise ValueError(f'Expected one clock and one cube for session {session}')
        for field in ('label', 'age', 'sex'):
            if len({row[field] for row in attempts}) != 1:
                raise ValueError(f'Inconsistent {field} within session {session}')


def load_source(csv_path: pathlib.Path, gif_dir: pathlib.Path) -> list[dict]:
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = set(METADATA_FIELDS) | {
            'id',
            'sessionId',
            'attemptId',
            'taskType',
            'label',
            'fileName',
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f'Missing CSV columns: {sorted(required - set(reader.fieldnames or []))}'
            )
        source = list(reader)
    if not source:
        raise ValueError('Dataset is empty')
    rows = []
    for row in source:
        metadata = validated_metadata(row)
        if row['label'] not in ('0', '1') or row['taskType'] not in TASKS:
            raise ValueError(f'Invalid label or task in record {row["id"]}')
        if any(not row[key] for key in ('id', 'sessionId', 'attemptId', 'fileName')):
            raise ValueError('Record identifiers must not be empty')
        filename = row['fileName']
        if pathlib.Path(filename).name != filename or not filename.lower().endswith('.gif'):
            raise ValueError(f'Invalid GIF filename in record {row["id"]}')
        image_path = gif_dir / filename
        if not image_path.is_file():
            raise ValueError(f'Missing GIF for record {row["id"]}: {image_path}')
        rows.append(
            {
                **metadata,
                **{key: row[key] for key in ('id', 'sessionId', 'attemptId', 'taskType')},
                'label': int(row['label']),
                'source_path': str(image_path.resolve()),
            }
        )
    for key in ('id', 'attemptId', 'source_path'):
        if len({row[key] for row in rows}) != len(rows):
            raise ValueError(f'Duplicate {key} in dataset')
    validate_pairs(rows)
    return rows


def contact_sheet(rows: list[dict], directory: pathlib.Path, task: str) -> None:
    selected = [row for row in rows if row['taskType'] == task]
    font = ImageFont.load_default()
    line_height = font.getbbox('ID 0 label 0')[3] * 2
    width = PREPROCESSING['input_size']
    height = width + line_height
    columns = math.ceil(math.sqrt(len(selected)))
    sheet = Image.new(
        'RGB', (columns * width, math.ceil(len(selected) / columns) * height), 'white'
    )
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(selected):
        x = (index % columns) * width
        y = (index // columns) * height
        with Image.open(directory / row['image']) as image:
            sheet.paste(image, (x, y + line_height))
        draw.text((x, y), f'ID {row["id"]} label {row["label"]}', fill='black', font=font)
    sheet.save(directory / f'{task}_contact_sheet.png')


def prepare_dataset(csv_path: pathlib.Path, gif_dir: pathlib.Path, output: pathlib.Path) -> dict:
    source = load_source(csv_path, gif_dir)
    output.mkdir(parents=True, exist_ok=False)
    images = output / 'images'
    images.mkdir()
    rows = []
    for index, attempt in enumerate(source):
        path = pathlib.Path(attempt['source_path'])
        name = f'images/{index}.png'
        preprocess_image(read_final_frame(path), attempt['taskType']).save(output / name)
        rows.append(
            {
                **{key: value for key, value in attempt.items() if key != 'source_path'},
                'image': name,
                'source_sha256': file_hash(path),
                'image_sha256': file_hash(output / name),
            }
        )
    manifest = {
        'schema_version': 1,
        'source_csv_sha256': file_hash(csv_path),
        'preprocessing': PREPROCESSING,
        'label_fingerprint': json_hash([(row['attemptId'], row['label']) for row in rows]),
        'rows': rows,
    }
    manifest['dataset_fingerprint'] = json_hash(manifest)
    write_json(output / 'manifest.json', manifest)
    for task in TASKS:
        contact_sheet(rows, output, task)
    return {'rows': len(rows), 'sessions': len(rows) // len(TASKS), 'output': str(output)}


def load_prepared(directory: pathlib.Path) -> dict:
    manifest = read_json(directory / 'manifest.json')
    fingerprint = manifest.get('dataset_fingerprint')
    contents = {key: value for key, value in manifest.items() if key != 'dataset_fingerprint'}
    if json_hash(contents) != fingerprint or manifest.get('preprocessing') != PREPROCESSING:
        raise ValueError('Prepared manifest fingerprint or preprocessing does not match')
    rows = manifest['rows']
    validate_pairs(rows)
    for row in rows:
        validated_metadata(row)
        if row['label'] not in (0, 1):
            raise ValueError('Prepared labels must be binary')
        path = directory / row['image']
        if file_hash(path) != row['image_sha256']:
            raise ValueError(f'Prepared image changed for record {row["id"]}')
    return manifest
