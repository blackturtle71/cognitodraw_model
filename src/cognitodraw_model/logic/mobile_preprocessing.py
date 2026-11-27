from __future__ import annotations

from numpy import asarray, clip, int64, ndarray, stack, uint8
from PIL import Image

from cognitodraw_model.logic.data import PREPROCESSING, TASKS, preprocess_image

# Формат коэффициентов и округление взяты из Pillow 12.2.0, libImaging/Resample.c.
RESAMPLE_BITS = 32 - 8 - 2


def bilinear_table(source_size: int, target_size: int) -> dict:
    scale = source_size / target_size
    filter_scale = max(scale, 1.0)
    starts, coefficients = [], []
    for output in range(target_size):
        center = (output + 0.5) * scale
        start = max(int(center - filter_scale + 0.5), 0)
        end = min(int(center + filter_scale + 0.5), source_size)
        weights = [
            max(0.0, 1.0 - abs((pixel - center + 0.5) / filter_scale))
            for pixel in range(start, end)
        ]
        total = sum(weights)
        coefficients.append(
            [int(weight / total * (1 << RESAMPLE_BITS) + 0.5) for weight in weights]
        )
        starts.append(start)
    return {
        'source_size': source_size,
        'bits': RESAMPLE_BITS,
        'starts': starts,
        'weights': coefficients,
    }


def resampling_tables() -> dict:
    tables = {}
    for task in TASKS:
        left, top, right, bottom = PREPROCESSING['canvas_boxes'][task]
        tables[task] = bilinear_table(max(right - left, bottom - top), PREPROCESSING['input_size'])
    return tables


def resize_axis(pixels: ndarray, table: dict, axis: int) -> ndarray:
    result = []
    rounding = 1 << (table['bits'] - 1)
    for start, weights in zip(table['starts'], table['weights'], strict=True):
        selected = pixels.take(range(start, start + len(weights)), axis=axis).astype(int64)
        shape = [1] * pixels.ndim
        shape[axis] = len(weights)
        weighted = (selected * asarray(weights).reshape(shape)).sum(axis=axis)
        result.append(clip((weighted + rounding) >> table['bits'], 0, 255).astype(uint8))
    return stack(result, axis=axis)


def reference_mobile_preprocess(image: Image.Image, task: str, table: dict) -> Image.Image:
    # Маскирование, обрезка и поля повторяют исходный конвейер; resize проверяется отдельно.
    if task not in TASKS or list(image.size) != PREPROCESSING['frame_size']:
        return preprocess_image(image, task)
    image = image.convert('RGB').copy()
    background = tuple(PREPROCESSING['background'])
    for box in PREPROCESSING['button_boxes']:
        image.paste(background, tuple(box))
    canvas = image.crop(tuple(PREPROCESSING['canvas_boxes'][task]))
    side = max(canvas.size)
    square = Image.new('RGB', (side, side), background)
    square.paste(canvas, ((side - canvas.width) // 2, (side - canvas.height) // 2))
    pixels = resize_axis(asarray(square), table, axis=1)
    pixels = resize_axis(pixels, table, axis=0)
    return Image.fromarray(pixels)
