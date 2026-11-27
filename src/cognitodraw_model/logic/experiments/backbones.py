from __future__ import annotations

import logging
import os
import pathlib
import shutil
import tempfile
import urllib.request
import zipfile

from joblib import dump
from joblib import load as load_joblib
from numpy import asarray, float64, isfinite, ndarray
from PIL import Image
from torch import inference_mode, save
from torch import load as load_torch
from torch.hub import load as load_hub
from torch.hub import load_state_dict_from_url, set_dir
from torch.nn import Module
from torchvision.transforms.functional import normalize, to_tensor

from cognitodraw_model.logic.data import PREPROCESSING, file_hash
from cognitodraw_model.logic.model import WEIGHTS, load_encoder, resolve_device, runtime_versions

LOGGER = logging.getLogger(__name__)
EXPERIMENTS = ('baseline', 'resnet-tuned', 'dinov2-tuned')
DINO_REVISION = '85a24602099d397264d5b30461ad7f3bfd726ca1'
DINO_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'


def encoder_spec(experiment: str) -> dict:
    normalization = WEIGHTS.transforms()
    common = {
        'input_size': PREPROCESSING['input_size'],
        'mean': normalization.mean,
        'std': normalization.std,
    }
    if experiment == 'resnet-tuned':
        return {**common, 'name': 'resnet18', 'weights': WEIGHTS.name, 'dimension': 512}
    if experiment == 'dinov2-tuned':
        return {
            **common,
            'name': 'dinov2_vits14',
            'weights': 'LVD142M',
            'dimension': 384,
            'source_revision': DINO_REVISION,
            'weights_url': DINO_WEIGHTS_URL,
        }
    raise ValueError(f'Unknown experimental encoder: {experiment}')


def install_dino_source(directory: pathlib.Path, allow_download: bool) -> pathlib.Path:
    source = directory / 'encoder_source'
    marker = source / 'REVISION'
    if source.exists():
        if not marker.is_file() or marker.read_text().strip() != DINO_REVISION:
            raise ValueError('DINOv2 source revision does not match the pinned version')
        return source
    if not allow_download:
        raise ValueError('Offline DINOv2 model is missing its bundled inference source')
    url = f'https://github.com/facebookresearch/dinov2/archive/{DINO_REVISION}.zip'
    LOGGER.info(f'Downloading pinned DINOv2 inference source: {DINO_REVISION}')
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        archive = pathlib.Path(temporary) / 'source.zip'
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as downloaded:
            target = pathlib.Path(temporary).resolve()
            if any(
                not (target / name).resolve().is_relative_to(target)
                for name in downloaded.namelist()
            ):
                raise ValueError('DINOv2 archive contains an invalid path')
            downloaded.extractall(target)
        extracted = pathlib.Path(temporary) / f'dinov2-{DINO_REVISION}'
        shutil.copytree(extracted, source)
    marker.write_text(f'{DINO_REVISION}\n')
    return source


def load_backbone(
    directory: pathlib.Path,
    experiment: str,
    device_name: str,
    allow_download: bool,
) -> Module:
    spec = encoder_spec(experiment)
    target = resolve_device(device_name)
    checkpoint = directory / 'encoder.pt'
    if not checkpoint.is_file() and not allow_download:
        raise ValueError('Offline model is missing its encoder checkpoint')
    if spec['name'] == 'resnet18':
        return load_encoder(checkpoint, device_name)
    source = install_dino_source(directory, allow_download)
    previous = os.environ.get('XFORMERS_DISABLED')
    os.environ['XFORMERS_DISABLED'] = '1'
    try:
        encoder = load_hub(
            str(source),
            'dinov2_vits14',
            source='local',
            pretrained=False,
            verbose=False,
        )
    finally:
        if previous is None:
            os.environ.pop('XFORMERS_DISABLED', None)
        else:
            os.environ['XFORMERS_DISABLED'] = previous
    if checkpoint.is_file():
        state = load_torch(checkpoint, map_location='cpu', weights_only=True)
    else:
        set_dir(str(directory / 'torch_hub'))
        state = load_state_dict_from_url(
            DINO_WEIGHTS_URL,
            map_location='cpu',
            weights_only=True,
        )
        save(state, checkpoint)
    encoder.load_state_dict(state, strict=True)
    encoder.requires_grad_(False)
    encoder.eval()
    LOGGER.info(f'Using frozen DINOv2 ViT-S/14 on {target}')
    return encoder.to(target)


def source_hashes(directory: pathlib.Path) -> dict[str, str]:
    source = directory / 'encoder_source'
    if not source.exists():
        return {}
    paths = sorted(
        path
        for path in source.rglob('*')
        if path.is_file() and (path.suffix == '.py' or path.name in ('LICENSE', 'REVISION'))
    )
    return {str(path.relative_to(directory)): file_hash(path) for path in paths}


def encode(encoder: Module, image: Image.Image, spec: dict) -> ndarray:
    if image.size != (spec['input_size'], spec['input_size']):
        raise ValueError('Experimental encoder input must already be preprocessed')
    tensor = normalize(to_tensor(image.convert('RGB')), spec['mean'], spec['std'])
    with inference_mode():
        result = encoder(tensor.unsqueeze(0).to(next(encoder.parameters()).device))
    values = result.cpu().numpy()[0].astype(float64)
    if values.shape != (spec['dimension'],) or not isfinite(values).all():
        raise ValueError('Encoder output dimension or values do not match the experiment')
    return values


def validate_features(values: ndarray, count: int, dimension: int) -> None:
    if values.shape != (count, dimension) or not isfinite(values).all():
        raise ValueError('Invalid experimental feature cache')


def legacy_features(cache: pathlib.Path, manifest: dict) -> ndarray | None:
    cache_file, checkpoint = cache / 'features.joblib', cache / 'encoder.pt'
    if not cache_file.is_file() or not checkpoint.is_file():
        return None
    stored = load_joblib(cache_file)
    expected = {
        'dataset_fingerprint': manifest['dataset_fingerprint'],
        'encoder_sha256': file_hash(checkpoint),
        'weights': WEIGHTS.name,
        'versions': runtime_versions(),
    }
    if stored['identity'] != expected:
        return None
    validate_features(stored['values'], len(manifest['rows']), 512)
    return stored['values']


def experimental_features(
    prepared: pathlib.Path,
    manifest: dict,
    cache: pathlib.Path,
    experiment: str,
    device_name: str,
) -> tuple[ndarray, pathlib.Path, dict]:
    spec = encoder_spec(experiment)
    directory = cache / experiment
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'encoder.pt'
    if (
        experiment == 'resnet-tuned'
        and not checkpoint.exists()
        and (cache / 'encoder.pt').is_file()
    ):
        shutil.copyfile(cache / 'encoder.pt', checkpoint)
    encoder = load_backbone(directory, experiment, device_name, allow_download=True)
    identity = {
        'dataset_fingerprint': manifest['dataset_fingerprint'],
        'preprocessing': manifest['preprocessing'],
        'encoder': spec,
        'encoder_sha256': file_hash(checkpoint),
        'source_sha256': source_hashes(directory),
        'versions': runtime_versions(),
    }
    cache_file = directory / 'features.joblib'
    if cache_file.is_file():
        stored = load_joblib(cache_file)
        if stored['identity'] == identity:
            validate_features(stored['values'], len(manifest['rows']), spec['dimension'])
            return stored['values'], directory, spec
    values = None
    if experiment == 'resnet-tuned':
        original = cache / 'encoder.pt'
        if original.is_file() and file_hash(original) == file_hash(checkpoint):
            values = legacy_features(cache, manifest)
            if values is not None:
                LOGGER.info(
                    'Reusing validated baseline ResNet features without modifying its cache'
                )
    if values is None:
        features = []
        for row in manifest['rows']:
            with Image.open(prepared / row['image']) as image:
                features.append(encode(encoder, image, spec))
        values = asarray(features, dtype=float64)
    validate_features(values, len(manifest['rows']), spec['dimension'])
    dump({'identity': identity, 'values': values}, cache_file)
    return values, directory, spec
