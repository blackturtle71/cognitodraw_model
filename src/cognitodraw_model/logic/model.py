from __future__ import annotations

import importlib.metadata
import logging
import pathlib
import warnings

from joblib import dump
from joblib import load as load_joblib
from numpy import asarray, concatenate, float64, isfinite, ndarray
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import __version__ as torch_version
from torch import device, inference_mode, load, save
from torch.cuda import is_available
from torch.hub import set_dir
from torch.nn import Identity, Module
from torchvision import __version__ as torchvision_version
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, to_tensor

from cognitodraw_model.logic.data import PREPROCESSING, file_hash

LOGGER = logging.getLogger(__name__)
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
RUNTIME_PACKAGES = ('torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'scikit-learn', 'joblib')


def runtime_versions() -> dict[str, str]:
    versions = {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES}
    versions['torch'] = str(torch_version)
    versions['torchvision'] = str(torchvision_version)
    return versions


def resolve_device(name: str) -> device:
    if name == 'auto':
        name = 'cuda' if is_available() else 'cpu'
    if name == 'cuda' and not is_available():
        raise ValueError(
            'CUDA is not accessible in this process; run on the GPU host or use --device cpu'
        )
    return device(name)


def load_encoder(checkpoint: pathlib.Path, device_name: str) -> Module:
    target = resolve_device(device_name)
    if checkpoint.exists():
        encoder = resnet18(weights=None)
        encoder.fc = Identity()
        encoder.load_state_dict(load(checkpoint, map_location='cpu', weights_only=True))
    else:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        set_dir(str(checkpoint.parent / 'torch_hub'))
        encoder = resnet18(weights=WEIGHTS)
        encoder.fc = Identity()
        save(encoder.state_dict(), checkpoint)
    encoder.requires_grad_(False)
    encoder.eval()
    LOGGER.info(f'Using frozen ResNet-18 on {target}')
    return encoder.to(target)


def encode_image(encoder: Module, image: Image.Image) -> ndarray:
    if image.size != (PREPROCESSING['input_size'], PREPROCESSING['input_size']):
        raise ValueError('Encoder input must already be preprocessed')
    transform = WEIGHTS.transforms()
    tensor = normalize(to_tensor(image.convert('RGB')), transform.mean, transform.std)
    target = next(encoder.parameters()).device
    with inference_mode():
        result = encoder(tensor.unsqueeze(0).to(target))
    return result.cpu().numpy()[0].astype(float64)


def image_features(
    directory: pathlib.Path,
    manifest: dict,
    cache: pathlib.Path,
    device_name: str,
) -> tuple[ndarray, pathlib.Path]:
    checkpoint = cache / 'encoder.pt'
    encoder = load_encoder(checkpoint, device_name)
    identity = {
        'dataset_fingerprint': manifest['dataset_fingerprint'],
        'encoder_sha256': file_hash(checkpoint),
        'weights': WEIGHTS.name,
        'versions': runtime_versions(),
    }
    cache_file = cache / 'features.joblib'
    if cache_file.exists():
        stored = load_joblib(cache_file)
        if stored['identity'] == identity:
            values = stored['values']
            if values.shape != (len(manifest['rows']), 512) or not isfinite(values).all():
                raise ValueError('Invalid cached image features')
            return values, checkpoint
    values = []
    for row in manifest['rows']:
        with Image.open(directory / row['image']) as image:
            values.append(encode_image(encoder, image))
    features = asarray(values, dtype=float64)
    if not isfinite(features).all():
        raise ValueError('Image features contain nonfinite values')
    dump({'identity': identity, 'values': features}, cache_file)
    return features, checkpoint


def feature_variants(images: ndarray, metadata: ndarray) -> dict[str, ndarray]:
    return {
        'combined': concatenate((images, metadata), axis=1),
        'image_only': images,
        'metadata_only': metadata,
    }


def fit_classifier(features: ndarray, labels: ndarray) -> Pipeline:
    classifier = Pipeline([('scale', StandardScaler()), ('classifier', LogisticRegression())])
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        classifier.fit(features, labels)
    return classifier
