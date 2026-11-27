from __future__ import annotations

import logging
import pathlib
import shutil
import time

from joblib import load
from numpy import array, asarray, concatenate, eye, float32, float64, isfinite, zeros
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import from_numpy, inference_mode
from torch.nn import Module
from torch.onnx import export
from torch.testing import assert_close
from torchvision.transforms.functional import normalize, to_tensor

from cognitodraw_model.logic.data import (
    METADATA_FIELDS,
    PREPROCESSING,
    TASKS,
    file_hash,
    json_hash,
    load_prepared,
    metadata_matrix,
    preprocess_image,
    read_final_frame,
    read_json,
    write_json,
)
from cognitodraw_model.logic.experiments.backbones import encoder_spec, load_backbone
from cognitodraw_model.logic.experiments.facades import require_new_output
from cognitodraw_model.logic.mobile_preprocessing import (
    reference_mobile_preprocess,
    resampling_tables,
)
from cognitodraw_model.logic.model import runtime_versions

LOGGER = logging.getLogger(__name__)
METADATA_ORDER = ['age', 'timeToComplete', 'repeatTaps', 'sex_female', 'sex_male']


def affine_head(pipeline: Pipeline, feature_count: int) -> dict:
    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != [
        'preprocess',
        'classifier',
    ]:
        raise ValueError('Mobile export requires an experimental classifier pipeline')
    preprocessing = pipeline.named_steps['preprocess']
    classifier = pipeline.named_steps['classifier']
    if not isinstance(preprocessing, ColumnTransformer) or not isinstance(
        classifier, LogisticRegression
    ):
        raise ValueError('Unsupported classifier or preprocessing')
    for name, transformer, _ in preprocessing.transformers_:
        if name == 'remainder':
            continue
        steps = transformer.steps if isinstance(transformer, Pipeline) else [(name, transformer)]
        if any(not isinstance(step, (StandardScaler, PCA)) for _, step in steps):
            raise ValueError('Only affine scaling and PCA can be folded into a mobile head')
    if list(classifier.classes_) != [0, 1] or pipeline.n_features_in_ != feature_count:
        raise ValueError(
            'Classifier classes or feature dimensions do not match the mobile contract'
        )
    origin = preprocessing.transform(zeros((1, feature_count), dtype=float64))[0]
    basis = preprocessing.transform(eye(feature_count, dtype=float64)) - origin
    weights = basis @ classifier.coef_[0]
    intercept = float(origin @ classifier.coef_[0] + classifier.intercept_[0])
    if not isfinite(weights).all() or not isfinite(intercept):
        raise ValueError('Classifier contains nonfinite parameters')
    return {'weights': weights.tolist(), 'intercept': intercept, 'classes': [0, 1]}


def validate_source(models: pathlib.Path) -> dict:
    manifest = read_json(models / 'manifest.json')
    if manifest.get('schema_version') != 2 or manifest.get('experiment') != 'dinov2-tuned':
        raise ValueError('Mobile export currently supports the saved dinov2-tuned models only')
    if manifest['versions'] != runtime_versions():
        raise ValueError('Source model runtime versions do not match')
    if (
        manifest['encoder'] != encoder_spec('dinov2-tuned')
        or manifest['preprocessing'] != PREPROCESSING
    ):
        raise ValueError('Source encoder or preprocessing does not match')
    if manifest['metadata_fields'] != list(METADATA_FIELDS):
        raise ValueError('Source metadata fields do not match')
    for name, expected in manifest['sha256'].items():
        path = models / name
        if not path.resolve().is_relative_to(models.resolve()) or file_hash(path) != expected:
            raise ValueError(f'Source artifact changed: {name}')
    return manifest


def verify_export(
    models: pathlib.Path,
    prepared: pathlib.Path,
    output: pathlib.Path,
    encoder: Module,
    heads: dict,
    tables: dict,
    gifs: pathlib.Path,
) -> dict:
    from onnxruntime import InferenceSession, SessionOptions

    manifest = load_prepared(prepared)
    source = read_json(models / 'manifest.json')
    for key in ('dataset_fingerprint', 'label_fingerprint'):
        if manifest[key] != source[key]:
            raise ValueError(f'Reference data has a different {key}')
    options = SessionOptions()
    # Последовательная проверка эталонов не требует вложенного параллелизма двух движков.
    options.intra_op_num_threads = 1
    session = InferenceSession(
        str(output / 'encoder.onnx'), options, providers=['CPUExecutionProvider']
    )
    classifiers = {task: load(models / f'{task}.joblib') for task in TASKS}
    spec = source['encoder']
    references = output / 'validation'
    references.mkdir()
    results = []
    sources = {file_hash(path): path for path in gifs.glob('*.gif')}
    if any(row['source_sha256'] not in sources for row in manifest['rows']):
        raise ValueError('Reference GIF directory is missing original source images')
    for index, row in enumerate(manifest['rows']):
        started = time.perf_counter()
        task = row['taskType']
        frame = read_final_frame(sources[row['source_sha256']])
        image = preprocess_image(frame, task)
        mobile = reference_mobile_preprocess(frame, task, tables[task])
        assert_array_equal(asarray(mobile), asarray(image))
        tensor = normalize(to_tensor(image), spec['mean'], spec['std']).unsqueeze(0)
        with inference_mode():
            expected_features = encoder(tensor).numpy()[0].astype(float64)
        actual_features = session.run(['embedding'], {'image': tensor.numpy()})[0][0].astype(
            float64
        )
        metadata = metadata_matrix([row])[0]
        expected = concatenate((expected_features, metadata)).reshape(1, -1)
        actual = concatenate((actual_features, metadata))
        head = heads[task]
        original_score = float(classifiers[task].predict_proba(expected)[0, 1])
        folded_logit = expected[0] @ asarray(head['weights']) + head['intercept']
        assert_allclose(expit(folded_logit), original_score)
        logit = float(actual @ asarray(head['weights']) + head['intercept'])
        score = float(expit(logit))
        label = int(logit > 0)
        assert_close(
            from_numpy(array(score, dtype=float32)),
            from_numpy(array(original_score, dtype=float32)),
        )
        if label != int(classifiers[task].predict(expected)[0]):
            raise ValueError(f'Mobile prediction differs for reference {index}')
        (references / f'{index}.rgb').write_bytes(frame.tobytes())
        (references / f'{index}.preprocessed.rgb').write_bytes(image.tobytes())
        (references / f'{index}.embedding.f32').write_bytes(actual_features.astype('<f4').tobytes())
        shutil.copyfile(sources[row['source_sha256']], references / f'{index}.gif')
        results.append(
            {
                'index': index,
                'task': task,
                'metadata': {key: row[key] for key in METADATA_FIELDS},
                'label': label,
                'score': score,
                'python_score': original_score,
                'absolute_score_error': abs(score - original_score),
                'elapsed_seconds': time.perf_counter() - started,
            }
        )
        LOGGER.info(f'Verified mobile reference {index + 1}/{len(manifest["rows"])}')
    report = {
        'reference': 'saved full-data classifiers; not held-out evaluation predictions',
        'count': len(results),
        'labels_match': True,
        'pixels_match': True,
        'score_tolerance': 'torch.testing.assert_close float32 defaults',
        'maximum_score_error': max(row['absolute_score_error'] for row in results),
        'results': results,
    }
    write_json(references / 'report.json', report)
    return report


def export_mobile(
    models: pathlib.Path, prepared: pathlib.Path, output: pathlib.Path, gifs: pathlib.Path
) -> dict:
    from onnx import checker
    from onnx import load as load_onnx

    require_new_output(output)
    source = validate_source(models)
    reference = load_prepared(prepared)
    if any(reference[key] != source[key] for key in ('dataset_fingerprint', 'label_fingerprint')):
        raise ValueError('Reference dataset does not match source models')
    heads = {
        task: affine_head(load(models / f'{task}.joblib'), 384 + len(METADATA_ORDER))
        for task in TASKS
    }
    encoder = load_backbone(models, 'dinov2-tuned', 'cpu', allow_download=False)
    output.mkdir(parents=True)
    sample = zeros((1, 3, PREPROCESSING['input_size'], PREPROCESSING['input_size']), dtype=float32)
    encoder_program = export(
        encoder,
        (from_numpy(sample),),
        dynamo=True,
        input_names=['image'],
        output_names=['embedding'],
        external_data=False,
    )
    encoder_program.save(str(output / 'encoder.onnx'), external_data=False)
    checker.check_model(load_onnx(output / 'encoder.onnx'))
    tables = resampling_tables()
    write_json(output / 'heads.json', heads)
    shutil.copyfile(models / 'encoder_source' / 'LICENSE', output / 'DINOv2-LICENSE')
    report = verify_export(models, prepared, output, encoder, heads, tables, gifs)
    manifest = {
        'schema_version': 1,
        'experiment': 'dinov2-tuned',
        'encoder': source['encoder'],
        'input_shape': list(sample.shape),
        'output_shape': [1, 384],
        'metadata_order': METADATA_ORDER,
        'preprocessing': PREPROCESSING,
        'resampling': tables,
        'preprocessing_version': json_hash({'preprocessing': PREPROCESSING, 'resampling': tables}),
        'source_model_manifest_sha256': file_hash(models / 'manifest.json'),
        'source_dataset_fingerprint': source['dataset_fingerprint'],
        'source_label_fingerprint': source['label_fingerprint'],
        'sha256': {
            name: file_hash(output / name)
            for name in ('encoder.onnx', 'heads.json', 'DINOv2-LICENSE')
        },
        'validation': {key: value for key, value in report.items() if key != 'results'},
        'runtime': 'onnxruntime-android:1.31.0',
    }
    write_json(output / 'manifest.json', manifest)
    return {
        'output': str(output),
        'model_version': file_hash(output / 'manifest.json'),
        'references': report['count'],
    }
