# Cognitodraw model

Two independent binary classifiers for clock and cube drawings. Each uses the exact final
GIF frame plus `age`, `sex`, `timeToComplete`, and `repeatTaps`. `complaint` and `comment`
are never features. Names, identifiers, paths, filenames, and timestamps are also excluded
from features; identifiers are retained separately to match files and audit predictions.

The existing participant labels are used without modification: `0` means no impairment
indicated and `1` means impairment indicated by the comment-derived assessment. These
are not independently confirmed disease diagnoses. Each task currently has 30 examples:
16 negative and 14 positive.

## Install on the GPU host

The target environment is Linux x86_64, Python 3.11 or 3.12, and an NVIDIA GPU supported
by CUDA 12.8. The exact runtime, build, and test dependency closure is recorded in
`requirements.lock`. PyTorch 2.10.0 and torchvision 0.25.0 use their CUDA 12.8 builds.
The scikit-learn pin is 1.8.0, matching the locally available version used for verification.

Use an isolated environment; unrelated system packages should not be inherited.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e .
.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

The lock file includes development tools. For a newly resolved environment instead of
the recorded lock, `uv sync --extra dev` uses the explicit PyTorch CUDA index configured
in `pyproject.toml`; it will require registry access and produce `uv.lock`.

## Prepare the data

```sh
.venv/bin/python -m cognitodraw_model prepare \
  --csv data/cognitodraw_csv_2026-10-22T16-13-30.577489Z.csv \
  --gifs data/cognitodraw_gifs_2026-10-22T16-11-44.997616Z \
  --output artifacts/prepared
```

This writes 60 lossless, preprocessed PNGs, a fingerprinted manifest, and one contact
sheet per task. Source CSV/GIF files are read only. Output directories must be new;
use a different output path for another preparation or evaluation run.

Preprocessing is fixed for the measured 343 × 548 app exports. It removes the toolbar
and cube reference, masks the two measured button footprints, and retains the rest of
the canvas, including the visible bottom strip between the buttons. Drawing location,
scale relative to the canvas, and aspect ratio are preserved. The canvas is padded with
its original background color and resized to ResNet's 224 × 224 input. There is no
tight crop around ink, augmentation, random crop, or fallback to an earlier GIF frame.
Pixels covered by the original app buttons cannot be recovered from the last frame.

Inspect `artifacts/prepared/clock_contact_sheet.png` and `cube_contact_sheet.png` before
training. Missing images, duplicate attempts, invalid metadata, inconsistent paired
labels, and unsupported screenshot sizes are rejected.

## Evaluate and train

```sh
.venv/bin/python -m cognitodraw_model evaluate \
  --data artifacts/prepared --cache artifacts/cache \
  --output artifacts/evaluation --device cuda

.venv/bin/python -m cognitodraw_model train \
  --data artifacts/prepared --cache artifacts/cache \
  --output artifacts/models --device cuda
```

The first evaluation/training invocation downloads torchvision's public
`ResNet18_Weights.IMAGENET1K_V1` checkpoint. Internet access is needed for that download
only. For a disconnected training host, download the official
`https://download.pytorch.org/models/resnet18-f37072fd.pth` file beforehand and place it
at `artifacts/cache/torch_hub/checkpoints/resnet18-f37072fd.pth`.

The frozen encoder extracts 512 pooled features per image. Its parameters and batch
normalization statistics never update. Features are cached with dataset, encoder, and
runtime identities. The four metadata fields become three numeric values and two
one-hot sex indicators, giving 517 combined features. Only the two logistic classifiers
and their scalers are fitted to your labels. There are no neural-network training epochs.
GPU work is feature extraction; the small classifiers run on CPU.

The primary model for each task is `StandardScaler` followed by scikit-learn's default
L2-regularized `LogisticRegression` (`C=1`). The numerical defaults come from the pinned
library, not task-specific heuristic constants. Nonconvergence is an error.

Evaluation holds out one complete participant session at a time, giving one held-out
prediction per participant per task. Both task models use the same session grouping.
Each scaler is fitted on its training fold only. Image-only, metadata-only, and
majority-class baselines use the same held-out participants. No hyperparameters,
thresholds, or model choices are selected from these results.

Evaluation outputs:

- `metrics.json`: pooled accuracy, balanced accuracy, sensitivity, specificity,
  ROC-AUC, and confusion matrices for each task/input combination.
- `predictions.csv`: held-out labels and scores, with record/session IDs for auditing.
- `evaluation.json`: dataset and label fingerprints, versions, and held-out sessions.
- `report.md`: comparison table, primary-model confusion matrices, and mistaken record IDs.

Training refits the two combined models on all available participants and writes
`clock.joblib`, `cube.joblib`, a shared `encoder.pt`, and a manifest containing hashes,
preprocessing, library versions, label provenance, and class counts. Training-set
predictions are not reported as evaluation performance.

Use `--device cpu` when CUDA is unavailable, or `--device auto` to select the available
device. Requesting `cuda` explicitly fails if this process cannot access it. A sandbox
can lack GPU access even when the host GPU works.

## Predict offline

Create `metadata.json` containing only the fields needed for that attempt:

```json
{"age": 50, "sex": "female", "timeToComplete": 40, "repeatTaps": 0}
```

Then run:

```sh
.venv/bin/python -m cognitodraw_model predict \
  --models artifacts/models --task clock \
  --image path/to/exported.gif --metadata metadata.json --device cpu
```

The image must be an original exported GIF or a full-screen PNG with the same layout,
not a previously cropped/preprocessed PNG. The same preparation is applied at prediction
time. Results contain `task`, binary `label`, and `positive_score`. The score is an
uncalibrated classifier output, not a clinical disease probability.

Prediction does not download weights: all required weights and preprocessing travel
with the model directory. Use the exact recorded library versions. Hash and version
checks reject mismatched artifacts. Only load trusted model directories, because
joblib deserializes Python objects.

## Verify

```sh
.venv/bin/python -m ruff check src tests
.venv/bin/python -m ruff format --check src tests
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

Tests use isolated random encoder weights and synthetic images to verify the workflow
without network access. Those weights are test fixtures only and must never be used for
training or evaluating the actual dataset.

Sessions are treated as participants in this export. If future data contains repeated
sessions for the same person, establish a stable participant grouping before evaluation.
The current sample and comment-derived labels support an exploratory experiment;
independent participant data and clinical labels are needed to measure disease detection.

## Optional tuned experiments

The original workflow remains the default (`--experiment baseline`). Its classifier code,
version-1 model format, prepared data, and existing artifacts are retained. Two additional
profiles live in separate experiment modules:

| Profile | Frozen encoder | Classifier selection |
| --- | --- | --- |
| `resnet-tuned` | Existing ResNet-18, 512 pooled features | Nested regularization/PCA search |
| `dinov2-tuned` | DINOv2 ViT-S/14, 384 normalized class-token features | The same nested search |

No new Python dependencies are required. DINOv2 uses the official inference source at
commit `85a24602099d397264d5b30461ad7f3bfd726ca1`, the published LVD142M
`dinov2_vits14_pretrain.pth` weights, and standard PyTorch attention with xFormers disabled.
It uses the same prepared 224 × 224 PNGs and the official ImageNet normalization, without
another resize or center crop. Both encoders remain frozen.

Run either profile with a new output directory:

```sh
.venv/bin/python -m cognitodraw_model evaluate \
  --experiment resnet-tuned \
  --data artifacts/prepared --cache artifacts/cache \
  --baseline-evaluation artifacts/evaluation \
  --output artifacts/experiments/resnet-tuned/evaluation --device cuda

.venv/bin/python -m cognitodraw_model train \
  --experiment resnet-tuned \
  --data artifacts/prepared --cache artifacts/cache \
  --output artifacts/experiments/resnet-tuned/models --device cuda

.venv/bin/python -m cognitodraw_model evaluate \
  --experiment dinov2-tuned \
  --data artifacts/prepared --cache artifacts/cache \
  --baseline-evaluation artifacts/evaluation \
  --output artifacts/experiments/dinov2-tuned/evaluation --device cuda

.venv/bin/python -m cognitodraw_model train \
  --experiment dinov2-tuned \
  --data artifacts/prepared --cache artifacts/cache \
  --output artifacts/experiments/dinov2-tuned/models --device cuda
```

Experimental caches are isolated under `<cache>/<experiment>/`. The tuned ResNet profile
can read matching baseline features and copy its frozen checkpoint, but does not modify
the baseline cache. A cached feature matrix is accepted only when dataset, preprocessing,
encoder/source hashes, architecture, dimensions, normalization, and runtime identities match.

Each outer fold holds out one participant. Within its training participants, deterministic
stratified cross-validation selects parameters by mean balanced accuracy. Inner folds use
scikit-learn's default of five splits, reduced to the available minority-class count;
fewer than two examples per class in an outer training set is an error.

The full search contains:

- The documented `LogisticRegressionCV` default grid of ten logarithmically spaced `C`
  values between `1e-4` and `1e4`, plus the original classifier's `C=1`.
- No PCA, or each dimension from one through the minimum numerical rank supported across
  the inner training folds. Rank uses NumPy's default numerical tolerance.
- Image scaling followed by optional full-SVD, whitened PCA; metadata scaling is separate.
  All transformations are fitted on their inner training rows only.

PCA is decomposed once per inner training fold and its leading components reused across
candidates. This is equivalent to fitting each requested full-SVD PCA prefix independently.
Regularization candidates reuse those fold-local transformations, never transformations
fitted on held-out participants. Exact score ties prefer smaller `C`, then fewer image
dimensions. Nonconvergence fails explicitly instead of silently discarding candidates.
Experimental candidates and final classifiers use `max_iter=1000` instead of the
scikit-learn default of 100. The larger budget is validated against the complete nested
DINOv2 search and final model selection on the current dataset: all 157,922 fits converged,
with a maximum of 167 iterations. The solver and convergence tolerance are unchanged.
The budget is recorded as `classifier_max_iter` in search results. A failure to converge
still stops the run explicitly. Existing baseline classifiers retain their original settings.
The serial search limits nested BLAS parallelism to one thread for these small matrices.

Combined inputs remain primary. Image-only and metadata-only variants are evaluated
separately; metadata-only tunes `C` without PCA. The majority baseline is retained.
No winning encoder or decision threshold is selected from the outer evaluation scores.
Final training repeats inner selection using all participants and exports the two selected
combined classifiers. Search is mainly CPU work; the GPU extracts fixed features once.

New evaluation runs retain `metrics.json`, `predictions.csv`, and `report.md`, and add
`search_results.json` with every candidate, fold score, selection, and inner validation
indices. Their `evaluation.json` records the experiment and nested evaluation method.
The optional `--baseline-evaluation` adds a primary-model comparison and `comparison.json`
only after validating matching dataset, labels, and held-out participants.

New models use manifest schema 2 and include `training_searches.json`, selected parameters,
encoder identity, and hashes. DINOv2 exports also bundle the pinned inference source and
license. Prediction detects the profile automatically; an optional `--experiment` verifies
the requested choice. The existing version-1 baseline models still use their original loader.

```sh
.venv/bin/python -m cognitodraw_model predict \
  --models artifacts/experiments/dinov2-tuned/models --task clock \
  --image path/to/exported.gif --metadata metadata.json --device cpu
```

The first DINOv2 run downloads its source archive from GitHub and weights from
`dl.fbaipublicfiles.com`. Offline prediction uses only the exported model directory and
the existing locked Python environment. For disconnected training, unpack the pinned
source archive into `<cache>/dinov2-tuned/encoder_source/`, write its exact commit SHA
to that directory's `REVISION` file, and place the official checkpoint in
`<cache>/dinov2-tuned/torch_hub/checkpoints/dinov2_vits14_pretrain.pth`.

Source archive:
`https://github.com/facebookresearch/dinov2/archive/85a24602099d397264d5b30461ad7f3bfd726ca1.zip`

Weights:
`https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth`

New tests cover nested selection, rank limits, fold-local preprocessing, cache isolation,
backward-compatible dispatch, and offline model relocation. DINOv2 network-free tests
use a small isolated encoder fixture, not pretrained weights or evidence of task accuracy.

## Offline Android export

The `export-mobile` command converts the saved DINOv2 models for the sibling Flutter app.
It does not retrain or modify any source model. Install the optional export environment
with all existing training versions constrained:

```sh
uv pip install --python .venv/bin/python --link-mode copy -r requirements-mobile.lock
.venv/bin/python -m cognitodraw_model export-mobile \
  --models artifacts/experiments/dinov2-tuned/models \
  --data artifacts/prepared \
  --gifs data/cognitodraw_gifs_2026-10-22T16-11-44.997616Z \
  --output artifacts/mobile/dinov2
```

Use a new output directory for every export. The original GIF directory is required
because the prepared manifest preserves source hashes, not source filenames. Source
images are matched by SHA-256. Neither names nor filenames become model features.

The bundle contains a shared FP32 ONNX encoder, two double-precision affine classifier
heads, the exact preprocessing/resampling contract, source hashes, and the DINOv2 license.
Scaling and PCA whitening are folded into the classifier heads without changing their
mathematical decision functions. Metadata order is age, completion time, repeat count,
female indicator, male indicator. No quantization or threshold tuning is performed.

Export verifies all reference images against the saved full-data Python classifiers.
It requires byte-identical preprocessing and identical binary labels, and uses the
standard `torch.testing.assert_close` float32 tolerance for score comparisons. This is
conversion verification, not a new estimate of predictive accuracy. An incomplete export
has no valid manifest and must not be installed in the app.

Copy only these runtime assets to the app; do not package participant validation data:

```sh
mkdir -p ../cognitodraw/assets/models/dinov2
cp artifacts/mobile/dinov2/encoder.onnx \
  artifacts/mobile/dinov2/heads.json \
  artifacts/mobile/dinov2/manifest.json \
  artifacts/mobile/dinov2/DINOv2-LICENSE \
  ../cognitodraw/assets/models/dinov2/
```

The generated `validation/` directory contains local RGB, preprocessed RGB, float32
embedding references, and a score report for Kotlin/Android parity tests. It stays out
of the application bundle and source control. See the app README for Android test commands.
