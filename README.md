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
