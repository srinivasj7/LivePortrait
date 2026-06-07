# Local changes (offline hardening + data processing)

This document describes local modifications to this LivePortrait checkout and how
to run things. It does not replace the upstream `readme.md`.

Branch: `offline-network-hardening`

---

## 1. Environment / GPU fix (onnxruntime)

**Symptom:** `Failed to load library libonnxruntime_providers_cuda.so ... libcublasLt.so.11:
cannot open shared object file`, after which ONNX Runtime silently ran on CPU.

**Cause:** the installed `onnxruntime-gpu` was the **CUDA 11.8** build, but this machine
only has CUDA 12 / 13.

**Fix applied (in the `LivePortrait` conda env):**

```bash
conda activate LivePortrait
pip uninstall -y onnxruntime-gpu
pip install onnxruntime-gpu==1.18.0 \
  --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/
```

The CUDA-12 build needs `libcudnn.so.8` / `libcublasLt.so.12`, which are bundled in the
env's `nvidia/*` packages but not on the loader path. A conda activation hook adds them
automatically:

```
$CONDA_PREFIX/etc/conda/activate.d/zz_onnxruntime_cuda_libs.sh
```

After this, `CUDAExecutionProvider` loads on a clean `conda activate LivePortrait` — no
manual `LD_LIBRARY_PATH` needed.

---

## 2. Network / privacy hardening

Goal: no user data leaves the machine, and no models are silently fetched.

**What changed (commit `harden: prevent any data egress / network access`):**

- **Gradio public tunnel disabled.** `app.py` / `app_animals.py` now call
  `demo.launch(..., share=False)` unconditionally — `--share` can no longer route your
  media through Gradio's relay servers.
- **Telemetry disabled** in all entrypoints: `GRADIO_ANALYTICS_ENABLED=False`,
  `HF_HUB_DISABLE_TELEMETRY=1`, plus `analytics_enabled=False` on the Gradio Blocks, and
  the Google-font fetch removed.
- **Offline mode** in all entrypoints: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
  (set before heavy imports).
- **insightface downloads neutralized.** `download_file()` now raises in offline mode and
  the download URL constants are blanked, so a *missing* weight fails loudly instead of
  triggering a network fetch.

Entrypoints carrying the env block: `app.py`, `app_animals.py`, `inference.py`,
`inference_animals.py`, `speed.py`, `process_data_MEAD.py`, `process_data_HEAD.py`.

> Note: because offline mode is forced, all required weights must already exist under
> `pretrained_weights/`. If a weight is genuinely missing you'll get a clear offline error
> rather than an auto-download. Temporarily unset `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`
> if you ever need to pull a new model.

---

## 3. `process_data_HEAD.py` — keypoint extraction over any video tree

Adapted from `process_data_MEAD.py`. The MEAD script is hard-coded to a single
subject/emotion/level/angle, expects the full MEAD folder layout, and requires paired
audio — so it processed 0 of the local videos. `process_data_HEAD.py` removes those
constraints.

**What it does**

- Recursively finds **every** video under `--dataset_path` (no subject/emotion/angle
  filtering). Supported extensions: `.mp4 .avi .mov .mkv .webm`.
- For each clip: detects/crops the face, runs the LivePortrait motion extractor, and saves
  the per-frame expression deltas as a tensor of shape `[num_frames, 63]`.
- Mirrors the input structure into the output, e.g.
  `front/angry/level_1/001.mp4` → `<out>/front/angry/level_1/kp_sequences/001.pt`.
- Writes `<out>/statistic.pt` with the global `mean` / `std` over all frames (streaming
  accumulation, so memory stays flat).
- **No audio required.**
- **Resumable:** clips whose `.pt` already exists are skipped (and still folded into the
  statistics). Use `--overwrite` to reprocess.

**Run**

```bash
cd /media/bitlockermount/ai/companion/LivePortrait
conda activate LivePortrait
python process_data_HEAD.py --dataset_path ../video/ --output_path ../processed_video
```

Run in the background with a log:

```bash
mkdir -p logs
nohup python -u process_data_HEAD.py \
  --dataset_path ../video/ --output_path ../processed_video \
  > logs/process_head.log 2>&1 &
tail -f logs/process_head.log     # watch progress
```

**Options**

| Flag | Default | Meaning |
|---|---|---|
| `--dataset_path` | (required) | Root dir scanned recursively for videos. |
| `--output_path` | `./data/processed_HEAD` | Where `.pt` sequences and `statistic.pt` are written. |
| `--device` | `cuda` | `cuda` or `cpu`. |
| `--image_size` | `256` | Crop/resize size fed to the motion extractor. |
| `--overwrite` | off | Reprocess clips even if their `.pt` already exists. |

**Notes**

- Expect a multi-hour run for large datasets (~1.5–2 s per clip on GPU).
- A `cudnnException ... CUDNN_STATUS_NOT_SUPPORTED` warning may print; it's benign —
  PyTorch falls back to another conv algorithm and output is unaffected.
- Clips where no face is detected are counted as `failed/no-face` and skipped; a summary
  line (`processed=… skipped=… failed/no-face=… total=…`) prints at the end.

**Expected input layout (this dataset)**

```
../video/<angle>/<emotion>/level_<N>/<clip>.mp4
# angles:   down, front, left_30, left_60, right_30, right_60, top
# emotions: angry, contempt, disgusted, fear, happy, neutral, sad, surprised
# levels:   level_1, level_2, level_3
```

---

## 4. Credits

- **LivePortrait** — the base portrait-animation framework.
  https://github.com/KwaiVGI/LivePortrait
- **LivePortrait-AudioDriven** by **Hekenye** — `process_data_HEAD.py` is adapted from
  `process_data_MEAD.py` in this project (audio-driven extension of LivePortrait).
  https://github.com/Hekenye/LivePortrait-AudioDriven

`process_data_MEAD.py` / `process_data_HEAD.py` derive from LivePortrait-AudioDriven, which
is distributed under the **MIT License**:

```
MIT License

Copyright (c) 2024 Kuaishou Visual Generation and Interaction Center

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

> Note: the upstream license also flags that the bundled InsightFace models are for
> non-commercial research use only — replace them for commercial use.
