# FLiTo Studio

A minimal, local-first web studio and memory-safe launcher for **[Apple FLiTo](https://huggingface.co/apple/FLiTo)** — fast 1-step & 4-step image-to-3D generation on Apple Silicon (MLX) and NVIDIA GPUs.

- **Weights (Hugging Face):** [apple/FLiTo](https://huggingface.co/apple/FLiTo)
- **Official Code (GitHub):** [apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito)
- **Project Page:** [apple-aiml-research.github.io/ml-flito](https://apple-aiml-research.github.io/ml-flito/)

<p align="center">
  <img src="docs/preview-1.jpg" width="32%" alt="FLiTo Studio 3D Gaussian Splat preview" />
  <img src="docs/preview-2.jpg" width="32%" alt="FLiTo Studio reverse orbit view" />
  <img src="docs/preview-3.jpg" width="32%" alt="FLiTo Studio elevated orbit view" />
</p>

---

## Agent 1-Liner Setup Prompt

Copy and paste this into your coding agent (Antigravity, Claude Code, Codex, Cursor) inside this repo:

> Inspect my machine (OS, Apple Silicon vs NVIDIA GPU, RAM, free disk, Xcode Metal Toolchain / CUDA), clone `https://github.com/apple-aiml-research/ml-flito.git` with `--recurse-submodules --single-branch` into `./ml-flito` if missing, install the lean Pixi `infer` environment (`PIXI_ENV=infer bash env/setup_mac.sh` on macOS or `PIXI_ENV=infer bash env/setup.sh` on Linux), optionally run `pixi run -e infer setup_mtlgemm` (if macOS Metal Toolchain is present) and `pixi run -e infer setup_pbr_mesh` (if I have ≥15 GB free disk), download `flito_1step.ckpt` (and `flito_4step_dmdinit.ckpt` if space permits) plus `lito_new_ft_voxel.ckpt` and `lito_ovoxel_head.ckpt` from `https://huggingface.co/apple/FLiTo` into `ml-flito/artifacts/checkpoints/v1.0/` via `lito.eval_scripts.st_model_utils.fetch_checkpoint`, then launch `./start.sh` (or `./start.sh --lite` if RAM ≤ 24 GB) and verify `http://localhost:8000` is healthy.

---

## Features

- **Full-bleed 3D viewport:** Drag-and-drop, click, or paste (`⌘V` / `Ctrl+V`) an image to generate 3D Gaussians in seconds (~3.2 s for 1-step on M5 Max, ~0.2 s on B200/H100). Also supports dropping local `.ply`, `.spz`, or `.glb` files directly to inspect.
- **Three 3D outputs from the same generation:**
  - **Splats** (`.ply` / `.spz`): Native 3D Gaussian Splatting — fastest, highest visual fidelity.
  - **SDF** (`.glb`): Clean FlexiCubes triangle mesh with vertex colors for Blender, engines, or 3D printing.
  - **PBR** (`.glb`, experimental): Relightable mesh with per-vertex base color, metallic, roughness, and alpha via O-Voxel + TRELLIS.2 decoders.
- **Memory-safe single-model hot-swapping:** Loads one generator at a time (`1-step` by default) to avoid OOM on Apple Silicon unified memory. Switching between `1-step` and `4-step` unloads the active slot and flushes Python GC, PyTorch MPS, and MLX caches before loading the next model.
- **Zero upstream edits:** `studio.py` wraps `ml-flito/demos/flito/fastapi_flito_demo.py` cleanly at runtime — serving this studio at `/` while keeping Apple's original interface at `/official`.
- **Progressive disclosure & Dark/Light studio themes:** Calm floating dock, slide-over `Controls` and `History` drawers, interactive mesh environment lighting (`Light`), and keyboard shortcuts (`R` reset view, `F` fullscreen, `Esc` close panels).

---

## Manual Setup

### 1. Clone upstream `ml-flito`

```bash
git clone --recurse-submodules --single-branch https://github.com/apple-aiml-research/ml-flito.git ml-flito
```

### 2. Install environment

**macOS (Apple Silicon, macOS 14+):**
```bash
cd ml-flito
PIXI_ENV=infer bash env/setup_mac.sh
pixi run -e infer setup_mtlgemm    # optional: Metal FlexGEMM (faster SDF & PBR meshes; requires Xcode Metal Toolchain)
pixi run -e infer setup_pbr_mesh   # optional: fast-simplification for --enable_pbr_mesh
cd ..
```

**Linux (NVIDIA GPU, CUDA 12.8):**
```bash
cd ml-flito
PIXI_ENV=infer bash env/setup.sh
pixi run -e infer setup_pbr_mesh   # optional: FlexGEMM + fast-simplification for PBR mesh
cd ..
```

### 3. Launch

```bash
./start.sh
```

Open **http://localhost:8000** (first startup downloads the selected checkpoint plus runtime weights — DINOv2, BRIA RMBG-2.0, VGG16, TRELLIS VAE, and TRELLIS.2 decoders if PBR is enabled — ~8–10 GB total, cached once).

#### Launch Options

```bash
./start.sh                                      # default: 1-step (hot-swap 4-step) + SDF + PBR mesh on port 8000
./start.sh --lite                               # lowest memory: skips TRELLIS.2 PBR decoders
./start.sh --port 8080                          # custom port
./start.sh --checkpoint_url flito_4step_dmdinit # start directly with 4-step
```

---

## Optional: GPU Background Removal on macOS

By default, background removal uses [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) (CC-BY-NC-4.0, non-commercial use only). On macOS it falls back to CPU ONNX (~7 s) until your Hugging Face account has access to the gated PyTorch weights (~1 s on Apple GPU):

1. Accept the terms at https://huggingface.co/briaai/RMBG-2.0
2. Sign in once: `pixi run -e infer hf auth login` (inside `ml-flito/`)
3. Restart `./start.sh`

For a permissively licensed background remover, pass `--rembg_model u2net` to `./start.sh`.

---

## Pretrained Checkpoints ([apple/FLiTo](https://huggingface.co/apple/FLiTo))

| Checkpoint | Size | M5 Max | H100 / B200 | Notes |
|---|---:|---:|---:|---|
| `flito_1step.ckpt` | 4.1 GB | ~3.2 s | 0.2 s | Default 1-step generator |
| `flito_4step_dmdinit.ckpt` | 3.6 GB | ~8.5 s | 0.4 s / 0.3 s | 4-step generator (DMD init) |
| `flito_4step_mfinit.ckpt` | 4.1 GB | ~9.0 s | 0.5 s / 0.4 s | 4-step generator (MF init) |
| `flito_teacher_fm.ckpt` | 3.6 GB | ~188 s | 6.5 s / 5.1 s | 25-step flow-matching teacher |
| `lito_new_ft_voxel.ckpt` | 1.1 GB | — | — | Fine-tuned voxel decoder (SDF & PBR cells) |
| `lito_ovoxel_head.ckpt` | 0.33 GB | — | — | O-Voxel head for PBR meshes |

---

## Architecture

```text
.
├── start.sh          # Cross-platform Pixi launcher
├── studio.py         # FastAPI wrapper: mounts web/, adds memory-safe /switch-model & cache cleanup
├── web/
│   ├── index.html    # Minimal viewport-first markup
│   ├── styles.css    # Monochrome studio dark/light theme & B&W frosted loader
│   └── app.js        # Three.js + SparkJS 3DGS/GLB viewer, SSE streaming, lighting & export
└── ml-flito/         # Cloned upstream apple-aiml-research/ml-flito (gitignored)
```

---

## Licenses & Acknowledgements

- **FLiTo Studio (`studio.py`, `start.sh`, `web/`):** [MIT License](LICENSE).
- **FLiTo Code & Checkpoints:** Released by Apple under the Apple Machine Learning Research licenses (`LICENSE` & `LICENSE_MODEL` in [apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito) and [apple/FLiTo](https://huggingface.co/apple/FLiTo)).
- **Third-Party Runtime Weights:** DINOv2 (Apache-2.0), TRELLIS / TRELLIS.2 (MIT), BRIA RMBG-2.0 (CC-BY-NC-4.0, non-commercial only). See upstream [ACKNOWLEDGEMENTS](https://github.com/apple-aiml-research/ml-flito/blob/main/ACKNOWLEDGEMENTS).
