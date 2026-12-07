<div align="center">

# Sparse-WAM

**Accelerating World Action Models via Action-Guided Sparse Imagination**

*Imagine less. Act with focus.*

[![Project page](examples/image/badges/project.svg)](https://rockylix.github.io/Sparse-WAM.github.io/)
[![arXiv](examples/image/badges/arxiv.svg)](https://arxiv.org/abs/2609.38984)
[![Checkpoints](examples/image/badges/checkpoint.svg)](#checkpoints)
[![Documentation](examples/image/badges/docs.svg)](docs/rtx4090.md)

![Python 3.13](examples/image/badges/python.svg)
![PyTorch 2.14.1](examples/image/badges/pytorch.svg)
![GPU: RTX 4090](examples/image/badges/gpu.svg)

</div>

<div align="center">

Xinling Xie<sup>1,2,*,†</sup> · Haodong Wang<sup>2,*</sup> · Jiazhi Mi<sup>2</sup> · Zhiming Liu<sup>3</sup> · Zicong Hong<sup>4</sup><br>
Xiaoyi Pang<sup>2</sup> · Qianli Liu<sup>2</sup> · Yangjia Hu<sup>2</sup> · Ying Chen<sup>2</sup> · Zhengyang Yan<sup>2</sup> · Song Guo<sup>2</sup>

<sup>1</sup> NJU &nbsp;·&nbsp; <sup>2</sup> HKUST &nbsp;·&nbsp; <sup>3</sup> HIT &nbsp;·&nbsp; <sup>4</sup> EPFL

<sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Work done during an internship at HKUST</sub>

</div>

---

**Sparse-WAM** accelerates world action models at inference time, with **no retraining**. One full
conditional pass measures how strongly action tokens attend to each future frame; every later
denoising step recomputes only the future tokens that matter and reuses cached predictions for the
rest. Observations and actions are never pruned.

<table>
<tr>
<td width="25%" align="center"><b>1.85&times;</b><br><sub>faster · Cosmos3-Edge<br>on RoboLab-120</sub></td>
<td width="25%" align="center"><b>1.98&times;</b><br><sub>faster · FastWAM-Joint<br>on LIBERO</sub></td>
<td width="25%" align="center"><b>50.35%</b><br><sub>fewer FLOPs<br>than dense</sub></td>
<td width="25%" align="center"><b>2.08&times;</b><br><sub>faster · real robot<br>242 ms per chunk</sub></td>
</tr>
</table>

## Contents

- [Overview](#overview)
- [Method](#method)
- [Results](#results)
- [Model support](#model-support)
- [Checkpoints](#checkpoints)
- [News](#news)
- [Installation](#installation)
- [Example](#example)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Development](#development)
- [License](#license)
- [Citation](#citation)

## Overview

Sparse-WAM speeds up world action models without retraining. The demo pairs the robot's observations
(left) with the future frames it imagines (right) as it puts the lizards in the bin.

[![Observed and imagined robot views: the left shows the current chunk and the right shows denoising followed by four predictions.](examples/image/edge-visual.webp)](examples/image/edge-visual.mp4 "Open the full-resolution video")

The interactive version of this demo, with per-token selection overlays for several tasks, is on the
[project page](https://rockylix.github.io/Sparse-WAM.github.io/#sparse-animation).

## Method

**Sparse-WAM** uses a single full conditional pass at the start of each action chunk to measure how
strongly action tokens attend to different regions of each future frame. It selects action-relevant
tokens for each frame and spatial anchors shared across frames. Subsequent sparse passes recompute
only the selected future tokens and reuse cached predictions for the remaining regions. Action
predictions are updated at every denoising step.

We designed **Pilot**, our inference engine, alongside Sparse-WAM to keep sparse execution efficient.
Pilot scores tokens using statistics from the full attention pass, reuses the selection across
denoising steps, and packs the retained tokens into a shorter sequence for the Transformer.

[![Sparse-WAM architecture: action-guided token selection and sparse execution](examples/image/architecture.png)](examples/image/architecture.pdf)

See [docs/method.md](docs/method.md) for the selection, sparse-execution and caching semantics.

## Results

Results from [Tables 1–2 of the paper](https://arxiv.org/pdf/2609.38984v1#page=7), measured on an
NVIDIA RTX 4090:

| Backbone / benchmark | Dense success rate | Sparse-WAM success rate | Speedup | FLOPs / dense |
|---|---:|---:|---:|---:|
| **Cosmos3-Edge / RoboLab-120** | 22.90% | **23.00%** | **1.85×** | 60.73% |
| FastWAM-Joint / LIBERO | 98.75% | 98.45% | **1.98×** | 49.65% |
| Cosmos3-Nano-Policy / RoboLab-120 | 36.75% | 35.50% | **1.81×** | 59.78% |

Speedups compare optimized Sparse-WAM with dense eager inference and include execution optimizations.
FLOPs are relative to each dense backbone.

### Robustness on LIBERO-Plus

Robust experiments on LIBERO-Plus with FastWAM-Joint.

| Method | Average success | Latency per action chunk | Speedup |
|---|---:|---:|---:|
| FastWAM (action-only) | 51.96% | 90.1 ms | 4.79× |
| FastWAM-Joint (dense) | 70.89% | 431.7 ms | 1.00× |
| **FastWAM-Joint + Sparse-WAM** | **70.00%** | **221.0 ms** | **1.95×** |

### Real-world

On an AgileX Cobot Magic, Sparse-WAM reaches 75.00% average success at 242 ms per action chunk
(2.08× over the 501 ms dense baseline). Per-task success rates and latency are in Table 4 of the paper,
and the comparison videos are on the [project page](https://rockylix.github.io/Sparse-WAM.github.io/#real-world).

## Model support

| Backbone | Status | Guide |
|---|---|---|
| NVIDIA Cosmos3 Edge (DROID) | ✅ Supported | [docs/rtx4090.md](docs/rtx4090.md) |
| FastWAM-Joint (LIBERO) | ✅ Supported | [docs/fastwam_joint.md](docs/fastwam_joint.md) |
| Cosmos3 Nano Policy | 🚧 Adapter present, not released | [docs/backbone_differences.md](docs/backbone_differences.md) |

## Checkpoints

Model weights are not bundled with this repository.

- [NVIDIA Cosmos3 Edge (DROID) on Hugging Face](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)
- [FastWAM-Joint (LIBERO) on ModelScope](https://www.modelscope.cn/models/Mikuz12/Spec-Wam-libero)

## News

- **[2026.12.04]** Documentation restructured with a table of contents, repository layout and development guide; [project page](https://rockylix.github.io/Sparse-WAM.github.io/) refreshed with interactive demos.
- **[2026.11.27]** **FastWAM-Joint** support on LIBERO added to the inference interface.
- **[2026.11.25]** Initial release with **Cosmos3 Edge** support.

## Installation

Use Linux x86_64, an NVIDIA RTX 4090 and a CUDA 13-compatible NVIDIA driver.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/); Python 3.13 and the inference
dependencies are managed by the project lockfile.

```bash
git clone https://github.com/Rockylix/Sparse-WAM.git
cd Sparse-WAM
uv sync --locked --extra edge
source .venv/bin/activate
```

Keep the complete source checkout: the vendored runtimes are required for inference. The commands
above install Edge. For FastWAM-Joint, use `uv sync --locked --extra fastwam-joint` and follow the
[LIBERO setup and Python example](docs/fastwam_joint.md).

| Requirement | Version |
|---|---|
| OS | Linux x86_64 |
| Python | 3.13 (pinned by `.python-version`) |
| PyTorch | 2.14.1+cu130 |
| GPU | NVIDIA RTX 4090 (24 GB) |
| Driver | CUDA 13-compatible |

## Example

Prepare the official Edge DROID checkpoint and a recorded observation, then run Sparse-WAM offline:

```bash
python tools/prepare_smoke.py
python examples/infer_edge.py \
  --checkpoint-path checkpoints/edge \
  --observation outputs/smoke/observation.npz \
  --native-config configs/smoke_edge.json \
  --output outputs/example/edge_action.npz
```

Model downloads may require Hugging Face access. The example saves predicted `[32, 8]` actions and a
JSON run summary. Use a new output path for subsequent runs. For the dense control, add
`--mode dense --execution eager`.

The same interface is available from Python:

```python
from sparse_wam import SparseWAMConfig
from sparse_wam.service import create_service

config = SparseWAMConfig("edge", execution="eager")
service, args = create_service(config, checkpoint="checkpoints/edge", mode="sparse", seed=0)
result = service.infer(observation)   # {"action": ndarray[32, 8], ...}
```

See [docs/api.md](docs/api.md) for the full input contract.

## Repository layout

```text
├── src/sparse_wam/       # Public API, selection/scoring, packing, controller, backends
├── configs/              # Exported method summaries and native smoke configurations
├── examples/             # Offline inference scripts and figure assets
├── docs/                 # Installation, API, method, validation and benchmark notes
├── tests/                # CPU test suite: math, lifecycle and interface contracts
├── tools/                # Asset preparation, source provenance, benchmarks, build checks
└── vendor/               # Pinned native runtimes (Edge, Nano, FastWAM-Joint)
```

`vendor/` and `src/sparse_wam/layout.py` are pinned snapshots verified by
`tools/check_sources.py` against `SOURCE_MANIFEST.json`. Do not modify them as a side effect of
unrelated work; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

| Document | Contents |
|---|---|
| [RTX 4090 guide](docs/rtx4090.md) | Edge installation, model assets, offline inference, benchmarks |
| [FastWAM-Joint](docs/fastwam_joint.md) | LIBERO setup and a single-observation example |
| [Python API](docs/api.md) | Public entry points, observation contracts, execution lifecycle |
| [Method](docs/method.md) | Selection, sparse execution and velocity caching semantics |
| [Validation](docs/validation.md) | Software checks, model smoke, acceptance criteria |
| [Backbone differences](docs/backbone_differences.md) | Edge vs. Nano runtime properties |

## Development

```bash
uv sync --locked --only-group dev
pytest -q                                   # CPU contracts only; no checkpoints loaded
ruff check src tests tools examples
python tools/check_sources.py               # verify pinned vendor hashes
```

These checks run on CPU and do not load production checkpoints or prove GPU performance. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [docs/validation.md](docs/validation.md) for the full release
checklist, including `uv lock --check`, CLI/example help output and source/wheel build verification.

## License

The project is distributed under **OpenMDW-1.1** with **MIT** components; vendored runtimes retain
their original licenses. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you find Sparse-WAM useful in your research, please cite:

```bibtex
@misc{xie2026sparsewamacceleratingworldaction,
  title={Sparse-WAM: Accelerating World Action Models via Action-Guided Sparse Imagination},
  author={Xinling Xie and Haodong Wang and Jiazhi Mi and Zhiming Liu and Zicong Hong and Xiaoyi Pang and Qianli Liu and Yangjia Hu and Ying Chen and Zhengyang Yan and Song Guo},
  year={2026},
  url={https://arxiv.org/abs/2609.38984}
}
```
