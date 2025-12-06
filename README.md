# HierCLIP

HierCLIP is a layer-wise hierarchical classifier that combines frozen CLIP encoders with a hierarchical relation propagation module, adaptive hierarchical weighting, and path-aware inference. The repository refactors the original HGCLIP codebase to focus on single-label per level prediction and path-weighted scoring.

## Highlights

- **Hierarchical relation propagation**: `src/models/text_hrhvp.py` implements HR-HVP layers that aggregate CLIP text embeddings across the class hierarchy without graph convolutions.
- **Adaptive weighting**: `src/models/adaptive_weight.py` implements the Adaptive Hierarchical Weighting (AHW) strategy that tracks smoothed cross-entropy per level and rescales losses automatically.
- **Per-level similarity**: `src/models/similarity.py` exposes a learnable temperature for each hierarchy layer.
- **Path-weighted inference**: `src/inference/predict.py` evaluates every valid class path (or beam) using aggregated level scores.
- **New training / evaluation scripts**: `train.py` and `evaluate.py` run end-to-end CIFAR-100 experiments with loss logging `{loss_ce, loss_cons, loss_path}` and accuracy metrics (per-level, leaf, full-path).

The legacy prompt-tuning implementations remain in the repository for archival purposes but are disabled. All active components now live under `src/`.

## Requirements

- Python 3.9+
- PyTorch ≥ 1.13 with CUDA support
- TorchVision ≥ 0.14
- DGL ≥ 1.1
- learn2learn ≥ 0.2.0 (tieredImageNet support)

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

HierCLIP now supports CIFAR-100, tieredImageNet, Oxford-IIIT Pets, Food-101 (coarse -> fine from `food-101_hierarchy.txt`), FGVC-Aircraft (manufacturer -> family -> variant), and the hierarchical ImageNet Breeds subsets **Living17**, **Entity30**, **NonLiving26**, and **Entity13**. Place CIFAR-100 under `./data/cifar100`, Pets under `./data/pets` (TorchVision will download if enabled), Food-101 under `./data/food-101/food-101` (keep `meta/` with `train.json` / `test.json` and `images/` intact), FGVC-Aircraft under `./data/fgvc-aircraft-2013b` (keep the `data/` folder with `images_*.txt` and `images/`), and ImageNet under `./data/imagenet`. TieredImageNet is downloaded via learn2learn into `~/data/tiered-imagenet` on first run. The ImageNet subsets expect (1) the original ImageNet images under `data/imagenet` and (2) the new hierarchy metadata inside `data/imagenet/imagenet_class_hierarchy/`. Each subset provides *source* and *target* domains (separate `*_source.txt` / `*_target.txt` mappings); pick which set of image paths to use by setting `dataset.domain` to `source` or `target` in the YAML config. All loaders expose the same three-layer hierarchy (root -> coarse -> fine). Pets uses TorchVision's `trainval` split for training and the official `test` split for evaluation; Food-101 uses a random 4/5-1/5 train/val split from its train list and evaluates on the official test set; FGVC-Aircraft trains on `train` and evaluates on `test` every epoch.

## Training

```bash
python train.py --config configs/cifar100_hierclip.yaml --dataset cifar100
python train.py --config configs/tieredimagenet_hierclip.yaml --dataset tieredimagenet
python train.py --config configs/pets_hierclip.yaml --dataset pets
python train.py --config configs/food101_hierclip.yaml --dataset food101
python train.py --config configs/fgvc_aircraft_hierclip.yaml --dataset fgvc_aircraft
python train.py --config configs/living17_hierclip.yaml --dataset living17
python train.py --config configs/entity30_hierclip.yaml --dataset entity30
python train.py --config configs/nonliving26_hierclip.yaml --dataset nonliving26
python train.py --config configs/entity13_hierclip.yaml --dataset entity13
```

Key behaviours:

- Loads CLIP ViT-B/16 encoders via `hgclip/clip`.
- Builds the CIFAR-100 hierarchy graph, transition matrices, and legal paths.
- Logs per-epoch summaries including losses, adaptive weights, and smoothed cross-entropy values.
- Evaluates validation accuracy (`level_k_acc`, `leaf_accuracy`, `path_accuracy`) every epoch and writes the best checkpoint to `outputs/cifar100/best_model.pt`.

Adjust hyperparameters in the respective config (e.g., `configs/living17_hierclip.yaml`). Set `dataset.domain: target` to switch to the target mapping files without touching the code.

## Evaluation

```bash
python evaluate.py \
  --config configs/cifar100_hierclip.yaml \
  --checkpoint outputs/cifar100/best_model.pt \
  --dataset cifar100
```

This script rebuilds the hierarchy, restores the HierCLIP model, and reports:

- `level_0_acc` (superclass accuracy)
- `level_1_acc` (fine-class accuracy)
- `leaf_accuracy`
- `path_accuracy` (full-path accuracy / FPA)

Beam search for inference can be enabled by setting `inference.beam_size` in the config; exhaustive path scoring is used by default.

## Path scoring

Candidate paths are now scored with a weighted *average* of log-probabilities. For batch index `b` and path index `k` with per-level weights `w[b, l]`, log-probs `logp[l, c](b)`, path matrix `P[k, l]`, and mask `M[k, l]` indicating which levels belong to path `k`:

```
numerator[b, k]   = sum_l M[k, l] * w[b, l] * logp[l, P[k, l]](b)
denominator[b, k] = sum_l M[k, l] * w[b, l]
S[b, k] = numerator[b, k] / denominator[b, k]
```

- Variable-length support: the mask `M` lets each path include only the levels it covers; for current fixed-depth datasets you can use an all-ones mask.
- Backward compatibility: when all paths share the same levels (the current datasets), `S[b, k] = S_old[b, k] / sum_l w[b, l]`; this batch-dependent constant keeps the path `argmax` identical to the previous weighted-sum scoring.

## Repository Layout

```
src/
  datasets/        # Hierarchy specs and CIFAR-100 loader
  inference/       # Path-weighted beam search
  losses/          # Cross-entropy, consistency KL, soft path loss
  metrics/         # Accuracy utilities
  models/          # HR-HVP text aggregator, adaptive weighting, HierCLIP core
  utils/logging.py # Text formatting helpers for console logs
configs/
  cifar100_hierclip.yaml
  tieredimagenet_hierclip.yaml
  food101_hierclip.yaml
  fgvc_aircraft_hierclip.yaml
  living17_hierclip.yaml
  entity30_hierclip.yaml
  nonliving26_hierclip.yaml
  entity13_hierclip.yaml
  defaults.yaml
train.py           # Main training loop
evaluate.py        # Evaluation entry point
```

The `hgclip/` directory retains the original CLIP vendor code and legacy prompt modules (now stubbed). The `zsclip/` and `fig/` folders remain unchanged for reference.

## Acknowledgements

This project continues to use CLIP weights and tokenizer code from OpenAI’s original implementation. Portions of the repository remain from the HGCLIP release by Peng Xia *et al.* – thank you for open-sourcing the baseline.
