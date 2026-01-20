# ResNet-34 on Oxford 102 Flowers (Training + Interpretability)

This repo contains a **from-scratch PyTorch implementation of ResNet-34** (BasicBlock + ResNet modules), trained on the **Oxford 102 Flower Dataset**, along with **interpretability visualizations** (feature maps, activation maps, and learned filters).

> Main artifact: `a2_bonus_resnet_Interpretability.ipynb`

---

## What’s implemented

### Part 1 — Model + Training
- **ResNet-34 architecture** (modular PyTorch code: `BasicBlock`, `ResNet`, `resnet34()`).
- Custom dataset loader for Oxford 102 flowers (`Oxford102Dataset`) + split function.
- Standard preprocessing + augmentation:
  - resize, random crop, horizontal flip
  - color jitter, random rotation
  - ImageNet normalization
- Training loop with:
  - **early stopping**
  - **ReduceLROnPlateau** scheduler
  - accuracy tracking + plots

### Part 2 — Interpretability
- **Feature map visualization** using forward hooks for:
  - early layer: `conv1`
  - middle layer: `layer2`
  - late layer: `layer4`
- **Post-activation (ReLU) map** visualization using hooks.
- **First-layer filter visualization** from `model.conv1.weight`.

---

## Results (from the notebook run)
- **Test Accuracy: 87.23%**
- Training showed stable convergence and benefited from early stopping.

---