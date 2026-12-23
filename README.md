# Attention-Based Explainability for Interpreting Birdsong Classification with Transformers

**MSc dissertation project — University of Hull (2026)**  
Jose Fernando Anchondo Ishida  
Best Project Award recipient

## Overview

This project investigates how attention-based explainability can help interpret predictions made by an Audio Spectrogram Transformer (AST) for birdsong classification. It combines transfer learning, audio processing, visual explanations and a perturbation-based faithfulness evaluation.

## Methodology

- Dataset: 20,000 original recordings across 20 bird species (1,000 per class), with a stratified 70/15/15 train/validation/test split.
- Audio: resampling to 16 kHz and training-only augmentation using Gaussian noise, time stretching, band-pass filtering and temporal shifts.
- Model: fine-tuning the pretrained `MIT/ast-finetuned-audioset-10-10.0.4593` checkpoint for 20 classes, with two training epochs.
- Explainability: Attention Rollout and gradient-weighted Attention Rollout (called Gradient Rollout in the notebook).
- Faithfulness: Incremental Deletion Test on 3,000 held-out samples, masking the least and most relevant spectrogram patches at 10%–90%.

## Results

| Metric | Recorded result |
| --- | ---: |
| Test accuracy | 89.13% |
| Macro F1 | 0.8913 |
| Mean confidence drop, least relevant patches | 15.74 percentage points |
| Mean confidence drop, most relevant patches | 74.70 percentage points |

The larger average drop observed when masking the most relevant patches supports the faithfulness of the gradient-based explanations under this perturbation protocol. These are recorded results from the original notebook, not independently reproduced here.

### Confusion matrix

![AST confusion matrix](results/confusion_matrix.png)

### Attention-based explanations

![Attention and gradient rollout](results/gradient_rollout.png)

### Faithfulness evaluation

![Incremental deletion test](results/deletion_test.png)

## Repository structure

- `birdsong_transformer_xai.ipynb`: documented experimental pipeline, saved results and bibliography.
- `results/`: selected figures extracted from the notebook.
- `requirements.txt`: initial dependency list based on imports; only the recorded Transformers version is pinned.
- `.gitignore`: excludes data, model checkpoints, environments and common generated artifacts.

## Running the notebook

1. Install Python and a compatible PyTorch build for your hardware, then install the dependencies in `requirements.txt`. The complete original environment has not been recovered; package compatibility (particularly audiomentations) may require adjustment.
2. Obtain the authorised audio recordings separately and organise them in `Bird_Audios/<species name>/<recording>` beside the notebook. The dataset and model weights are not distributed here. Exact recording selection and random augmentation are not fully pinned in the notebook.
3. Open the notebook in Jupyter and follow the sections in order. The original experiments used GPU/HPC infrastructure, and the complete training and evaluation pipeline is computationally demanding.
4. **Before running:** the original training setup deletes existing `checkpoint-*` directories inside `ast_bird_classifier/`. Use a fresh working directory or back up those checkpoints first.

This portfolio copy retains the original code cells; personal student identification and repetitive saved example outputs have been reduced. See the notebook's bibliography for methodological and software references. Review institutional publication permissions and recording licences before making this repository public.
