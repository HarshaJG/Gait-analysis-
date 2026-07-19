# GLFE ResNet Re-ID Project

This repository is a cleaned, GitHub-friendly version of the Colab notebook.
The notebook is split into reusable Python modules and runnable scripts.

## Structure

- `glfe_resnet_reid/` - reusable package code
- `scripts/train.py` - training entrypoint
- `scripts/evaluate.py` - retrieval / CMC / mAP evaluation
- `scripts/infer.py` - single-image inference
- `requirements.txt` - Python dependencies

## Setup

1. Create a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Put your dataset under `data/` in this layout:

```text
data/
  bounding_box_train/
  bounding_box_test/
```

4. Adjust defaults in `glfe_resnet_reid/config.py` if needed.

## Train

```bash
python scripts/train.py
```

## Evaluate

```bash
python scripts/evaluate.py
```

## Inference

```bash
python scripts/infer.py --image path/to/image.jpg
```

## Notes

- The original notebook mixed training, testing, plotting, and exploratory analysis cells.
- This version separates the core Re-ID pipeline so it is easier to maintain and upload to GitHub.
- Checkpoints and dataset files are ignored by default so the repo stays lightweight.
