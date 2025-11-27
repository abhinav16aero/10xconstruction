# Prompted Segmentation for Drywall QA

CLIPSeg fine-tuning for two prompts:
- `segment crack` (cracks dataset)
- `segment taping area` (drywall seams)

Outputs: single-channel PNG masks matching source image size with values `{0,255}` and filenames like `123__segment_crack.png`.

## Project Layout
- `train.py` — main entrypoint for training/eval/prediction.
- `clipseg/` — modular package:
  - `data.py` — dataset specs, COCO loading, prompt tokenization, mask prep.
  - `engine.py` — train loop, evaluation (mIoU/Dice), prediction export.
  - `losses.py` — BCE + Dice loss helper.
  - `utils.py` — seeding + Hugging Face cache defaults (uses `hf_cache/`).
- `clipseg_train.py` — legacy shim that calls `train.py`.
- `.gitignore` — ignores data/cache/outputs and editor/env files.

## Setup
```bash
pip install torch==2.2.2+cpu torchvision==0.17.2+cpu torchaudio==2.2.2+cpu -f https://download.pytorch.org/whl/torch_stable.html
pip install transformers==4.39.3 timm==0.9.16 opencv-python pycocotools matplotlib pillow tqdm
```

Datasets should be unpacked under:
- `data/cracks/{train,valid,test}/_annotations.coco.json`
- `data/drywall_join/{train,valid}/_annotations.coco.json`

## Usage
Train and optionally export a few sample masks:
```bash
python train.py \
  --epochs 1 \
  --batch-size 2 \
  --max-train 30 \
  --max-val 8 \
  --output outputs/run_demo \
  --predict \
  --predict-samples 3
```

Key options:
- `--max-train`, `--max-val` to subsample for quick runs; omit for full datasets.
- `--threshold` (default 0.5) for binarizing predictions.
- `--model-path` to point to a different CLIPSeg checkpoint.

## Notes
- Uses BCE + Dice loss to help thin crack structures.
- Filters out empty/malformed masks during dataset construction.
- Hugging Face cache is set to `hf_cache/` to avoid permission issues; adjust via env if needed (`HF_HOME`, `TRANSFORMERS_CACHE`).
- Disk is tight; avoid storing large outputs under version control. `.gitignore` excludes `data/`, `hf_cache/`, and `outputs/`.
