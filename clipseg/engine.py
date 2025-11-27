from pathlib import Path
from typing import Dict

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

from .losses import bce_dice_loss


@torch.no_grad()
def evaluate(
    model: CLIPSegForImageSegmentation,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    intersections, unions, dice_parts = [], [], []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        inter = (preds * labels).sum(dim=(1, 2))
        union = preds.sum(dim=(1, 2)) + labels.sum(dim=(1, 2)) - inter
        dice = (2 * inter) / (preds.sum(dim=(1, 2)) + labels.sum(dim=(1, 2)) + 1e-6)

        intersections.append(inter.cpu())
        unions.append(union.cpu())
        dice_parts.append(dice.cpu())

    if not intersections:
        return {"mIoU": 0.0, "Dice": 0.0, "samples": 0}

    inter = torch.cat(intersections)
    uni = torch.cat(unions)
    dice_all = torch.cat(dice_parts)
    miou = float(((inter + 1e-6) / (uni + 1e-6)).mean())
    mdice = float(dice_all.mean())
    return {"mIoU": miou, "Dice": mdice}


def train_one_epoch(
    model: CLIPSegForImageSegmentation,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()
        logits = model(**batch).logits
        loss = bce_dice_loss(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def predict_and_save(
    model: CLIPSegForImageSegmentation,
    processor: CLIPSegProcessor,
    spec_name: str,
    prompt: str,
    images_root: Path,
    ann_path: Path,
    device: torch.device,
    out_dir: Path,
    threshold: float = 0.5,
    max_samples: int = 3,
) -> None:
    coco = COCO(str(ann_path))
    img_ids = coco.getImgIds()[:max_samples]
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_id in tqdm(img_ids, desc=f"predict-{spec_name}", leave=False):
        info = coco.loadImgs(img_id)[0]
        image = Image.open(images_root / info["file_name"]).convert("RGB")
        inputs = processor(text=[prompt], images=[image], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        logits = model(**inputs).logits
        prob = torch.sigmoid(logits)[0].detach().cpu().numpy()

        prob_img = Image.fromarray((prob * 255).astype(np.uint8))
        prob_img = prob_img.resize((info["width"], info["height"]), Image.BILINEAR)
        binary = (np.array(prob_img) > int(threshold * 255)).astype(np.uint8) * 255

        out_name = f"{Path(info['file_name']).stem}__{prompt.replace(' ', '_')}.png"
        Image.fromarray(binary).save(out_dir / out_name)
