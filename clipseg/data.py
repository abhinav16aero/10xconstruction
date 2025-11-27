import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import ConcatDataset, Dataset
from transformers import CLIPSegProcessor


@dataclass
class SplitPaths:
    images: Path
    annotations: Path


@dataclass
class DatasetSpec:
    name: str
    root: Path
    prompts: Sequence[str]


DATASETS: Sequence[DatasetSpec] = (
    DatasetSpec(
        name="cracks",
        root=Path("data/cracks"),
        prompts=("segment crack", "segment wall crack"),
    ),
    DatasetSpec(
        name="taping",
        root=Path("data/drywall_join"),
        prompts=("segment taping area", "segment drywall seam", "segment joint"),
    ),
)


def get_split_paths(spec: DatasetSpec, split: str) -> SplitPaths:
    images = spec.root / split
    annotations = images / "_annotations.coco.json"
    if not annotations.exists():
        raise FileNotFoundError(f"Missing annotations for {spec.name} {split}: {annotations}")
    return SplitPaths(images=images, annotations=annotations)


class CocoSegDataset(Dataset):
    """
    Minimal COCO -> binary mask dataset for CLIPSeg.
    Produces:
      - pixel_values: (3, H, W)
      - input_ids, attention_mask
      - labels: (H, W) float {0,1} resized to model target size
    """

    def __init__(
        self,
        spec: DatasetSpec,
        split_paths: SplitPaths,
        processor: CLIPSegProcessor,
        random_prompt: bool = True,
        max_samples: Optional[int] = None,
        target_size: int = 352,
    ) -> None:
        self.spec = spec
        self.processor = processor
        self.random_prompt = random_prompt
        self.target_size = target_size

        self.coco = COCO(str(split_paths.annotations))

        filtered: List[int] = []
        for img_id in self.coco.getImgIds():
            anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))
            if not anns:
                continue
            info = self.coco.loadImgs(img_id)[0]
            mask = np.zeros((info["height"], info["width"]), dtype=np.uint8)
            for ann in anns:
                try:
                    mask = np.maximum(mask, self.coco.annToMask(ann))
                except Exception:
                    continue
            if mask.sum() == 0:
                continue
            filtered.append(img_id)

        self.img_ids = filtered[:max_samples] if max_samples else filtered
        self.images_dir = split_paths.images

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_id = self.img_ids[idx]
        info = self.coco.loadImgs(img_id)[0]
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))

        mask = np.zeros((info["height"], info["width"]), dtype=np.uint8)
        for ann in anns:
            try:
                mask = np.maximum(mask, self.coco.annToMask(ann))
            except Exception:
                # Skip malformed polygons/RLEs.
                continue
        mask = torch.from_numpy(mask).float()
        # Resize mask to model expected size using nearest to preserve binary labels.
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = F.interpolate(mask, size=(self.target_size, self.target_size), mode="nearest").squeeze(0).squeeze(0)

        prompt = random.choice(self.spec.prompts) if self.random_prompt else self.spec.prompts[0]
        image_path = self.images_dir / info["file_name"]
        image = Image.open(image_path).convert("RGB")

        text_inputs = self.processor.tokenizer(
            prompt,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        image_inputs = self.processor.image_processor(images=[image], return_tensors="pt")
        encoded = {**text_inputs, **image_inputs}
        example = {k: v.squeeze(0) for k, v in encoded.items()}
        example["labels"] = mask
        return example


def build_datasets(
    processor: CLIPSegProcessor,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    target_size: int = 352,
) -> Tuple[Dataset, Dict[str, Dataset]]:
    train_parts: List[Dataset] = []
    val_sets: Dict[str, Dataset] = {}
    for spec in DATASETS:
        train_paths = get_split_paths(spec, "train")
        val_paths = get_split_paths(spec, "valid")
        train_ds = CocoSegDataset(
            spec=spec,
            split_paths=train_paths,
            processor=processor,
            random_prompt=True,
            max_samples=max_train,
            target_size=target_size,
        )
        if len(train_ds) > 0:
            train_parts.append(train_ds)
        val_ds = CocoSegDataset(
            spec=spec,
            split_paths=val_paths,
            processor=processor,
            random_prompt=False,
            max_samples=max_val,
            target_size=target_size,
        )
        if len(val_ds) > 0:
            val_sets[spec.name] = val_ds
    train_ds = ConcatDataset(train_parts)
    return train_ds, val_sets
