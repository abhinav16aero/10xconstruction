import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

from clipseg.data import DATASETS, build_datasets, get_split_paths
from clipseg.engine import evaluate, predict_and_save, train_one_epoch
from clipseg.utils import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CLIPSeg fine-tune for drywall/crack prompts (CPU-friendly).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-train", type=int, default=None, help="Limit training samples for quick runs.")
    parser.add_argument("--max-val", type=int, default=None, help="Limit validation samples for quick runs.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--model-path", type=str, default="CIDAS/clipseg-rd64-refined")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predict", action="store_true", help="Export masks for crack/taping splits after training.")
    parser.add_argument("--predict-samples", type=int, default=3, help="How many images per split to export.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPSegProcessor.from_pretrained(args.model_path)
    model = CLIPSegForImageSegmentation.from_pretrained(args.model_path)
    model.to(device)

    target_size = processor.image_processor.size.get("shortest_edge", 352)

    train_ds, val_sets = build_datasets(processor, args.max_train, args.max_val, target_size=target_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    val_loaders: Dict[str, DataLoader] = {
        name: DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)
        for name, ds in val_sets.items()
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    results: Dict[str, list] = {"train_loss": [], "val": []}
    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(model, train_loader, optimizer, device)
        epoch_metrics: Dict[str, Dict[str, float]] = {}
        for name, loader in val_loaders.items():
            metrics = evaluate(model, loader, device, threshold=args.threshold)
            epoch_metrics[name] = metrics
        results["train_loss"].append(avg_loss)
        results["val"].append(epoch_metrics)
        print(f"Epoch {epoch+1}/{args.epochs} - loss {avg_loss:.4f} - val {epoch_metrics}")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2))
    model.save_pretrained(args.output / "model")
    processor.save_pretrained(args.output / "processor")

    if args.predict:
        pred_dir = args.output / "pred_masks"
        for spec in DATASETS:
            split = "test" if (spec.root / "test" / "_annotations.coco.json").exists() else "valid"
            ann_path = get_split_paths(spec, split).annotations
            predict_and_save(
                model=model,
                processor=processor,
                spec_name=spec.name,
                prompt=spec.prompts[0],
                images_root=spec.root / split,
                ann_path=ann_path,
                device=device,
                out_dir=pred_dir / spec.name,
                threshold=args.threshold,
                max_samples=args.predict_samples,
            )


if __name__ == "__main__":
    main()
