import torch
import torch.nn.functional as F


def bce_dice_loss(logits: torch.Tensor, labels: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Binary cross-entropy + Dice to help thin structures."""
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    probs = torch.sigmoid(logits)
    inter = (probs * labels).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + labels.sum(dim=(1, 2))
    dice = 1 - ((2 * inter + smooth) / (denom + smooth))
    return bce + dice.mean()
