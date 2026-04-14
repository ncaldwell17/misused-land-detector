#!/usr/bin/env python3

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from algorithms.sam.training.dataset import MisusedLandDataset
from algorithms.sam.training.model import SAM2SegmentationModel


load_dotenv()


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Error: {name} must be an integer, got {raw!r}.") from exc


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Error: {name} must be a float, got {raw!r}.") from exc


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = 2.0 * torch.sum(pred * target) + 1.0
    denominator = torch.sum(pred) + torch.sum(target) + 1.0
    return 1.0 - (numerator / denominator)


def combined_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(pred, target)
    dice = dice_loss(torch.sigmoid(pred), target)
    return bce + dice


def main() -> int:
    project_root = Path(__file__).resolve().parents[3]

    try:
        model_name = os.getenv("SAM2_MODEL_NAME", "sam2_hiera_tiny").strip() or "sam2_hiera_tiny"
        checkpoint_path = Path(
            os.getenv("SAM2_CHECKPOINT", f"algorithms/sam/checkpoints/{model_name}.pt")
        )
        model_cfg_name = os.getenv("SAM2_MODEL_CFG", model_name).strip() or model_name
        train_epochs = _get_int_env("TRAIN_EPOCHS", 30)
        train_batch_size = _get_int_env("TRAIN_BATCH_SIZE", 8)
        train_lr = _get_float_env("TRAIN_LR", 1e-4)
        train_output_dir = Path(
            os.getenv("TRAIN_OUTPUT_DIR", "algorithms/sam/checkpoints/finetuned/")
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    checkpoint_path = (project_root / checkpoint_path).resolve() if not checkpoint_path.is_absolute() else checkpoint_path
    train_output_dir = (project_root / train_output_dir).resolve() if not train_output_dir.is_absolute() else train_output_dir
    train_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (train_output_dir / "sam2_finetuned.pt").resolve()

    if not checkpoint_path.exists():
        print(f"Error: checkpoint does not exist: {checkpoint_path}", file=sys.stderr)
        return 1

    dataset_dir = Path(
        os.getenv("TRAIN_DATASET_DIR", "algorithms/sam/training_data")
    )
    dataset_dir = (project_root / dataset_dir).resolve() if not dataset_dir.is_absolute() else dataset_dir
    train_json_path = (dataset_dir / "train.json").resolve()
    val_json_path = (dataset_dir / "val.json").resolve()
    if not train_json_path.exists() or not val_json_path.exists():
        print(
            f"Error: train/val json missing. Expected {train_json_path} and {val_json_path}",
            file=sys.stderr,
        )
        return 1

    device = _select_device()
    print(f"Device: {device}")
    print(f"Model cfg: {model_cfg_name}")
    print(f"Checkpoint: {checkpoint_path}")

    try:
        sam_model = SAM2SegmentationModel(
            model_cfg=model_cfg_name,
            checkpoint_path=str(checkpoint_path),
            device=device,
        )
    except Exception as exc:
        print(f"Error building SAM2 model: {exc}", file=sys.stderr)
        return 1

    sam_model.train()
    sam_model.to(device)

    image_size = int(sam_model.image_size)

    train_dataset = MisusedLandDataset(str(train_json_path), image_size=image_size)
    val_dataset = MisusedLandDataset(str(val_json_path), image_size=image_size)
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=train_batch_size, shuffle=False, num_workers=4, persistent_workers=True)

    trainable_params = [p for p in sam_model.parameters() if p.requires_grad]
    if not trainable_params:
        print("Error: no trainable parameters found.", file=sys.stderr)
        return 1
    optimizer = torch.optim.Adam(trainable_params, lr=train_lr)

    print("Beginning model training")
    for epoch in range(train_epochs):
        sam_model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            images = batch["image"].to(device=device, dtype=torch.float32)  # [B,H,W,3]
            masks = batch["mask"].to(device=device, dtype=torch.float32)  # [B,H,W]

            images = images.permute(0, 3, 1, 2)  # [B,3,H,W]
            masks = masks.unsqueeze(1)  # [B,1,H,W]

            pred_masks = sam_model(images)
            loss = combined_loss(pred_masks, masks)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        avg_train_loss = train_loss_sum / max(train_batches, 1)

        sam_model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device=device, dtype=torch.float32)
                masks = batch["mask"].to(device=device, dtype=torch.float32)

                images = images.permute(0, 3, 1, 2)
                masks = masks.unsqueeze(1)

                pred_masks = sam_model(images)
                loss = combined_loss(pred_masks, masks)

                val_loss_sum += float(loss.item())
                val_batches += 1

        avg_val_loss = val_loss_sum / max(val_batches, 1)
        print(
            f"Epoch {epoch + 1}/{train_epochs} | "
            f"train_loss={avg_train_loss:.6f} | val_loss={avg_val_loss:.6f}"
        )

    torch.save(sam_model.state_dict(), output_path)
    print(f"Saved fine-tuned model: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
