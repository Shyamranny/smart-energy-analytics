"""Training script for NILM Seq2Point model.

Usage:
    python scripts/train_nilm.py --config configs/nilm_config.yaml --appliance refrigerator
"""

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataloader import create_nilm_dataloaders
from src.data.preprocessing import (
    clean_data,
    create_sliding_windows,
    find_continuous_segments,
    load_raw_data,
    normalize,
    temporal_train_val_test_split,
)
from src.models.nilm.seq2point import Seq2PointCNN
from src.training.trainer import Trainer
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NILM Seq2Point model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/nilm_config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--appliance",
        type=str,
        required=True,
        help="Target appliance name (e.g., refrigerator)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    appliance = args.appliance

    seed = config["training"]["seed"]
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # Validate appliance
    valid_appliances = config["data"]["appliances"]
    if appliance not in valid_appliances:
        logger.error(
            "Appliance '%s' not in config. Valid: %s", appliance, valid_appliances
        )
        sys.exit(1)

    # 1. Load and clean data
    logger.info("Loading data from %s", config["data"]["raw_path"])
    df = load_raw_data(config["data"]["raw_path"])
    df = clean_data(
        df,
        clip_negative=config["preprocessing"]["clip_negative"],
        outlier_percentile=config["preprocessing"]["outlier_percentile"],
    )

    # 2. Find continuous segments
    segments = find_continuous_segments(
        df, max_gap_seconds=config["data"]["max_gap_seconds"]
    )

    # 3. Normalize
    norm_cols = ["aggregate", appliance]
    all_X, all_y = [], []

    # Normalize using stats from the full dataset
    df_norm, norm_params = normalize(
        df, columns=norm_cols, method=config["preprocessing"]["normalization"]
    )

    # 4. Create sliding windows per segment
    window_size = config["model"]["window_size"]
    for seg in segments:
        seg_norm = df_norm.loc[seg.index]
        agg = seg_norm["aggregate"].values
        tgt = seg_norm[appliance].values
        X_seg, y_seg = create_sliding_windows(agg, tgt, window_size=window_size)
        if len(X_seg) > 0:
            all_X.append(X_seg)
            all_y.append(y_seg)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    logger.info("Total windows: %d (window_size=%d)", len(X), window_size)

    # 5. Temporal split
    train_data, val_data, test_data = temporal_train_val_test_split(
        X,
        y,
        train_ratio=config["training"]["train_ratio"],
        val_ratio=config["training"]["val_ratio"],
    )

    # 6. DataLoaders
    dataloaders = create_nilm_dataloaders(
        train_data,
        val_data,
        test_data,
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
    )

    # 7. Model
    model = Seq2PointCNN(
        window_size=window_size,
        conv_filters=config["model"]["conv_filters"],
        conv_kernel_sizes=config["model"]["conv_kernel_sizes"],
        dense_units=config["model"]["dense_units"],
        dropout=config["model"]["dropout"],
    )
    logger.info("Model parameters: %d", sum(p.numel() for p in model.parameters()))

    # 8. Optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=config["training"]["scheduler_patience"],
        factor=config["training"]["scheduler_factor"],
    )

    # 9. Train
    checkpoint_dir = str(
        Path(config["data"]["processed_dir"]) / "checkpoints" / appliance
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=nn.MSELoss(),
        device=device,
        scheduler=scheduler,
        early_stopping_patience=config["training"]["early_stopping_patience"],
        checkpoint_dir=checkpoint_dir,
    )

    history = trainer.fit(
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        epochs=config["training"]["epochs"],
    )

    # 10. Final evaluation
    test_loss = trainer.validate(dataloaders["test"])
    logger.info("Test loss (MSE): %.6f", test_loss)
    logger.info(
        "Training complete. Best val loss: %.6f", trainer.best_val_loss
    )


if __name__ == "__main__":
    main()
