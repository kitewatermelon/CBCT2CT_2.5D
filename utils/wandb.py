"""utils/wandb.py — WandB training logging utilities."""
from __future__ import annotations

import wandb


def init_wandb(config: dict, project: str, experiment_name: str, entity: str | None = None):
    """Initialize a WandB run.

    Args:
        config:          Hyperparameter dict.
        project:         WandB project name.
        experiment_name: Run name.
        entity:          WandB team/user. None uses the default.
    """
    from dotenv import load_dotenv
    import os

    load_dotenv()

    wandb_key = os.environ.get('WANDB_API_KEY')
    run = wandb.init(
        project=project,
        name=experiment_name,
        entity=entity,
        config=config,
        resume="allow",
    )
    return run


def log_train(metrics: dict, epoch: int):
    """Log training metrics."""
    wandb.log({f"train/{k}": v for k, v in metrics.items()}, step=epoch)


def log_val(metrics: dict, epoch: int):
    """Log validation metrics."""
    wandb.log({f"val/{k}": v for k, v in metrics.items()}, step=epoch)


def log_images(tag: str, images: "torch.Tensor", epoch: int, max_images: int = 4):
    """Log image tensor. images: (B, C, H, W) or (B, 1, H, W).

    When multiple channels are present, only the center slice is visualized.
    """
    import torch
    imgs = images[:max_images].detach().float().cpu()
    if imgs.shape[1] > 1:
        mid = imgs.shape[1] // 2
        imgs = imgs[:, mid : mid + 1]

    imgs = (imgs.clamp(0, 1) * 255).byte()

    wandb.log(
        {tag: [wandb.Image(imgs[i]) for i in range(imgs.shape[0])]},
        step=epoch,
    )


def finish():
    wandb.finish()