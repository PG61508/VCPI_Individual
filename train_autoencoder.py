from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image


@dataclass(frozen=True)
class Config:
    dataset: str
    data_dir: Path
    output_dir: Path
    epochs: int
    batch_size: int
    lr: float
    noise_std: float
    image_size: int
    input_channels: int
    seed: int
    max_train_batches: int | None
    max_test_batches: int | None


class ConvAutoencoder(nn.Module):
    def __init__(self, input_channels: int, image_size: int) -> None:
        super().__init__()
        self.image_size = image_size
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reconstructed = self.decoder(self.encoder(x))
        return reconstructed[:, :, : self.image_size, : self.image_size]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_noise(images: torch.Tensor, std: float) -> torch.Tensor:
    noisy = images + torch.randn_like(images) * std
    return noisy.clamp(0.0, 1.0)


def ssim_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    c1 = 0.01**2
    c2 = 0.03**2

    mu_x = F.avg_pool2d(pred, kernel_size=3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)
    sigma_x = F.avg_pool2d(pred * pred, kernel_size=3, stride=1, padding=1) - mu_x.pow(2)
    sigma_y = F.avg_pool2d(target * target, kernel_size=3, stride=1, padding=1) - mu_y.pow(2)
    sigma_xy = F.avg_pool2d(pred * target, kernel_size=3, stride=1, padding=1) - mu_x * mu_y

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(1e-8)).mean()


def reconstruction_loss(name: str, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if name == "mse":
        return F.mse_loss(pred, target)
    if name == "bce":
        return F.binary_cross_entropy(pred, target)
    if name == "l1_ssim":
        return 0.85 * F.l1_loss(pred, target) + 0.15 * (1.0 - ssim_score(pred, target))
    raise ValueError(f"Unknown loss: {name}")


def get_loaders(config: Config) -> tuple[DataLoader, DataLoader]:
    base_transform = transforms.Compose(
        [
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
        ]
    )

    if config.dataset == "fashion_mnist":
        train_data = datasets.FashionMNIST(config.data_dir, train=True, download=True, transform=base_transform)
        test_data = datasets.FashionMNIST(config.data_dir, train=False, download=True, transform=base_transform)
    elif config.dataset == "stl10":
        train_data = datasets.STL10(config.data_dir, split="train", download=True, transform=base_transform)
        test_data = datasets.STL10(config.data_dir, split="test", download=True, transform=base_transform)
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: Config,
    loss_name: str,
    epoch: int,
) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_ssim = 0.0
    total_loss = 0.0
    total_items = 0
    first_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    with torch.no_grad():
        for batch_idx, (clean, _) in enumerate(loader):
            if config.max_test_batches is not None and batch_idx >= config.max_test_batches:
                break
            clean = clean.to(device)
            noisy = add_noise(clean, config.noise_std)
            pred = model(noisy)
            batch_size = clean.size(0)
            mse = F.mse_loss(pred, clean, reduction="mean")
            ssim = ssim_score(pred, clean)
            loss = reconstruction_loss(loss_name, pred, clean)

            total_mse += mse.item() * batch_size
            total_ssim += ssim.item() * batch_size
            total_loss += loss.item() * batch_size
            total_items += batch_size

            if first_batch is None:
                first_batch = (clean[:8].cpu(), noisy[:8].cpu(), pred[:8].cpu())

    if first_batch is not None:
        clean, noisy, pred = first_batch
        comparison = torch.cat([clean, noisy, pred], dim=0)
        grid = make_grid(comparison, nrow=8, padding=2)
        save_image(grid, config.output_dir / loss_name / f"recon_epoch_{epoch:03d}.png")

    mse_avg = total_mse / total_items
    ssim_avg = total_ssim / total_items
    psnr = 10.0 * math.log10(1.0 / max(mse_avg, 1e-12))
    return {
        "loss": total_loss / total_items,
        "mse": mse_avg,
        "psnr": psnr,
        "ssim": ssim_avg,
    }


def train_one_loss(config: Config, loss_name: str, device: torch.device) -> list[dict[str, str | float | int]]:
    train_loader, test_loader = get_loaders(config)
    model = ConvAutoencoder(config.input_channels, config.image_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    history: list[dict[str, str | float | int]] = []

    (config.output_dir / loss_name).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for batch_idx, (clean, _) in enumerate(train_loader):
            if config.max_train_batches is not None and batch_idx >= config.max_train_batches:
                break
            clean = clean.to(device)
            noisy = add_noise(clean, config.noise_std)
            pred = model(noisy)
            loss = reconstruction_loss(loss_name, pred, clean)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = clean.size(0)
            running_loss += loss.item() * batch_size
            total_items += batch_size

        metrics = evaluate(model, test_loader, device, config, loss_name, epoch)
        row = {
            "dataset": config.dataset,
            "loss_name": loss_name,
            "epoch": epoch,
            "image_size": config.image_size,
            "train_loss": running_loss / total_items,
            "test_loss": metrics["loss"],
            "mse": metrics["mse"],
            "psnr": metrics["psnr"],
            "ssim": metrics["ssim"],
        }
        history.append(row)
        print(
            f"{loss_name} epoch {epoch:03d}: "
            f"train_loss={row['train_loss']:.5f} "
            f"mse={row['mse']:.5f} psnr={row['psnr']:.2f} ssim={row['ssim']:.4f}"
        )

    torch.save(model.state_dict(), config.output_dir / loss_name / "model.pt")
    return history


def write_metrics(output_dir: Path, rows: list[dict[str, str | float | int]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "loss_name",
                "epoch",
                "image_size",
                "train_loss",
                "test_loss",
                "mse",
                "psnr",
                "ssim",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> Config:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train denoising autoencoders.")
    parser.add_argument("--dataset", choices=["fashion_mnist", "stl10"], default="fashion_mnist")
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--noise-std", type=float, default=0.35)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    args = parser.parse_args()
    image_size = args.image_size
    if image_size is None:
        image_size = 28 if args.dataset == "fashion_mnist" else 64
    input_channels = 1 if args.dataset == "fashion_mnist" else 3
    output_dir = args.output_dir.resolve() if args.output_dir is not None else (project_dir / "outputs" / args.dataset)
    return Config(
        dataset=args.dataset,
        data_dir=args.data_dir.resolve(),
        output_dir=output_dir.resolve(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        noise_std=args.noise_std,
        image_size=image_size,
        input_channels=input_channels,
        seed=args.seed,
        max_train_batches=args.max_train_batches,
        max_test_batches=args.max_test_batches,
    )


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Dataset: {config.dataset}, image_size: {config.image_size}, channels: {config.input_channels}")

    all_rows: list[dict[str, str | float | int]] = []
    for loss_name in ["mse", "bce", "l1_ssim"]:
        all_rows.extend(train_one_loss(config, loss_name, device))
    write_metrics(config.output_dir, all_rows)


if __name__ == "__main__":
    main()
