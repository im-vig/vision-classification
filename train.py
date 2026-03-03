from __future__ import annotations

import argparse
import os
from itertools import product

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from data import create_dataloaders
from engine import count_parameters, evaluate, train_one_epoch
from models import build_model
from utils import ensure_dir, parse_float_list, parse_str_list, save_csv, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image classification baseline (PyTorch)")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "flowers102"])
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./runs")

    parser.add_argument("--models", type=str, default="smallcnn,resnet18")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--lr-candidates", type=str, default="1e-3,3e-4")
    parser.add_argument("--wd-candidates", type=str, default="0,1e-4")

    parser.add_argument("--augment-level", type=str, default="basic", choices=["basic", "strong"])
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.1)

    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--tensorboard", action="store_true", help="enable TensorBoard logging")
    parser.add_argument("--tb-dir", type=str, default="", help="TensorBoard log root dir")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def maybe_adjust_image_size(dataset: str, image_size: int) -> int:
    if dataset == "flowers102" and image_size < 128:
        return 224
    return image_size


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device = resolve_device(args.device)
    image_size = maybe_adjust_image_size(args.dataset, args.image_size)
    tb_root = args.tb_dir.strip() or os.path.join(args.output_dir, "tb")
    if args.tensorboard:
        ensure_dir(tb_root)

    model_names = parse_str_list(args.models)
    lrs = parse_float_list(args.lr_candidates)
    wds = parse_float_list(args.wd_candidates)

    train_loader, val_loader, num_classes = create_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=image_size,
        augment_level=args.augment_level,
        val_ratio=args.val_ratio,
        max_train_samples=args.max_train_samples if args.max_train_samples > 0 else None,
        max_val_samples=args.max_val_samples if args.max_val_samples > 0 else None,
        seed=args.seed,
        dry_run=args.dry_run,
    )

    all_results = []
    best_row = None

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}, classes: {num_classes}, image_size: {image_size}")
    print(f"Models: {model_names}")
    print(f"LR candidates: {lrs}, WD candidates: {wds}")

    for model_name, lr, wd in product(model_names, lrs, wds):
        run_name = f"{args.dataset}_{model_name}_lr{lr}_wd{wd}"
        run_dir = os.path.join(args.output_dir, run_name)
        ensure_dir(run_dir)
        writer = SummaryWriter(log_dir=os.path.join(tb_root, run_name)) if args.tensorboard else None

        print(f"\n=== Run: {run_name} ===")
        model = build_model(model_name, num_classes=num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_acc = 0.0
        best_ckpt_path = os.path.join(run_dir, "best.pt")
        history = []

        for epoch in range(1, args.epochs + 1):
            tr = train_one_epoch(model, train_loader, criterion, optimizer, device)
            va = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(tr.loss, 6),
                    "train_acc": round(tr.acc, 6),
                    "val_loss": round(va.loss, 6),
                    "val_acc": round(va.acc, 6),
                }
            )
            if writer is not None:
                writer.add_scalar("loss/train", tr.loss, epoch)
                writer.add_scalar("loss/val", va.loss, epoch)
                writer.add_scalar("acc/train", tr.acc, epoch)
                writer.add_scalar("acc/val", va.acc, epoch)
                writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
            print(
                f"Epoch {epoch:02d}/{args.epochs} "
                f"train_loss={tr.loss:.4f} train_acc={tr.acc:.4f} "
                f"val_loss={va.loss:.4f} val_acc={va.acc:.4f}"
            )

            if va.acc > best_val_acc:
                best_val_acc = va.acc
                torch.save(
                    {
                        "model_name": model_name,
                        "num_classes": num_classes,
                        "state_dict": model.state_dict(),
                        "val_acc": best_val_acc,
                        "args": vars(args),
                    },
                    best_ckpt_path,
                )

        params = count_parameters(model)
        row = {
            "run_name": run_name,
            "dataset": args.dataset,
            "model": model_name,
            "lr": lr,
            "weight_decay": wd,
            "epochs": args.epochs,
            "best_val_acc": round(best_val_acc, 6),
            "num_parameters": params,
            "checkpoint": best_ckpt_path,
        }
        all_results.append(row)
        if writer is not None:
            writer.add_text("summary/run_name", run_name)
            writer.add_text("summary/model", model_name)
            writer.add_text("summary/dataset", args.dataset)
            writer.add_scalar("summary/best_val_acc", best_val_acc, 0)
            writer.add_scalar("summary/num_parameters", params, 0)
            writer.close()

        save_json(os.path.join(run_dir, "history.json"), {"history": history, "summary": row})
        if best_row is None or row["best_val_acc"] > best_row["best_val_acc"]:
            best_row = row

    all_results = sorted(all_results, key=lambda x: x["best_val_acc"], reverse=True)
    leaderboard_path = os.path.join(args.output_dir, "leaderboard.csv")
    save_csv(leaderboard_path, all_results)

    print("\n=== Leaderboard ===")
    for idx, row in enumerate(all_results, start=1):
        print(
            f"{idx:02d}. {row['run_name']} | val_acc={row['best_val_acc']:.4f} | "
            f"params={row['num_parameters']}"
        )
    print(f"Saved: {leaderboard_path}")

    if best_row:
        save_json(os.path.join(args.output_dir, "best_run.json"), best_row)
        print(f"Best run: {best_row['run_name']} (val_acc={best_row['best_val_acc']:.4f})")


if __name__ == "__main__":
    main()
