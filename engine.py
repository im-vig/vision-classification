from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class EpochMetrics:
    loss: float
    acc: float


def accuracy_top1(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


def train_one_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch

    return EpochMetrics(loss=total_loss / total_count, acc=total_correct / total_count)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> EpochMetrics:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        batch = labels.size(0)
        total_loss += loss.item() * batch
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch

    return EpochMetrics(loss=total_loss / total_count, acc=total_correct / total_count)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
