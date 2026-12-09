import csv
import math
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from .model import HARPCDA


METRICS = ("auc", "aupr", "accuracy", "precision", "recall", "f1", "mcc")


def metrics(labels, scores):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction scores")
    predicted = scores >= 0.5
    values = (
        roc_auc_score(labels, scores),
        average_precision_score(labels, scores),
        accuracy_score(labels, predicted),
        precision_score(labels, predicted, zero_division=0),
        recall_score(labels, predicted, zero_division=0),
        f1_score(labels, predicted, zero_division=0),
        matthews_corrcoef(labels, predicted),
    )
    return dict(zip(METRICS, (round(float(value), 4) for value in values)))


def loader(pairs, labels, indices, shuffle=False):
    dataset = TensorDataset(torch.as_tensor(pairs[indices], dtype=torch.long),
                            torch.as_tensor(labels[indices], dtype=torch.float32))
    return DataLoader(dataset, batch_size=128, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def score(model, batches, device):
    model.eval()
    return np.concatenate([model(pairs.to(device)).cpu().numpy() for pairs, _ in batches])


def write_tsv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def fit_fold(dataset, pairs, labels, split, embeddings, device, folder, max_epochs):
    folder.mkdir()
    train, val, test = (split[name] for name in ("train", "val", "test"))
    train_positive = pairs[train[labels[train] == 1]]
    model = HARPCDA(train_positive, dataset.circ_aux, dataset.disease_aux, embeddings, device).to(device)
    training = loader(pairs, labels, train, shuffle=True)
    validation = loader(pairs, labels, val)
    evaluation = loader(pairs, labels, test)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=100 // 3, eta_min=2e-5)
    criterion = nn.BCELoss()
    checkpoint = folder / "model.pt"
    best_score = stopping_score = -math.inf
    waiting = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for batch_pairs, targets in training:
            probabilities = model(batch_pairs.to(device))
            loss = criterion(probabilities, targets.to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(loss.item())
        val_scores = score(model, validation, device)
        result = metrics(labels[val], val_scores)
        scheduler.step()
        criterion_value = result["auc"] + result["aupr"] + result["mcc"]
        history.append({"epoch": epoch, "bce": mean(losses), "checkpoint_score": criterion_value, **result})
        if criterion_value > best_score:
            best_score = criterion_value
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        if criterion_value >= stopping_score:
            stopping_score = criterion_value
            waiting = 0
        else:
            waiting += 1
        if (epoch - 1) % 10 == 0 or epoch == max_epochs:
            print(f"Epoch {epoch:3d} | BCE {mean(losses):.4f} | validation AUC {result['auc']:.4f}"
                  f" | AUPR {result['aupr']:.4f}", flush=True)
        if waiting >= 20:
            break

    model.load_state_dict(torch.load(checkpoint, map_location=device))
    write_tsv(folder / "history.tsv", history)
    for name, indices, batches in (("validation", val, validation), ("test", test, evaluation)):
        probabilities = score(model, batches, device)
        write_tsv(folder / f"{name}_predictions.tsv", [
            {"pair_index": i, "circrna_index": c, "disease_index": d, "label": y, "score": p}
            for i, (c, d), y, p in zip(indices, pairs[indices], labels[indices], probabilities)
        ])
        result = metrics(labels[indices], probabilities)
    return {"best_epoch": best_epoch, **result}


def summarize(rows):
    result = {"folds": len(rows)}
    for key in METRICS:
        values = [row[key] for row in rows]
        result[f"{key}_mean"] = mean(values)
        result[f"{key}_fold_sd"] = stdev(values) if len(values) > 1 else ""
    return result
