import argparse
import json
import os
from pathlib import Path
import random

os.environ.setdefault("DGLBACKEND", "pytorch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from harp_cda.data import DATASETS, FOLDS, load_dataset, load_embeddings, load_split


def arguments():
    parser = argparse.ArgumentParser(prog="HARP-CDA")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--embedding-file", type=Path)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def seed_all(seed, torch, dgl):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dgl.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = arguments()
    dataset = load_dataset(args.data_root, args.dataset)
    pairs, labels, splits = load_split(dataset.cda, args.seed, args.split_file)
    print(f"{args.dataset} | split seed {args.seed} | {labels.sum()} positive + {(labels == 0).sum()} negative pairs",
          flush=True)
    if args.check_data:
        if args.embedding_file is not None:
            load_embeddings(args.embedding_file, dataset)
        for fold, split in splits.items():
            print(f"Fold {fold} | " + " | ".join(f"{part} {len(indices)}" for part, indices in split.items()))
        return

    import dgl
    import torch

    from harp_cda.conve import pretrain
    from harp_cda.training import fit_fold, summarize, write_tsv

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Activate the PyTorch/DGL CUDA environment or use --device cpu.")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if args.embedding_file is not None:
        embeddings = load_embeddings(args.embedding_file, dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    max_epochs, kge_epochs = (1, 1) if args.smoke else (100, 30)
    folds = FOLDS[:1] if args.smoke else FOLDS
    config = {**vars(args), "training_seed": 42, "candidate_seed": 42, "folds": folds,
              "max_epochs": max_epochs, "patience": 20, "routing_dimension": 32,
              "graph_fingerprint": dataset.fingerprint, "torch": torch.__version__, "dgl": dgl.__version__}
    (args.output / "run_config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    if args.embedding_file is None:
        seed_all(42, torch, dgl)
        pretrain(dataset.masks, dataset.links, device, kge_epochs,
                 args.output, dataset.fingerprint, 42)
        embeddings = load_embeddings(args.output / "initial_embeddings.npz", dataset)

    rows = []
    for fold in folds:
        seed_all(42, torch, dgl)
        print(f"Fold {fold}/{len(folds)}", flush=True)
        result = fit_fold(dataset, pairs, labels, splits[fold], embeddings,
                          device, args.output / f"fold_{fold}", max_epochs)
        rows.append({"dataset": args.dataset, "seed": args.seed, "fold": fold, **result})
        write_tsv(args.output / "fold_metrics.tsv", rows)
        print(json.dumps(rows[-1]), flush=True)
    write_tsv(args.output / "summary.tsv", [{"dataset": args.dataset, "seed": args.seed, **summarize(rows)}])


if __name__ == "__main__":
    main()
