import hashlib
import json
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


DATASETS = {
    "Dataset1": ((834, 555, 138), (989, 902, 837)),
    "Dataset2": ((573, 671, 378), (631, 7955, 7074)),
    "Dataset3": ((561, 658, 190), (1399, 1129, 10154)),
}
KINDS = ("circRNA", "miRNA", "disease")
PARTS = ("train", "val", "test")
FOLDS = tuple(range(1, 6))
FILES = ("circrna_disease.npy", "circrna_mirna.npy", "mirna_disease.npy")
CANDIDATE_SEED = 42


@dataclass(frozen=True)
class Dataset:
    cda: np.ndarray
    circ_aux: np.ndarray
    disease_aux: np.ndarray
    links: tuple
    masks: dict
    fingerprint: str


def load_dataset(root, dataset):
    counts, edge_counts = DATASETS[dataset]
    nc, nm, nd = counts
    folder = root / dataset
    matrices = []
    for filename, shape, count in zip(FILES, ((nc, nd), (nc, nm), (nm, nd)), edge_counts):
        path = folder / filename
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape != shape or not np.isin(matrix, (0, 1)).all() or np.count_nonzero(matrix) != count:
            raise ValueError(f"{path}: expected a binary matrix of shape {shape} with {count} edges")
        matrices.append(matrix)

    names = {}
    suffix = "ids" if dataset == "Dataset2" else "names"
    for kind, size in zip(KINDS, counts):
        path = folder / f"{kind.lower()}_{suffix}.npy"
        index = np.load(path, allow_pickle=False) if path.is_file() else np.arange(size)
        if (index.shape != (size,) or len(np.unique(index)) != size
                or (suffix == "ids" and not np.array_equal(index, np.arange(size)))):
            raise ValueError(f"{path}: invalid entity index")
        names[kind] = index.astype(str).tolist()

    cd, cm, md = matrices
    links = (np.argwhere(cm), np.argwhere(md.T))
    masks = dict(zip(KINDS, (cm.any(1), cm.any(0) | md.any(1), md.any(0))))
    identity = json.dumps({"entities": names, "auxiliary_edges": [a.tolist() for a in links]},
                          ensure_ascii=False, sort_keys=True).encode()
    return Dataset(cd, cm, md.T, links, masks, hashlib.sha256(identity).hexdigest())


def make_pool(cda):
    positives = np.argwhere(cda)
    n_disease = cda.shape[1]
    circ = np.unique(positives[:, 0])
    universe = (circ[:, None] * n_disease + np.arange(n_disease)).ravel()
    candidates = np.setdiff1d(universe, positives[:, 0] * n_disease + positives[:, 1],
                              assume_unique=True)
    selected = np.random.default_rng(CANDIDATE_SEED).choice(candidates, len(positives), replace=False)
    return np.vstack((positives, np.column_stack(np.divmod(selected, n_disease)))), np.repeat([1, 0], len(positives))


def load_split(cda, seed, archive=None):
    if archive is None:
        pairs, labels = make_pool(cda)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = {}
        for fold, (development, test) in enumerate(cv.split(pairs, labels), 1):
            train, val = train_test_split(development, test_size=0.125,
                                          stratify=labels[development], random_state=seed + fold)
            splits[fold] = dict(zip(PARTS, (train, val, test)))
    else:
        with np.load(archive, allow_pickle=False) as saved:
            if saved["seed"].item() != seed:
                raise ValueError(f"{archive}: unexpected split seed")
            pairs, labels = saved["pairs"], saved["labels"]
            splits = {f: {p: saved[f"fold{f}_{p}"] for p in PARTS} for f in FOLDS}
        n = np.count_nonzero(cda)
        if (pairs.shape != (2 * n, 2) or labels.shape != (2 * n,) or pairs.dtype.kind not in "iu"
                or (pairs < 0).any() or (pairs >= cda.shape).any()
                or len(np.unique(pairs, axis=0)) != len(pairs) or np.count_nonzero(labels == 1) != n
                or not np.array_equal(cda[tuple(pairs.T)], labels)):
            raise ValueError(f"{archive}: candidate pairs or labels disagree with the dataset")
    pool = np.arange(len(pairs))
    for fold, split in splits.items():
        if (any(idx.ndim != 1 or idx.dtype.kind not in "iu" for idx in split.values())
                or not np.array_equal(np.sort(np.concatenate(list(split.values()))), pool)
                or any(len(np.unique(labels[idx])) != 2 for idx in split.values())):
            raise ValueError(f"Invalid partition for fold {fold}")
    if not np.array_equal(np.sort(np.concatenate([s["test"] for s in splits.values()])), pool):
        raise ValueError("Test folds do not partition the candidate pool")
    return pairs, labels, splits


def load_embeddings(path, dataset):
    with np.load(path, allow_pickle=False) as saved:
        if saved["kg_fingerprint"].item() != dataset.fingerprint or saved["seed"].item() != 42:
            raise ValueError(f"{path}: ConvE cache does not match the auxiliary graph")
        arrays = {kind: saved[kind] for kind in KINDS}
        for kind, arr in arrays.items():
            mask = dataset.masks[kind]
            if (arr.shape != (len(mask), 128) or arr.dtype != np.float32 or not np.isfinite(arr).all()
                    or not np.array_equal(saved[f"{kind}_has_aux"], mask) or np.any(arr[~mask] != 0)):
                raise ValueError(f"{path}: invalid {kind} embeddings")
    return arrays
