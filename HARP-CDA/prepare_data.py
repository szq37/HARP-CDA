import argparse
from pathlib import Path

import numpy as np

from harp_cda.data import DATASETS, FILES, KINDS


def hscda(folder):
    cd, cm, dm = (np.load(folder / file, allow_pickle=False) for file in
                  ("circRNA_disease.npy", "circRNA_miRNA.npy", "disease_miRNA.npy"))
    names = [np.load(folder / f"{kind}_name.npy", allow_pickle=False) for kind in KINDS]
    return (cd, cm, dm.T), names


def csdpcda(folder):
    cd, cm, dm = (np.loadtxt(folder / file, delimiter=",") for file in ("CD.txt", "CM.txt", "DM.txt"))
    nc, nm, nd = DATASETS["Dataset2"][0]
    return (cd, cm, dm.T), [np.arange(count) for count in (nc, nm, nd)]


def read_pairs(path):
    pairs = [tuple(line.split("\t")) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    if any(len(pair) != 2 or not all(name.strip() for name in pair) for pair in pairs):
        raise ValueError(f"{path}: expected a tab-separated association list")
    if len(pairs) != len(set(pairs)):
        raise ValueError(f"{path}: duplicate associations")
    return pairs


def kgetcda(folder):
    cd, cm, md = (read_pairs(folder / file) for file in
                  ("pair_circ_dis.txt", "pair_circ_mir.txt", "pair_mir_dis.txt"))
    names = [
        {c for c, _ in cd + cm},
        {m for _, m in cm} | {m for m, _ in md},
        {d for _, d in cd + md},
    ]
    names = [sorted(values, key=lambda name: (name.casefold(), name)) for values in names]
    circ, mir, disease = ({name: i for i, name in enumerate(values)} for values in names)
    matrices = []
    for edges, left, right in ((cd, circ, disease), (cm, circ, mir), (md, mir, disease)):
        matrix = np.zeros((len(left), len(right)), dtype=np.uint8)
        for a, b in edges:
            matrix[left[a], right[b]] = 1
        matrices.append(matrix)
    return matrices, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    convert = {"Dataset1": hscda, "Dataset2": csdpcda, "Dataset3": kgetcda}
    matrices, names = convert[args.dataset](args.source)
    (nc, nm, nd), counts = DATASETS[args.dataset]
    for file, matrix, shape, count in zip(FILES, matrices, ((nc, nd), (nc, nm), (nm, nd)), counts):
        if matrix.shape != shape or not np.isin(matrix, (0, 1)).all() or np.count_nonzero(matrix) != count:
            raise ValueError(f"{file}: expected a binary matrix of shape {shape} with {count} edges")
    for kind, values, size in zip(KINDS, names, (nc, nm, nd)):
        if np.asarray(values).shape != (size,) or len(set(values)) != size:
            raise ValueError(f"{kind}: invalid entity index")
    output = args.data_root / args.dataset
    output.mkdir(parents=True)
    for file, matrix in zip(FILES, matrices):
        np.save(output / file, matrix.astype(np.uint8))
    suffix = "ids" if args.dataset == "Dataset2" else "names"
    for kind, values in zip(KINDS, names):
        np.save(output / f"{kind.lower()}_{suffix}.npy", values, allow_pickle=False)
    print(output)


if __name__ == "__main__":
    main()
