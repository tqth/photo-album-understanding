"""Album-level k-fold splits."""
import json
import random
from collections import defaultdict
from pathlib import Path


def make_folds(albums, k=5, seed=42):
    """Disjoint folds, stratified by first label. Returns {"set_i": {"train", "test"}}."""
    groups = defaultdict(list)
    for album in albums:
        groups[album.labels[0]].append(album.id)
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    turn = 0
    for label in sorted(groups):
        ids = sorted(groups[label])
        rng.shuffle(ids)
        for album_id in ids:  # deal like cards; `turn` carries over so fold sizes stay equal
            folds[turn % k].append(album_id)
            turn += 1
    return {
        f"set_{i}": {
            "train": sorted(a for j, fold in enumerate(folds) if j != i for a in fold),
            "test": sorted(folds[i]),
        }
        for i in range(k)
    }


def leakage(split):
    """Test albums that are also in the training list."""
    return sorted(set(split["test"]) & set(split["train"]))


def _to_index_ids(splits, index):
    """Old PEC files store bare folder names; map them to '<label>/<folder>'."""
    by_name = defaultdict(list)
    for album in index.albums:
        by_name[album.id.split("/")[-1]].append(album.id)

    def convert(name):
        if name in index.by_id:
            return name
        if len(by_name[name]) != 1:
            raise ValueError(f"Album {name!r} matches {len(by_name[name])} folders in {index.name}")
        return by_name[name][0]

    return {k: {part: [convert(a) for a in v[part]] for part in ("train", "test")}
            for k, v in splits.items()}


def load_splits(cfg, index, albums):
    """Splits for a run. With `splits.file: null` they are generated from the seed."""
    opts = cfg["splits"]
    if opts["file"]:
        splits = _to_index_ids(json.loads(Path(opts["file"]).read_text()), index)
    else:
        splits = make_folds(albums, opts["k"], opts["seed"])
    for name, split in splits.items():
        shared = leakage(split)
        if not shared:
            continue
        message = (f"{name}: {len(shared)}/{len(split['test'])} test albums are also in the "
                   "training set, so its scores are inflated")
        if not opts["allow_leakage"]:
            raise ValueError(message + ". Set splits.allow_leakage=true to run it anyway.")
        print("WARNING:", message, flush=True)
    return splits
