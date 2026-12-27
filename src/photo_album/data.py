"""Album index for ML-CUFED and PEC. No pixels are read here."""
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import find_input

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

CUFED_LABELS = [
    "ThemePark", "UrbanTrip", "BeachTrip", "NatureTrip", "Zoo", "Cruise", "Show", "Sports",
    "PersonalSports", "PersonalArtActivity", "PersonalMusicActivity", "ReligiousActivity",
    "GroupActivity", "CasualFamilyGather", "BusinessActivity", "Architecture", "Wedding",
    "Birthday", "Graduation", "Museum", "Christmas", "Halloween", "Protest",
]
PEC_LABELS = [
    "birthday", "children_birthday", "christmas", "concert", "cruise", "easter", "exhibition",
    "graduation", "halloween", "hiking", "road_trip", "saint_patricks_day", "skiing", "wedding",
]


@dataclass
class Album:
    id: str
    labels: list   # label names; the first one is used for stratification
    start: int     # images[start:end] of the index belong to this album
    end: int

    def __len__(self):
        return self.end - self.start


class AlbumIndex:
    """All albums of a dataset. An image is identified by its position in `images`."""

    def __init__(self, name, root, label_names, entries, exclude=()):
        self.name = name
        self.root = Path(root)
        self.label_names = label_names
        self.albums, self.images = [], []
        exclude = set(exclude)
        for album_id, labels, folder in sorted(entries):
            files = sorted(
                p.name for p in (self.root / folder).iterdir()
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
            files = [f"{folder}/{f}" for f in files if f"{folder}/{f}" not in exclude]
            if not files:
                raise ValueError(f"Album without images: {self.root / folder}")
            start = len(self.images)
            self.images += files
            self.albums.append(Album(album_id, labels, start, len(self.images)))
        self.by_id = {a.id: a for a in self.albums}

    def targets(self, albums):
        y = np.zeros((len(albums), len(self.label_names)), dtype=np.float32)
        for row, album in enumerate(albums):
            for label in album.labels:
                y[row, self.label_names.index(label)] = 1
        return y

    def sample(self, album, size, seed):
        """Image positions representing an album.

        The order is fixed by (seed, album id), so a smaller `size` is always a prefix of a
        larger one and features only have to be extracted once. Short albums are resampled.
        """
        rng = random.Random(f"{seed}:{album.id}")
        order = list(range(album.start, album.end))
        rng.shuffle(order)
        if len(order) < size:
            order += rng.choices(order, k=size - len(order))
        return order[:size]


def dataset_root(cfg):
    data = cfg["data"]
    if data["root"] != "auto":
        return Path(data["root"])
    marker = Path(data["marker"])
    hit = find_input(str(marker))
    return hit.parents[len(marker.parts) - 2] if len(marker.parts) > 1 else hit.parent


def load_index(cfg):
    root = dataset_root(cfg)
    exclude = cfg["data"].get("exclude_images") or ()
    if cfg["data"]["name"] == "cufed":
        with open(root / "event_type.json") as f:
            events = json.load(f)
        entries = [(a, labels, a) for a, labels in events.items()]
        return AlbumIndex("cufed", root / "images", CUFED_LABELS, entries, exclude)
    if cfg["data"]["name"] == "pec":
        images = root / "images"
        entries = [
            (f"{label}/{d.name}", [label], f"{label}/{d.name}")
            for label in PEC_LABELS for d in (images / label).iterdir() if d.is_dir()
        ]
        return AlbumIndex("pec", images, PEC_LABELS, entries, exclude)
    raise ValueError(f"Unknown dataset: {cfg['data']['name']}")


def select_albums(index, task):
    """`single` keeps albums with exactly one label, `multi` keeps everything."""
    if task == "single":
        return [a for a in index.albums if len(a.labels) == 1]
    if task == "multi":
        return list(index.albums)
    raise ValueError(f"task must be 'single' or 'multi', got {task!r}")


def load_importance(cfg, index):
    """Ground-truth importance per image (NaN when CUFED has no score for it)."""
    with open(dataset_root(cfg) / "image_importance.json") as f:
        raw = json.load(f)
    scores = {row[1]: 0.25 * row[2] + 0.5 for rows in raw.values() for row in rows}
    return np.array(
        [scores.get(path.rsplit(".", 1)[0], np.nan) for path in index.images], dtype=np.float32
    )
