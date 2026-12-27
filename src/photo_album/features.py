"""Feature extraction with a resumable on-disk cache.

Work is cut into parts of `chunk` images. A part is written once it is complete, so an
interrupted run continues from the first missing part.

    <features>/<dataset>/<name>/meta.json, part_00000.npz | .json
"""
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from . import encoders
from .config import find_input
from .utils import atomic_write, log

TEXT_SPEC = re.compile(r"ram_(join|avg|max)_([cs])_(\d+)$")


class OutOfTime(RuntimeError):
    """Raised between parts once `runtime.max_hours` is used up."""


class ImageList(Dataset):
    def __init__(self, root, paths, transform):
        self.root, self.paths, self.transform = root, paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.root / self.paths[i]
        try:
            with Image.open(path) as img:
                return self.transform(img.convert("RGB"))
        except Exception as error:
            raise RuntimeError(
                f"Cannot read image {self.paths[i]}: {error}. To skip it, add it to "
                "data.exclude_images."
            ) from error


class FeatureStore:
    def __init__(self, cfg, index):
        self.cfg, self.index = cfg, index
        self.dir = Path(cfg["paths"]["features"]) / index.name
        self.started = time.time()
        self._text = {}

    # ---------------------------------------------------------------- image positions
    def sampled(self):
        opts = self.cfg["sampling"]
        picked = {i for a in self.index.albums
                  for i in self.index.sample(a, opts["max_images"], opts["seed"])}
        return np.array(sorted(picked))

    def scope(self, name):
        """CLIP covers every image when importance is studied; the rest only needs samples."""
        if name == "clip" and self.cfg["data"]["importance"]:
            return np.arange(len(self.index.images))
        return self.sampled()

    # ---------------------------------------------------------------- extraction
    def _prepare(self, name, ids):
        chunk = self.cfg["extract"]["chunk"]
        digest = hashlib.sha1("\n".join(self.index.images[i] for i in ids).encode()).hexdigest()
        meta = {"images": len(ids), "chunk": chunk, "sha1": digest}
        folder = self.dir / name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "meta.json"
        if path.exists():
            if json.loads(path.read_text()) != meta:
                raise RuntimeError(f"{folder} was made for other images or settings; delete it "
                                   "or restore the config it was made with.")
        else:
            atomic_write(path, lambda f: f.write(json.dumps(meta).encode()))
        return folder, [ids[i:i + chunk] for i in range(0, len(ids), chunk)]

    def extract(self, name):
        """name: 'clip', 'ram_tags' or a CNN from encoders.CNN_NAMES."""
        ids = self.scope(name)
        folder, parts = self._prepare(name, ids)
        suffix = "json" if name == "ram_tags" else "npz"
        files = [folder / f"part_{i:05d}.{suffix}" for i in range(len(parts))]
        todo = [i for i, f in enumerate(files) if not f.exists()]
        log(f"[{self.index.name}/{name}] {len(ids)} images, "
            f"{len(parts) - len(todo)}/{len(parts)} parts already done")
        if not todo:
            return
        opts = self.cfg["extract"]
        if name == "ram_tags":
            weights = self.cfg["paths"]["ram_weights"]
            if weights == "auto":
                weights = find_input("ram_swin_large_14m.pth")
            model, transform = encoders.ram_tagger(weights)
            batch = opts["ram_batch_size"]
        else:
            model, transform = encoders.image_encoder(name)
            batch = opts["batch_size"]
        # EfficientNet inputs are large, so shrink the batch with the input area.
        batch = opts["cnn_batch_size"].get(name, batch)

        done, start = 0, time.time()
        for i in todo:
            hours = (time.time() - self.started) / 3600
            if hours > self.cfg["runtime"]["max_hours"]:
                raise OutOfTime(f"{name}: stopped after {hours:.1f} h, part {i}/{len(parts)}")
            loader = DataLoader(
                ImageList(self.index.root, [self.index.images[j] for j in parts[i]], transform),
                batch_size=batch, num_workers=opts["workers"],
                pin_memory=torch.cuda.is_available(),
            )
            out = []
            with torch.inference_mode(), torch.autocast(
                    encoders.device().type, enabled=torch.cuda.is_available()):
                for images in loader:
                    images = images.to(encoders.device(), non_blocking=True)
                    if name == "ram_tags":
                        out += encoders.ram_tags(model, images)
                    else:
                        out.append(model(images).float().cpu().numpy())
            if name == "ram_tags":
                atomic_write(files[i], lambda f: f.write(json.dumps(out).encode()))
            else:
                values = np.concatenate(out)
                if not np.isfinite(values).all():
                    raise RuntimeError(f"{name}: non-finite features in part {i}")
                atomic_write(files[i], lambda f: np.savez(f, x=values))
            done += len(parts[i])
            rate = done / (time.time() - start)
            left = sum(len(parts[j]) for j in todo) - done
            log(f"[{self.index.name}/{name}] part {i + 1}/{len(parts)}  {rate:.1f} img/s  "
                f"{left / rate / 60:.0f} min left")

    # ---------------------------------------------------------------- loading
    def _files(self, name, suffix):
        ids = self.scope(name)
        folder, parts = self._prepare(name, ids)
        files = [folder / f"part_{i:05d}.{suffix}" for i in range(len(parts))]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)}/{len(files)} parts of {name!r} are missing "
                                    f"in {folder}. Run the extract command first.")
        return ids, files

    def image_table(self, name):
        """(row_of_image, matrix): matrix[row_of_image[i]] is the feature of image i."""
        ids, files = self._files(name, "npz")
        return self._rows(ids), np.concatenate([np.load(f)["x"] for f in files])

    def _rows(self, ids):
        rows = np.full(len(self.index.images), -1)
        rows[ids] = np.arange(len(ids))
        return rows

    def tags(self):
        ids, files = self._files("ram_tags", "json")
        return ids, [row for f in files for row in json.loads(f.read_text())]

    def _encode(self, encoder, texts):
        """Encode unique strings once; returns {text: row} and the matrix."""
        unique = sorted(set(texts))
        size = self.cfg["extract"]["text_batch_size"]
        if encoder not in self._text:
            self._text[encoder] = encoders.text_encoder(encoder)
        parts = [self._text[encoder](unique[i:i + size]) for i in range(0, len(unique), size)]
        return {t: i for i, t in enumerate(unique)}, torch.cat(parts).numpy()

    def text_table(self, spec):
        """Embedding of RAM tags, e.g. ram_join_c_10, ram_avg_s_5."""
        how, encoder, n = TEXT_SPEC.match(spec).groups()
        cache = self.dir / "text" / f"{spec}.npy"
        ids, tags = self.tags()
        if cache.exists():
            return self._rows(ids), np.load(cache)
        top = [[tag for tag, _ in row[:int(n)]] for row in tags]
        if how == "join":
            joined = [" ".join(row) for row in top]
            position, table = self._encode(encoder, [t for t in joined if t])
            rows = [table[position[t]] if t else np.zeros(table.shape[1]) for t in joined]
        else:
            position, table = self._encode(encoder, [t for row in top for t in row])
            pool = np.mean if how == "avg" else np.max
            rows = [pool(table[[position[t] for t in row]], axis=0) if row
                    else np.zeros(table.shape[1]) for row in top]
        out = np.stack(rows).astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(cache, lambda f: np.save(f, out))
        log(f"[{self.index.name}/{spec}] {out.shape}")
        return self._rows(ids), out

    def album_tensor(self, spec, albums, size):
        """(albums, size, dim) features. `spec` joins sources with '+', e.g. clip+ram_join_c_10."""
        opts = self.cfg["sampling"]
        if size > opts["max_images"]:
            raise ValueError(f"size {size} exceeds sampling.max_images={opts['max_images']}")
        picks = np.array([self.index.sample(a, opts["max_images"], opts["seed"])[:size]
                          for a in albums])
        blocks = []
        for source in spec.split("+"):
            load = self.text_table if TEXT_SPEC.match(source) else self.image_table
            rows, table = load(source)
            blocks.append(table[rows[picks]])
        return np.concatenate(blocks, axis=-1).astype(np.float32)


def restore_features(cfg):
    """Copy cached parts from an attached notebook output, so a new session can resume."""
    target = Path(cfg["paths"]["features"])
    try:
        marker = find_input("features/PHOTO_ALBUM_CACHE")
    except FileNotFoundError:
        marker = None
    if marker is not None:
        copied = 0
        for src in marker.parent.rglob("*"):
            dst = target / src.relative_to(marker.parent)
            if src.is_file() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                copied += 1
        log(f"Restored {copied} cached files from {marker.parent}")
    target.mkdir(parents=True, exist_ok=True)
    (target / "PHOTO_ALBUM_CACHE").touch()
