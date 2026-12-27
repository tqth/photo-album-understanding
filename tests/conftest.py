"""Tiny fake datasets and encoders, so the whole pipeline runs on a CPU in seconds."""
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from photo_album import encoders
from photo_album.config import load_config
from photo_album.data import CUFED_LABELS, PEC_LABELS


def draw_album(folder, hue, count, rng):
    folder.mkdir(parents=True)
    scores = []
    for i in range(count):
        level = rng.random()
        pixel = np.array([hue * 10, 255 - hue * 10, int(level * 255)], dtype=np.uint8)
        noise = np.random.default_rng(rng.randrange(10**6)).integers(0, 20, (24, 32, 3))
        Image.fromarray(np.clip(pixel + noise, 0, 255).astype(np.uint8)).save(folder / f"{i}.jpg")
        scores.append(level * 4 - 2)
    return scores


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("input"), random.Random(0)
    events, importance = {}, {}
    for c, label in enumerate(CUFED_LABELS):
        for k in range(6):
            name = f"{c}_{k}@N00"
            events[name] = [label] + ([CUFED_LABELS[(c + 1) % 23]] if k == 5 else [])
            scores = draw_album(root / "CUFED/images" / name, c, rng.randint(3, 9), rng)
            importance[name] = [[0, f"{name}/{i}", s] for i, s in enumerate(scores)]
    del importance["0_0@N00"][0]  # one image without a score
    (root / "CUFED/event_type.json").write_text(json.dumps(events))
    (root / "CUFED/image_importance.json").write_text(json.dumps(importance))
    number = 0
    for c, label in enumerate(PEC_LABELS):
        for _ in range(6):
            draw_album(root / "pec/images" / label / str(number), c, rng.randint(3, 9), rng)
            number += 1
    return root


class FakeImageModel(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Linear(3, dim)
        torch.nn.init.normal_(self.net.weight, generator=torch.Generator().manual_seed(0))

    def forward(self, x):
        return self.net(x.mean((2, 3)))


def to_tensor(img):
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255


def fake_tags(model, images):
    hue = (images[:, 0].mean((1, 2)) * 25).round().int().tolist()
    return [[(f"tag{h}", 0.9), ("photo", 0.5)] if h % 7 else [] for h in hue]


def fake_text(name):
    dim = 512 if name == "c" else 384

    def encode(texts):
        rows = [torch.randn(dim, generator=torch.Generator().manual_seed(
            sum(ord(c) * 31 ** i for i, c in enumerate(t)) % 2**31)) for t in texts]
        return torch.stack(rows)
    return encode


@pytest.fixture
def make_cfg(data, tmp_path, monkeypatch):
    monkeypatch.setattr(encoders, "image_encoder", lambda name: (
        FakeImageModel(512 if name == "clip" else 32), to_tensor))
    monkeypatch.setattr(encoders, "ram_tagger", lambda path: (None, to_tensor))
    monkeypatch.setattr(encoders, "ram_tags", fake_tags)
    monkeypatch.setattr(encoders, "text_encoder", fake_text)

    def make(name, *extra):
        root = data / ("pec" if name == "pec" else "CUFED")
        return load_config(f"configs/{name}.yaml", [
            f"data.root={json.dumps(str(root))}", "extract.workers=0", "extract.chunk=100",
            f"paths.features={json.dumps(str(tmp_path / 'outputs/features'))}",
            f"paths.outputs={json.dumps(str(tmp_path / 'outputs'))}",
            "paths.ram_weights=none", "train.epochs=3", "importance.segmenter.epochs=2", *extra])
    return make
