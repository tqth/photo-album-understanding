import json
from pathlib import Path

import numpy as np
import pytest

from photo_album import benchmark, encoders, features
from photo_album.cli import cmd_check, open_dataset
from photo_album.experiments import FUSION, MAIN
from photo_album.importance import run_importance
from photo_album.plots import draw
from photo_album.report import write_report
from photo_album.train import cross_validate


def extract_all(store, cnns=("mobilenet_v2",)):
    for name in ("clip", "ram_tags", *cnns):
        store.extract(name)


def test_full_run(make_cfg):
    for name in ("cufed_multi", "cufed_single", "pec"):
        cfg = make_cfg(name)
        cmd_check(cfg, None)
        _, _, splits, store = open_dataset(cfg)
        extract_all(store)
        for spec in ("mobilenet_v2", "clip", "ram_join_c_10", "clip+ram_join_s_10", FUSION,
                     "ram_avg_s_3", "ram_avg_s_5", "ram_max_c_3", "ram_max_c_5"):
            assert len(cross_validate(cfg, store, splits, spec, 20)) == 5
        cross_validate(cfg, store, splits, FUSION, 4)
        if name == "cufed_multi":
            run_importance(cfg, store, splits)
    parts = {k: {"ms_single": i + 1., "ms_single_std": .1, "ms_album": 10. * (i + 1),
                 "gflops": i + 1., "mparams": 5. * (i + 1)} for i, k in enumerate(
        [*encoders.CNN_NAMES, "clip", "ram", "text_c", "text_s"])}
    opts = {"warmup": 1, "repeats": 2}
    out = Path(cfg["paths"]["outputs"])
    (out / "benchmark.json").write_text(json.dumps({
        "device": "test", "mixed_precision": False, "images_per_album": 20, **opts,
        "blocks": parts, "pipelines": {s: benchmark.pipeline(s, parts, benchmark.DIMS, 23, 20, opts)
                                       for s in MAIN}}))
    write_report(cfg)
    draw(make_cfg("cufed_multi"))
    draw(make_cfg("pec"), [9, 10])
    made = {p.name[:2] for p in (out / "figures").glob("*.pdf")}
    assert made == {f"{i:02d}" for i in range(1, 11)}
    report = (out / "RESULTS.md").read_text(encoding="utf8")
    assert "Image importance" in report and "Cost per pipeline" in report
    importance = json.loads((out / "runs/cufed_importance/svr/set_0.json").read_text())
    # Importance is written into the blue channel, so a working SVR has to rank it well.
    assert importance["protocols"]["standard"]["spearman"] > 0.8


def test_extraction_resumes(make_cfg, monkeypatch):
    cfg = make_cfg("pec")
    _, _, _, store = open_dataset(cfg)
    real, calls = encoders.ram_tags, []

    def dies(model, images):
        calls.append(1)
        if len(calls) > 10:
            raise RuntimeError("CUDA out of memory")
        return real(model, images)
    monkeypatch.setattr(encoders, "ram_tags", dies)
    with pytest.raises(RuntimeError, match="out of memory"):
        store.extract("ram_tags")
    done = sorted((store.dir / "ram_tags").glob("part_*.json"))
    assert done and not list((store.dir / "ram_tags").glob("*.tmp"))
    stamp = done[0].stat().st_mtime_ns
    monkeypatch.setattr(encoders, "ram_tags", real)
    store.extract("ram_tags")
    ids, tags = store.tags()
    assert len(ids) == len(tags) and done[0].stat().st_mtime_ns == stamp


def test_time_limit_and_missing_features(make_cfg):
    cfg = make_cfg("pec", "runtime.max_hours=-1")
    _, _, _, store = open_dataset(cfg)
    with pytest.raises(features.OutOfTime):
        store.extract("clip")
    with pytest.raises(FileNotFoundError, match="extract"):
        store.image_table("clip")


def test_smaller_albums_are_prefixes(make_cfg):
    _, albums, _, store = open_dataset(make_cfg("cufed_multi"))
    store.extract("clip")
    full, small = (store.album_tensor("clip", albums, n) for n in (20, 8))
    assert np.array_equal(full[:, :8], small)


def test_leaky_split_file_is_refused(make_cfg, tmp_path):
    cfg = make_cfg("pec")
    index, albums, _, _ = open_dataset(cfg)
    names = [a.id.split("/")[1] for a in albums]
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"set_0": {"train": names, "test": names[:5]}}))
    cfg["splits"]["file"] = str(path)
    with pytest.raises(ValueError, match="5/5 test albums"):
        open_dataset(cfg)
    cfg["splits"]["allow_leakage"] = True
    assert open_dataset(cfg)[2]["set_0"]["test"][0] in index.by_id


def test_unreadable_image_stops_the_run(make_cfg, monkeypatch):
    cfg = make_cfg("pec")
    _, _, _, store = open_dataset(cfg)
    store.index.images[store.sampled()[0]] = "missing/file.jpg"
    with pytest.raises(RuntimeError, match="exclude_images"):
        store.extract("clip")
