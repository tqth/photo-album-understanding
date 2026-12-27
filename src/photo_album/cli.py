"""python -m photo_album <command> --config configs/<name>.yaml"""
import argparse
import sys
from pathlib import Path

import numpy as np

from .config import load_config
from .data import load_index, select_albums
from .encoders import CNN_NAMES
from .experiments import MAIN, suite
from .features import FeatureStore, OutOfTime, restore_features
from .splits import leakage, load_splits
from .utils import heartbeat, log, save_json

EXIT_OUT_OF_TIME = 75


def open_dataset(cfg):
    index = load_index(cfg)
    albums = select_albums(index, cfg["data"]["task"])
    splits = load_splits(cfg, index, albums)
    save_json(Path(cfg["paths"]["outputs"]) / "splits"
              / f"{index.name}_{cfg['data']['task']}.json", splits)
    return index, albums, splits, FeatureStore(cfg, index)


def cmd_check(cfg, args):
    index, albums, splits, _ = open_dataset(cfg)
    counts = [len(a) for a in albums]
    print(f"{index.name}: {len(index.albums)} albums, {len(index.images)} images; task "
          f"{cfg['data']['task']} uses {len(albums)} albums with {min(counts)}-{max(counts)} "
          f"images (median {np.median(counts):.0f})")
    totals = index.targets(albums).sum(axis=0).astype(int)
    print("  ".join(f"{n}={c}" for n, c in zip(index.label_names, totals)))
    for name, s in splits.items():
        print(f"{name}: train {len(s['train'])}, test {len(s['test'])}, shared {len(leakage(s))}")


def cmd_extract(cfg, args):
    _, _, _, store = open_dataset(cfg)
    for name in args.encoders:
        store.extract(name)


def cmd_train(cfg, args):
    from .train import cross_validate
    _, _, splits, store = open_dataset(cfg)
    if args.fold:
        splits = {args.fold: splits[args.fold]}
    size = args.size or cfg["sampling"]["max_images"]
    jobs = [(args.features, size)] if args.features else [
        job for name in args.suite for job in suite(name, cfg["sampling"]["max_images"])]
    for spec, n in jobs:
        cross_validate(cfg, store, splits, spec, n)


def cmd_importance(cfg, args):
    from .importance import run_importance
    _, _, splits, store = open_dataset(cfg)
    run_importance(cfg, store, splits)


def cmd_benchmark(cfg, args):
    from .benchmark import run_benchmark
    from .data import CUFED_LABELS
    run_benchmark(cfg, MAIN, len(CUFED_LABELS))


def cmd_report(cfg, args):
    from .report import write_report
    write_report(cfg)


def cmd_plots(cfg, args):
    from .plots import draw
    draw(cfg, args.only)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="photo_album")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, func, text):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
        p.set_defaults(func=func)
        return p

    command("check", cmd_check, "count albums and images, verify the folds")
    p = command("extract", cmd_extract, "extract and cache features (resumable)")
    p.add_argument("--encoders", nargs="+", default=["clip", "ram_tags"],
                   choices=["clip", "ram_tags", *CNN_NAMES])
    p = command("train", cmd_train, "cross-validate the attention classifier")
    p.add_argument("--suite", nargs="+", default=["main"], choices=["main", "text", "size"])
    p.add_argument("--features", help="one feature set, e.g. clip+ram_join_c_10")
    p.add_argument("--size", type=int, help="images per album, with --features")
    p.add_argument("--fold", help="one fold, e.g. set_0")
    command("importance", cmd_importance, "segmentation and image importance (CUFED)")
    command("benchmark", cmd_benchmark, "inference time, FLOPs, parameters")
    command("report", cmd_report, "tables from the finished runs")
    p = command("plots", cmd_plots, "figures from the finished runs")
    p.add_argument("--only", nargs="+", type=int, choices=range(1, 11))

    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    heartbeat()
    if args.command == "extract":
        restore_features(cfg)
    try:
        args.func(cfg, args)
    except OutOfTime as stop:
        log(f"Time limit reached: {stop}. Finished parts are saved.")
        sys.exit(EXIT_OUT_OF_TIME)
