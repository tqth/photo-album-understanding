"""Collect finished runs into CSV files and one RESULTS.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .data import CUFED_LABELS, PEC_LABELS
from .experiments import FUSION, MAIN, TEXT, SIZES
from .importance import VARIANTS
from .metrics import decide
from .train import spread
from .utils import log

GROUPS = {"cufed_single": "ML-CUFED (single-label)", "cufed_multi": "ML-CUFED (multi-label)",
          "pec_single": "PEC"}
NAMES = {
    "mobilenet_v2": "MobileNetV2", "inception_v3": "InceptionV3", "resnet101": "ResNet-101",
    "efficientnet_b5": "EfficientNetB5", "efficientnet_b7": "EfficientNetB7", "clip": "CLIP-I",
    "attention": "Attention-based", "svr": "SVR (CLIP only)", "svr_binary": "SVR (CLIP + binary)",
    "svr_prob": "SVR (CLIP + probabilistic)", "svr_text": "SVR (CLIP + textual)",
}


def pretty(spec):
    def one(s):
        if s in NAMES:
            return NAMES[s]
        _, how, encoder, n = s.split("_")
        return f"RAM-{how}-{encoder.upper()}-{n}"
    return " + ".join(one(s) for s in spec.split("+"))


class Results:
    def __init__(self, outputs):
        self.root = Path(outputs)
        self.runs = self.root / "runs"

    def folds(self, group, spec, size):
        files = sorted((self.runs / group / f"{spec}__n{size}").glob("set_*.json"))
        return [json.loads(f.read_text()) for f in files]

    def summary(self, group, spec, size):
        """Mean and std in percent over the finished folds, or None."""
        folds = self.folds(group, spec, size)
        if not folds:
            return None
        row = {"method": pretty(spec), "folds": len(folds)}
        for key in folds[0]["scores"]:
            values = [f["scores"][key] * 100 for f in folds]
            row[key], row[key + "_std"] = float(np.mean(values)), spread(values)
        return row

    def predictions(self, group, spec, size):
        """Test predictions of all folds together (each album once with disjoint folds)."""
        files = sorted((self.runs / group / f"{spec}__n{size}").glob("set_*.npz"))
        if not files:
            return None
        data = [np.load(f) for f in files]
        return {k: np.concatenate([d[k] for d in data]) for k in ("y", "prob", "albums")}

    def importance(self):
        rows = []
        for variant in VARIANTS:
            folds = [json.loads(f.read_text()) for f in
                     sorted((self.runs / "cufed_importance" / variant).glob("set_*.json"))]
            for protocol in ("standard", "notebook") if folds else ():
                row = {"protocol": protocol, "variant": variant, "method": NAMES[variant],
                       "folds": len(folds)}
                for key in folds[0]["protocols"][protocol]:
                    if key.startswith(("spearman", "top")):
                        scale = 1 if key == "spearman" else 100
                        values = [f["protocols"][protocol][key] * scale for f in folds]
                        row[key], row[key + "_std"] = float(np.mean(values)), spread(values)
                rows.append(row)
        return rows

    def segmentation(self):
        rows = []
        files = sorted((self.runs / "cufed_importance" / "segmentation").glob("set_*.json"))
        for name in ("tuned", "fixed") if files else ():
            folds = [json.loads(f.read_text())["test"][name] for f in files]
            row = {"threshold": name, "folds": len(folds)}
            for key in ("image_accuracy", "boundary_precision", "boundary_recall", "boundary_f1"):
                values = [f[key] * 100 for f in folds]
                row[key], row[key + "_std"] = float(np.mean(values)), spread(values)
            rows.append(row)
        return rows

    def benchmark(self):
        path = self.root / "benchmark.json"
        return json.loads(path.read_text()) if path.exists() else None


def labels_of(group):
    return PEC_LABELS if group.startswith("pec") else CUFED_LABELS


def per_class(found, group):
    task = group.split("_")[1]
    y, pred = found["y"].astype(int), decide(found["prob"], task)
    p, r, f1, n = precision_recall_fscore_support(y, pred, average=None, zero_division=0)
    return pd.DataFrame({"class": labels_of(group), "accuracy": (y == pred).mean(axis=0) * 100,
                         "precision": p * 100, "recall": r * 100, "f1": f1 * 100, "albums": n})


def confusion(found, group):
    names = labels_of(group)
    matrix = confusion_matrix(found["y"].argmax(1), found["prob"].argmax(1),
                              labels=range(len(names)))
    return pd.DataFrame(matrix, index=names, columns=names)


def display(frame):
    """Fold every `x`, `x_std` pair into one 'mean ± std' column."""
    out = pd.DataFrame()
    for column in frame:
        if column.endswith("_std"):
            continue
        if column + "_std" in frame:
            digits = 4 if column == "spearman" else 2
            out[column] = [f"{m:.{digits}f} ± {s:.{digits}f}"
                           for m, s in zip(frame[column], frame[column + "_std"])]
        else:
            out[column] = frame[column]
    return out


def write_report(cfg):
    results = Results(cfg["paths"]["outputs"])
    folder = results.root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    text = ["# Results", "", "Mean ± standard deviation over the finished folds (see `folds`). "
            "Accuracy on multi-label data counts an album as correct when at least one predicted "
            "label is right; `exact_match` requires all of them.", ""]

    def add(title, name, rows, note=""):
        rows = [r for r in rows if r]
        if not rows:
            return
        frame = pd.DataFrame(rows)
        frame.to_csv(folder / f"{name}.csv", index=False)
        text.extend([f"## {title}", ""] + ([note, ""] if note else [])
                    + [display(frame).to_markdown(index=False, floatfmt=".2f"), ""])

    full = cfg["sampling"]["max_images"]
    for group, title in GROUPS.items():
        add(f"Event recognition: {title}", f"main_{group}",
            [results.summary(group, s, full) for s in MAIN])
        add(f"RAM tag embeddings: {title}", f"text_{group}",
            [results.summary(group, s, full) for s in TEXT])
        sizes = [(n, results.summary(group, FUSION, n)) for n in SIZES]
        add(f"Images per album: {title}", f"size_{group}",
            [{"images": n, **row} for n, row in sizes if row])
        found = results.predictions(group, FUSION, full)
        if found is not None:
            add(f"Per class, {pretty(FUSION)}: {title}", f"per_class_{group}",
                per_class(found, group).to_dict("records"), "Test predictions of all folds pooled.")
            if group.endswith("single"):
                confusion(found, group).to_csv(folder / f"confusion_{group}.csv")
    add("Image importance: ML-CUFED", "importance",
        results.importance(),
        "`standard`: ground-truth albums, scaler fitted on training images. `notebook`: albums "
        "cut by the segmentation model, scaler refitted on test images.")
    add("Album segmentation: ML-CUFED", "segmentation", results.segmentation())
    bench = results.benchmark()
    if bench:
        note = (f"{bench['device']}, mixed precision: {bench['mixed_precision']}, "
                f"{bench['repeats']} repeats after {bench['warmup']} warm-up runs. Image loading "
                "is excluded. 1 multiply-add = 2 FLOPs.")
        add("Cost per block", "benchmark_blocks",
            [{"block": k, "ms_input": v["ms_single"], "ms_input_std": v["ms_single_std"],
              f"ms_batch{bench['images_per_album']}": v["ms_album"],
              "gflops": v["gflops"], "mparams": v["mparams"]}
             for k, v in bench["blocks"].items()], note)
        add("Cost per pipeline", "benchmark_pipelines",
            [{"method": pretty(k), **{c: v[c] for c in
              ("ms_image", "ms_album", "gflops_image", "gflops_album", "mparams")}}
             for k, v in bench["pipelines"].items()],
            f"An album has {bench['images_per_album']} images.")
    (results.root / "RESULTS.md").write_text("\n".join(text), encoding="utf8")
    log(f"Wrote {results.root / 'RESULTS.md'} and {folder}")
