"""Album segmentation and image importance prediction on CUFED.

Two evaluation protocols are reported side by side:
  standard  ground-truth albums; the scaler is fitted on training images only
  notebook  albums cut by the segmentation model; the scaler is refitted on the test images
"""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from .data import load_importance
from .encoders import device
from .metrics import decide
from .models import ImageClassifier
from .train import load_model, run_fold, settings
from .utils import atomic_write, log, save_json, seed_everything

VARIANTS = ["attention", "svr", "svr_binary", "svr_prob", "svr_text"]


# -------------------------------------------------------------------- ranking metrics
def ranking_scores(pred, truth, starts, ks=(3, 5, 10)):
    """Spearman averaged over albums, and overlap of predicted and true top-k (pooled)."""
    rho, hit, total = [], dict.fromkeys(ks, 0), dict.fromkeys(ks, 0)
    for a, b in zip(starts, [*starts[1:], len(pred)]):
        p, t = pred[a:b], truth[a:b]
        if len(p) > 1 and np.ptp(p) > 0 and np.ptp(t) > 0:
            rho.append(spearmanr(p, t).statistic)
        for k in ks:
            n = min(k, b - a)
            best = np.argsort(-t, kind="stable")[:n]
            hit[k] += len(np.intersect1d(np.argsort(-p, kind="stable")[:n], best))
            total[k] += n
    return {"spearman": float(np.mean(rho)) if rho else float("nan"),
            "albums_scored": len(rho), "albums": len(starts),
            **{f"top{k}": hit[k] / total[k] for k in ks}}


# -------------------------------------------------------------------- segmentation
def fit_segmenter(x, y, opts, seed):
    seed_everything(seed)
    x, y = torch.as_tensor(x, device=device()), torch.as_tensor(y, device=device())
    model = ImageClassifier(x.shape[1], y.shape[1]).to(device())
    optimizer = torch.optim.Adam(model.parameters(), lr=opts["lr"], eps=1e-7)
    for epoch in range(1, opts["epochs"] + 1):
        total = 0.0
        for idx in torch.randperm(len(x), device=x.device).split(opts["batch_size"]):
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        if epoch % 5 == 0 or epoch == opts["epochs"]:
            log(f"  segmenter epoch {epoch}/{opts['epochs']} loss {float(total) / len(x):.4f}")
    return model


def cut(prob, threshold):
    """A new album starts where consecutive confidence vectors differ by more than threshold."""
    jump = np.linalg.norm(np.diff(prob, axis=0), axis=1) > threshold
    return [0, *(np.flatnonzero(jump) + 1).tolist()]


def segment_scores(starts, true_starts, event_prob, y):
    lengths = np.diff([*starts, len(y)])
    per_image = np.repeat(event_prob > 0.5, lengths, axis=0)
    found, real = set(starts[1:]), set(true_starts[1:])
    precision = len(found & real) / len(found) if found else 0.0
    recall = len(found & real) / len(real) if real else 0.0
    return {"image_accuracy": float((per_image == (y > 0.5)).all(axis=1).mean()),
            "boundary_precision": precision, "boundary_recall": recall,
            "boundary_f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0,
            "segments": len(starts), "albums": len(true_starts)}


# -------------------------------------------------------------------- SVR
def make_svr(opts, n):
    """cuML on GPU when available. scikit-learn is quadratic, so it gets a capped sample."""
    if opts["backend"] in ("auto", "cuml"):
        try:
            from cuml.svm import SVR
            return SVR(kernel="rbf", C=opts["C"], epsilon=opts["epsilon"]), "cuml", n
        except ImportError:
            if opts["backend"] == "cuml":
                raise
    from sklearn.svm import SVR
    return (SVR(kernel="rbf", C=opts["C"], epsilon=opts["epsilon"]), "sklearn",
            min(n, opts["sklearn_max_images"]))


class Stream:
    """Images of several albums laid end to end, with everything the methods need."""

    def __init__(self, index, album_ids, table, truth):
        self.albums = [index.by_id[a] for a in album_ids]
        rows, matrix = table
        self.images = np.concatenate([np.arange(a.start, a.end) for a in self.albums])
        lengths = [len(a) for a in self.albums]
        self.starts = np.cumsum([0, *lengths[:-1]]).tolist()
        self.x = matrix[rows[self.images]].astype(np.float32)
        self.album_y = index.targets(self.albums)
        self.y = np.repeat(self.album_y, lengths, axis=0)
        self.truth = truth[self.images]


def per_image(values, starts, n):
    return np.repeat(values, np.diff([*starts, n]), axis=0)


def label_text(names):
    from .encoders import text_encoder
    words = [re.sub(r"(?<!^)(?=[A-Z])", " ", n).lower() for n in names]
    return text_encoder("c")(words).numpy()


def event_features(variant, prob, labels, text):
    """Event-level input added to CLIP. One row per album (or predicted segment)."""
    if variant == "svr_binary":
        return labels.astype(np.float32)
    if variant == "svr_prob":
        return prob.astype(np.float32)
    return np.stack([text[row > 0].max(axis=0) for row in labels]).astype(np.float32)


def groups_forward(model, x, starts):
    with torch.inference_mode():
        logits, weights = model.forward_groups(torch.as_tensor(x, device=device()), starts)
        return logits.sigmoid().cpu().numpy(), weights.cpu().numpy()


# -------------------------------------------------------------------- experiment
def run_importance(cfg, store, splits):
    if not cfg["data"]["importance"] or cfg["data"]["task"] != "multi":
        raise ValueError("Importance needs CUFED with data.task=multi (configs/cufed_multi.yaml)")
    index, opts = store.index, cfg["importance"]
    truth = load_importance(cfg, index)
    log(f"{int(np.isnan(truth).sum())}/{len(truth)} images have no importance score")
    table = store.image_table("clip")
    out = Path(cfg["paths"]["outputs"]) / "runs" / "cufed_importance"
    text = None
    size = cfg["sampling"]["max_images"]
    for fold, split in splits.items():
        config = {**settings(cfg, split), "importance": opts}
        files = {v: out / v / f"{fold}.json" for v in VARIANTS}
        todo = [v for v, f in files.items()
                if not f.exists() or json.loads(f.read_text())["settings"] != config]
        if not todo:
            continue
        run_fold(cfg, store, splits, fold, "clip", size)  # reused if already trained
        model = load_model(cfg, "clip", size, fold)
        # Album ids start with their event number, so shuffle to get a realistic stream.
        order = {part: random.Random(f"{cfg['splits']['seed']}:{fold}:{part}")
                 .sample(split[part], len(split[part])) for part in ("train", "test")}
        train = Stream(index, list(dict.fromkeys(order["train"])), table, truth)
        test = Stream(index, order["test"], table, truth)

        log(f"[importance {fold}] segmenting {len(test.albums)} test albums")
        segmenter = fit_segmenter(train.x, train.y, opts["segmenter"], cfg["train"]["seed"])
        with torch.inference_mode():
            confidence = {s: segmenter(torch.as_tensor(v.x, device=device())).sigmoid()
                          .cpu().numpy() for s, v in (("train", train), ("test", test))}
        sweep = {}
        for threshold in opts["segmenter"]["thresholds"]:
            starts = cut(confidence["train"], threshold)
            sweep[threshold] = segment_scores(
                starts, train.starts, groups_forward(model, train.x, starts)[0], train.y)
        tuned = max(sweep, key=lambda t: sweep[t]["image_accuracy"])
        segmentation = {}
        for name, threshold in (("tuned", tuned), ("fixed", opts["segmenter"]["threshold"])):
            starts = cut(confidence["test"], threshold)
            segmentation[name] = {"threshold": threshold, **segment_scores(
                starts, test.starts, groups_forward(model, test.x, starts)[0], test.y)}
        save_json(out / "segmentation" / f"{fold}.json", {"train": sweep, "test": segmentation})
        log(f"[segmentation {fold}] {segmentation['tuned']}")

        # Albums as each protocol sees them: (starts, event prob, attention weight, truth)
        known = ~np.isnan(test.truth)
        cuts = {"standard": test.starts,
                "notebook": cut(confidence["test"], opts["segmenter"]["threshold"])}
        train_prob, _ = groups_forward(model, train.x, train.starts)
        usable = np.flatnonzero(~np.isnan(train.truth))
        for variant in todo:
            result = {"variant": variant, "fold": fold, "settings": config, "protocols": {}}
            fitted = None
            if variant != "attention":
                extra = None
                if variant != "svr":
                    if variant == "svr_text" and text is None:
                        text = label_text(index.label_names)
                    extra = event_features(variant, train_prob, train.album_y, text)
                    extra = per_image(extra, train.starts, len(train.x))
                x = train.x if extra is None else np.hstack([train.x, extra])
                svr, backend, limit = make_svr(opts, len(usable))
                rows = usable
                if limit < len(usable):
                    log(f"  scikit-learn SVR: using {limit}/{len(usable)} training images")
                    rows = np.random.default_rng(cfg["train"]["seed"]).choice(
                        usable, limit, replace=False)
                scaler = StandardScaler().fit(x[rows])
                svr.fit(scaler.transform(x[rows]).astype(np.float32), train.truth[rows])
                fitted = svr, scaler
                result.update(backend=backend, train_images=int(limit))
            saved = {}
            for protocol, starts in cuts.items():
                prob, weights = groups_forward(model, test.x, starts)
                if fitted is None:
                    pred = weights
                else:
                    x = test.x
                    if variant != "svr":
                        extra = event_features(variant, prob, decide(prob, "multi"), text)
                        x = np.hstack([x, per_image(extra, starts, len(x))])
                    svr, scaler = fitted
                    if protocol == "notebook":
                        scaler = StandardScaler().fit(x)
                    pred = np.asarray(svr.predict(scaler.transform(x).astype(np.float32)))
                if protocol == "standard":
                    lengths = [int(k.sum()) for k in np.split(known, starts[1:])]
                    kept = [n for n in lengths if n]
                    scores = ranking_scores(pred[known], test.truth[known],
                                            np.cumsum([0, *kept[:-1]]).tolist(), opts["top_k"])
                    saved = {"pred": pred, "truth": test.truth, "images": test.images}
                else:
                    scores = ranking_scores(pred, np.nan_to_num(test.truth), starts, opts["top_k"])
                result["protocols"][protocol] = scores
                log(f"[importance {fold}] {variant:10s} {protocol:8s} "
                    f"rho {scores['spearman']:.4f}  "
                    + "  ".join(f"top{k} {scores[f'top{k}']:.2%}" for k in opts["top_k"]))
            files[variant].parent.mkdir(parents=True, exist_ok=True)
            atomic_write(files[variant].with_suffix(".npz"), lambda f: np.savez(f, **saved))
            save_json(files[variant], result)
