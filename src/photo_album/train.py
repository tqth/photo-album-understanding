"""Train and evaluate the attention classifier, one fold at a time."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .encoders import device
from .metrics import classification
from .models import AttentionClassifier
from .utils import atomic_write, log, save_json, seed_everything


def to_prob(logits, task):
    return logits.softmax(-1) if task == "single" else logits.sigmoid()


def loss_fn(logits, y, task):
    if task == "single":
        return F.cross_entropy(logits, y)
    return F.binary_cross_entropy_with_logits(logits, y)


def run_dir(cfg, spec, size):
    group = f"{cfg['data']['name']}_{cfg['data']['task']}"
    return Path(cfg["paths"]["outputs"]) / "runs" / group / f"{spec}__n{size}"


def settings(cfg, split):
    """Everything that changes a result; a finished run is reused only if this matches."""
    digest = hashlib.sha1(json.dumps(split, sort_keys=True).encode()).hexdigest()
    return {"train": cfg["train"], "sampling": cfg["sampling"], "split": digest}


def fit(x_train, y_train, x_test, y_test, task, opts, seed, tag):
    seed_everything(seed)
    dev = device()
    x_train, y_train, x_test = (torch.as_tensor(v, device=dev) for v in (x_train, y_train, x_test))
    model = AttentionClassifier(x_train.shape[-1], y_train.shape[-1], opts["hidden"]).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=opts["lr"], eps=1e-7)
    history = []
    for epoch in range(1, opts["epochs"] + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x_train), device=dev).split(opts["batch_size"]):
            loss = loss_fn(model(x_train[idx])[0], y_train[idx], task)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        if not np.isfinite(total):
            raise RuntimeError(f"{tag}: loss became {total} at epoch {epoch}")
        # Test scores are logged to follow progress. The last epoch is always the one reported.
        prob = predict(model, x_test, task)
        scores = classification(y_test, prob, task)
        with torch.inference_mode():
            test_loss = loss_fn(model(x_test)[0], torch.as_tensor(y_test, device=dev), task).item()
        history.append({"epoch": epoch, "loss": total / len(x_train), "test_loss": test_loss,
                        "accuracy": scores["accuracy"], "mAP": scores["mAP"]})
        log(f"{tag} epoch {epoch:2d}/{opts['epochs']}  loss {history[-1]['loss']:.4f}  "
            f"acc {scores['accuracy']:.2%}  mAP {scores['mAP']:.2%}")
    return model, prob, scores, history


def predict(model, x, task):
    model.eval()
    with torch.inference_mode():
        x = torch.as_tensor(x, device=device())
        return torch.cat([to_prob(model(b)[0], task) for b in x.split(512)]).cpu().numpy()


def run_fold(cfg, store, splits, fold, spec, size):
    """Returns the result dict; skips folds that already finished with the same settings."""
    split, task = splits[fold], cfg["data"]["task"]
    folder = run_dir(cfg, spec, size)
    path = folder / f"{fold}.json"
    config = settings(cfg, split)
    if path.exists():
        result = json.loads(path.read_text())
        if result["settings"] == config:
            return result
        log(f"{path} was made with other settings, running it again")
    index = store.index
    data = {}
    for part in ("train", "test"):
        albums = [index.by_id[a] for a in split[part]]
        data[part] = store.album_tensor(spec, albums, size), index.targets(albums)
    model, prob, scores, history = fit(
        *data["train"], *data["test"], task, cfg["train"],
        cfg["train"]["seed"], f"[{index.name}-{task} {spec} n={size} {fold}]")
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(folder / f"{fold}.pt", lambda f: torch.save(
        {"state": model.state_dict(), "dim": data["train"][0].shape[-1],
         "classes": len(index.label_names), "hidden": cfg["train"]["hidden"]}, f))
    atomic_write(folder / f"{fold}.npz", lambda f: np.savez(
        f, y=data["test"][1], prob=prob, albums=np.array(split["test"])))
    result = {"dataset": index.name, "task": task, "features": spec, "size": size, "fold": fold,
              "n_train": len(split["train"]), "n_test": len(split["test"]),
              "scores": scores, "history": history, "settings": config}
    save_json(path, result)  # written last: its presence means the fold is complete
    return result


def load_model(cfg, spec, size, fold):
    saved = torch.load(run_dir(cfg, spec, size) / f"{fold}.pt", map_location=device())
    model = AttentionClassifier(saved["dim"], saved["classes"], saved["hidden"]).to(device())
    model.load_state_dict(saved["state"])
    return model.eval()


def spread(values):
    """Sample standard deviation over folds."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def cross_validate(cfg, store, splits, spec, size):
    results = []
    for fold in splits:
        results.append(run_fold(cfg, store, splits, fold, spec, size))
        acc, m_ap = ([r["scores"][k] * 100 for r in results] for k in ("accuracy", "mAP"))
        log(f"== {store.index.name}-{cfg['data']['task']} {spec} n={size}: "
            f"{len(results)}/{len(splits)} folds, running acc {np.mean(acc):.2f} "
            f"± {spread(acc):.2f}, mAP {np.mean(m_ap):.2f} ± {spread(m_ap):.2f}")
    return results
