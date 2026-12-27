"""Paper figures, saved as 300 dpi PNG and vector PDF. Every figure reads finished runs."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, NullFormatter
from PIL import Image

from .encoders import CNN_NAMES
from .experiments import FUSION, MAIN, SIZES, TAG_COUNTS
from .metrics import decide
from .report import GROUPS, Results, confusion, labels_of, per_class, pretty
from .utils import log

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])
FAMILIES = ["CNN", "CLIP image", "RAM tags", "Fusion"]
MARKERS = ["o", "s", "^", "D"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.8, "pdf.fonttype": 42, "savefig.dpi": 300,
})


class Missing(Exception):
    """The runs a figure needs have not been made yet."""


def family(spec):
    if "+" in spec:
        return 3
    return 0 if spec in CNN_NAMES else 1 if spec == "clip" else 2


def save(fig, folder, name):
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def dots(ax, rows, key, colors, digits=2, markers=None):
    """Horizontal dot plot with fold error bars and the value written beside each dot."""
    for y, row in enumerate(rows):
        ax.errorbar(row[key], y, xerr=row[key + "_std"], fmt=markers[y] if markers else "o",
                    color=colors[y], markersize=6, capsize=2.5, elinewidth=1.2)
        ax.annotate(f"{row[key]:.{digits}f}", (row[key] + row[key + "_std"], y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), [r["method"] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)


# 1 ------------------------------------------------------------------ method comparison
def fig_methods(cfg, results, folder):
    drawn = 0
    for group in GROUPS:
        found = [(s, results.summary(group, s, cfg["sampling"]["max_images"])) for s in MAIN]
        found = [(s, r) for s, r in found if r]
        if not found:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 0.36 * len(found) + 1.3), sharey=True)
        colors = [SERIES[family(s)] for s, _ in found]
        markers = [MARKERS[family(s)] for s, _ in found]
        for ax, key, label in zip(axes, ("accuracy", "mAP"), ("Accuracy (%)", "mAP (%)")):
            dots(ax, [r for _, r in found], key, colors, markers=markers)
            ax.set_xlabel(label)
        fig.suptitle(GROUPS[group], x=0.01, ha="left", fontweight="bold")
        used = sorted({family(s) for s, _ in found})
        fig.legend(handles=[Line2D([], [], color=SERIES[i], marker=MARKERS[i], ls="",
                                   label=FAMILIES[i]) for i in used],
                   loc="upper right", ncols=len(used))
        fig.tight_layout()
        save(fig, folder, f"01_methods_{group}")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main")


# 2 ------------------------------------------------------------------ RAM tag ablation
def fig_text(cfg, results, folder):
    drawn = 0
    for group in GROUPS:
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3), sharey=True)
        lines = 0
        for ax, encoder, title in zip(axes, "cs", ("CLIP text encoder", "SBERT")):
            for i, (how, label) in enumerate((("join", "Concatenated"), ("avg", "Average pooling"),
                                              ("max", "Max pooling"))):
                rows = [(n, results.summary(group, f"ram_{how}_{encoder}_{n}",
                                            cfg["sampling"]["max_images"])) for n in TAG_COUNTS]
                rows = [(n, r) for n, r in rows if r]
                if not rows:
                    continue
                lines += 1
                ax.errorbar([n for n, _ in rows], [r["accuracy"] for _, r in rows],
                            yerr=[r["accuracy_std"] for _, r in rows], color=SERIES[i],
                            marker=MARKERS[i], markersize=6, capsize=2.5, elinewidth=1,
                            label=label)
            ax.set_title(title)
            ax.set_xlabel("Tags per image")
            ax.set_xticks(TAG_COUNTS)
        if lines:
            axes[0].set_ylabel("Accuracy (%)")
            fig.suptitle(GROUPS[group], x=0.01, ha="left", fontweight="bold")
            entries = {n: h for ax in axes for h, n in zip(*ax.get_legend_handles_labels())}
            fig.legend(entries.values(), entries.keys(), loc="upper right", ncols=3)
            fig.tight_layout()
            save(fig, folder, f"02_tags_{group}")
            drawn += 1
        plt.close(fig)
    if not drawn:
        raise Missing("train --suite text")


# 3 ------------------------------------------------------------------ images per album
def fig_size(cfg, results, folder):
    data = {g: [(n, r) for n in SIZES if (r := results.summary(g, FUSION, n))] for g in GROUPS}
    data = {g: rows for g, rows in data.items() if len(rows) > 1}
    if not data:
        raise Missing("train --suite size")
    fig, axes = plt.subplots(1, len(data), figsize=(3.4 * len(data), 3), squeeze=False, sharey=True)
    for ax, (group, rows) in zip(axes[0], data.items()):
        for i, (key, label) in enumerate((("accuracy", "Accuracy"), ("mAP", "mAP"))):
            ax.errorbar([n for n, _ in rows], [r[key] for _, r in rows],
                        yerr=[r[key + "_std"] for _, r in rows], color=SERIES[i],
                        marker=MARKERS[i], markersize=6, capsize=2.5, elinewidth=1, label=label)
        ax.set_title(GROUPS[group])
        ax.set_xlabel("Images per album")
        ax.set_xticks(SIZES)
    axes[0][0].set_ylabel("Score (%)")
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, folder, "03_album_size")


# 4 ------------------------------------------------------------------ confusion matrices
def fig_confusion(cfg, results, folder):
    drawn = 0
    for group in ("cufed_single", "pec_single"):
        found = results.predictions(group, FUSION, cfg["sampling"]["max_images"])
        if found is None:
            continue
        counts = confusion(found, group)
        share = counts.to_numpy() / np.maximum(counts.to_numpy().sum(1, keepdims=True), 1)
        side = 0.33 * len(counts) + 1.8
        fig, ax = plt.subplots(figsize=(side + 0.6, side))
        image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i, j in zip(*np.nonzero(counts.to_numpy())):
            ax.text(j, i, counts.iat[i, j], ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.5 else INK)
        ax.set_xticks(range(len(counts)), counts.columns, rotation=90, color=INK)
        ax.set_yticks(range(len(counts)), counts.index, color=INK)
        ax.set(xlabel="Predicted", ylabel="True", title=f"{GROUPS[group]}, all folds (albums)")
        ax.grid(False)
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="Share of the true class")
        save(fig, folder, f"04_confusion_{group}")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main")


# 5 ------------------------------------------------------------------ F1 per class
def fig_per_class(cfg, results, folder):
    drawn = 0
    for group in GROUPS:
        found = results.predictions(group, FUSION, cfg["sampling"]["max_images"])
        if found is None:
            continue
        frame = per_class(found, group).sort_values("f1", ascending=False)
        fig, ax = plt.subplots(figsize=(5.5, 0.25 * len(frame) + 0.9))
        ax.barh(range(len(frame)), frame["f1"], height=0.65, color=SERIES[0])
        for y, (f1, n) in enumerate(zip(frame["f1"], frame["albums"])):
            ax.text(f1 + 1, y, f"{f1:.1f}  (n={n})", va="center", fontsize=7.5)
        ax.set_yticks(range(len(frame)), frame["class"], color=INK)
        ax.set_ylim(len(frame) - 0.4, -0.6)
        ax.set(xlim=(0, 118), xticks=range(0, 101, 20), xlabel="F1 (%)", title=GROUPS[group])
        ax.grid(axis="y", visible=False)
        save(fig, folder, f"05_per_class_{group}")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main")


# 6 ------------------------------------------------------------------ image importance
def fig_importance(cfg, results, folder):
    rows = results.importance()
    if not rows:
        raise Missing("importance")
    for protocol in ("standard", "notebook"):
        part = [r for r in rows if r["protocol"] == protocol]
        fig, axes = plt.subplots(1, 4, figsize=(11, 0.34 * len(part) + 1.2), sharey=True)
        colors = [SERIES[1 if r["variant"] == "attention" else 0] for r in part]
        for ax, key, label in zip(axes, ("spearman", "top3", "top5", "top10"),
                                  ("Spearman", "Top-3 (%)", "Top-5 (%)", "Top-10 (%)")):
            dots(ax, part, key, colors, 3 if key == "spearman" else 1)
            ax.set_xlabel(label)
        title = "ground-truth albums" if protocol == "standard" else "predicted albums"
        fig.suptitle(f"Image importance, {title}", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save(fig, folder, f"06_importance_{protocol}")


# 7 ------------------------------------------------------------------ accuracy against cost
def fig_cost(cfg, results, folder):
    bench = results.benchmark()
    if not bench:
        raise Missing("benchmark")
    drawn = 0
    for group in GROUPS:
        points = [(s, r, bench["pipelines"][s]) for s in MAIN if s in bench["pipelines"]
                  and (r := results.summary(group, s, cfg["sampling"]["max_images"]))]
        if not points:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, key, label in ((axes[0], "ms_album", "Inference time per album (ms, log scale)"),
                               (axes[1], "gflops_album", "GFLOPs per album (log scale)")):
            for i, (spec, row, cost) in enumerate(points, start=1):
                ax.scatter(cost[key], row["accuracy"], s=110 + 1.2 * cost["mparams"], alpha=0.55,
                           color=SERIES[family(spec)], marker=MARKERS[family(spec)],
                           edgecolor="white", linewidth=1)
                ax.annotate(str(i), (cost[key], row["accuracy"]), fontsize=8, ha="center",
                            va="center", fontweight="bold")
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.margins(x=0.2, y=0.15)
            ax.set_xlabel(label)
        axes[0].set_ylabel("Accuracy (%)")
        axes[1].legend(  # points sit close together, so they carry numbers and this is the key
            handles=[Line2D([], [], ls="", color=SERIES[family(s)], marker=MARKERS[family(s)],
                            label=f"{i}  {pretty(s)}") for i, (s, _, _) in enumerate(points, 1)],
            loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle(f"{GROUPS[group]}: accuracy and cost on {bench['device']} "
                     "(marker area: parameters)", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save(fig, folder, f"07_cost_{group}")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main")


# 8 ------------------------------------------------------------------ learning curves
def fig_curves(cfg, results, folder):
    drawn = 0
    for group in GROUPS:
        folds = results.folds(group, FUSION, cfg["sampling"]["max_images"])
        if not folds:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
        for ax, keys, label in (
                (axes[0], (("loss", "Train"), ("test_loss", "Test")), "Loss"),
                (axes[1], (("accuracy", "Accuracy"), ("mAP", "mAP")), "Test score (%)")):
            for i, (key, name) in enumerate(keys):
                values = np.array([[e[key] for e in f["history"]] for f in folds])
                values = values * (100 if ax is axes[1] else 1)
                epochs = np.arange(1, values.shape[1] + 1)
                mean, std = values.mean(0), values.std(0, ddof=1) if len(values) > 1 else 0
                ax.plot(epochs, mean, color=SERIES[i], label=name, ls="-" if i == 0 else "--")
                ax.fill_between(epochs, mean - std, mean + std, color=SERIES[i], alpha=0.15, lw=0)
            ax.set(xlabel="Epoch", ylabel=label)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend()
        fig.suptitle(f"{GROUPS[group]}, {pretty(FUSION)}: mean ± std over {len(folds)} folds",
                     x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save(fig, folder, f"08_curves_{group}")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main")


# 9, 10 need the dataset of the given config ------------------------- t-SNE
def fig_tsne(cfg, results, folder):
    from sklearn.manifold import TSNE

    from .cli import open_dataset
    index, albums, _, store = open_dataset(cfg)
    albums = [a for a in albums if len(a.labels) == 1]
    size = cfg["sampling"]["max_images"]
    y = index.targets(albums).argmax(1)
    shown = np.argsort(-np.bincount(y), kind="stable")[:8]  # one hue per class, eight at most
    specs = ["clip", "ram_join_c_10", FUSION]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, spec in zip(axes, specs):
        x = store.album_tensor(spec, albums, size).mean(axis=1)
        x = (x - x.mean(0)) / (x.std(0) + 1e-6)
        points = TSNE(init="pca", random_state=0, metric="cosine",
                      perplexity=min(30, (len(x) - 1) / 3)).fit_transform(x)
        rest = ~np.isin(y, shown)
        ax.scatter(*points[rest].T, s=8, color="#cfcfcf", lw=0)
        for i, c in enumerate(shown):
            ax.scatter(*points[y == c].T, s=14, color=SERIES[i], marker="os^DvP*X"[i], lw=0)
        ax.set(title=pretty(spec), xticks=[], yticks=[])
        ax.grid(False)
    handles = [Line2D([], [], ls="", color=SERIES[i], marker="os^DvP*X"[i],
                      label=index.label_names[c]) for i, c in enumerate(shown)]
    handles.append(Line2D([], [], ls="", color="#cfcfcf", marker="o", label="Other classes"))
    fig.legend(handles=handles, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    save(fig, folder, f"09_tsne_{index.name}_{cfg['data']['task']}")


# ------------------------------------------------------------------- example images
def show(ax, index, position, caption="", color=None):
    with Image.open(index.root / index.images[position]) as img:
        img = img.convert("RGB")
        img.thumbnail((360, 360))
        ax.imshow(img)
    ax.set_title(caption, fontsize=7.5, fontweight="normal", loc="center")
    ax.set_axis_off()
    if color:
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False,
                               edgecolor=color, linewidth=3))


def fig_examples(cfg, results, folder):
    from .cli import open_dataset
    index, _, _, _ = open_dataset(cfg)
    drawn = 0
    group = f"{index.name}_{cfg['data']['task']}"
    found = results.predictions(group, FUSION, cfg["sampling"]["max_images"])
    if found is not None:
        task = cfg["data"]["task"]
        pred, y = decide(found["prob"], task), found["y"].astype(int)
        wrong = np.flatnonzero(~(pred & y).any(1))
        confidence = found["prob"][wrong].max(1)
        wrong = wrong[np.argsort(-confidence)][:5]  # the most confident mistakes
        if len(wrong):
            fig, axes = plt.subplots(len(wrong), 6, figsize=(10, 1.9 * len(wrong)), squeeze=False)
            names = np.array(labels_of(group))
            for row, k in zip(axes, wrong):
                album = index.by_id[str(found["albums"][k])]
                picks = index.sample(album, 6, cfg["sampling"]["seed"])
                for ax, position in zip(row, picks):
                    show(ax, index, position)
                row[0].set_title(f"True: {', '.join(names[y[k] > 0])}\n"
                                 f"Predicted: {', '.join(names[pred[k] > 0])}", loc="left",
                                 fontsize=8, fontweight="normal")
            fig.tight_layout()
            save(fig, folder, f"10_mistakes_{group}")
            drawn += 1
    files = sorted((results.runs / "cufed_importance" / "svr").glob("set_*.npz"))
    if index.name == "cufed" and files:
        data = np.load(files[0])
        order = np.argsort(data["images"])
        images, pred, truth = (data[k][order] for k in ("images", "pred", "truth"))
        test = [a for a in index.albums if a.start in set(images.tolist()) and len(a) >= 6]
        rng = np.random.default_rng(cfg["sampling"]["seed"])
        chosen = rng.choice(len(test), min(4, len(test)), replace=False)
        fig, axes = plt.subplots(len(chosen), 6, figsize=(10, 2 * len(chosen)), squeeze=False)
        for row, k in zip(axes, chosen):
            rows = np.flatnonzero((images >= test[k].start) & (images < test[k].end))
            ranking = rows[np.argsort(-pred[rows])]
            best = set(rows[np.argsort(-np.nan_to_num(truth[rows], nan=-1))][:5].tolist())
            for ax, r in zip(row, [*ranking[:3], *ranking[-3:]]):
                rank = int(np.flatnonzero(ranking == r)[0]) + 1
                show(ax, index, images[r], f"rank {rank}/{len(rows)}\npred {pred[r]:.2f}, "
                     f"true {truth[r]:.2f}", SERIES[0] if r in best else None)
        fig.suptitle("Three highest and three lowest ranked images per album "
                     "(blue frame: true top 5)", x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save(fig, folder, "10_importance_examples")
        drawn += 1
    if not drawn:
        raise Missing("train --suite main, or importance")


FIGURES = {1: fig_methods, 2: fig_text, 3: fig_size, 4: fig_confusion, 5: fig_per_class,
           6: fig_importance, 7: fig_cost, 8: fig_curves, 9: fig_tsne, 10: fig_examples}


def draw(cfg, only=None):
    results = Results(cfg["paths"]["outputs"])
    folder = results.root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for number in only or FIGURES:
        try:
            FIGURES[number](cfg, results, folder)
            log(f"Figure {number} saved")
        except Missing as need:
            log(f"Figure {number} skipped, it needs: {need}")
