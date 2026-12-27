"""Inference time, FLOPs and parameter count of every block and of each full pipeline.

Time covers the network on the device (plus tokenisation and tag decoding), after warm-up and
with GPU synchronisation. Reading and resizing images is excluded. One multiply-add counts as
2 FLOPs; MACs = FLOPs / 2.
"""
import gc
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from . import encoders
from .config import find_input
from .features import TEXT_SPEC
from .models import AttentionClassifier
from .utils import log, save_json

TAGS = "bride church cake dress flower groom person suit table wedding"  # a typical 10-tag string


def count_params(*items):
    return sum(p.numel() for item in items
               for p in ([item] if isinstance(item, torch.Tensor) else item.parameters()))


def count_flops(call):
    """Fused attention kernels are not all known to the counter, so use the plain math path."""
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with FlopCounterMode(display=False) as counter, sdpa_kernel(SDPBackend.MATH):
            call()
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    return counter.get_total_flops()


def timed(call, warmup, repeats):
    """Milliseconds per call: (mean, std, median)."""
    cuda = torch.cuda.is_available()
    values = []
    for i in range(warmup + repeats):
        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        if cuda:
            torch.cuda.synchronize()
        if i >= warmup:
            values.append((time.perf_counter() - start) * 1000)
    return float(np.mean(values)), float(np.std(values)), float(np.median(values))


def measure(name, call, params, album, opts):
    """`call(n)` runs the block on n inputs; an album is `album` of them in one batch."""
    with torch.no_grad(), torch.autocast(encoders.device().type,
                                         enabled=torch.cuda.is_available()):
        flops = count_flops(lambda: call(1))
        one = timed(lambda: call(1), opts["warmup"], opts["repeats"])
        many = timed(lambda: call(album), opts["warmup"], opts["repeats"])
    row = {"ms_single": one[0], "ms_single_std": one[1], "ms_single_median": one[2],
           "ms_album": many[0], "ms_album_std": many[1],
           "gflops": flops / 1e9, "mparams": params / 1e6}
    log(f"[benchmark] {name:16s} {one[0]:8.2f} ms/input  {many[0]:9.2f} ms/{album} inputs  "
        f"{row['gflops']:8.2f} GFLOPs  {row['mparams']:7.2f} M params")
    gc.collect()
    torch.cuda.empty_cache()
    return row


def input_size(transform):
    from PIL import Image
    return tuple(transform(Image.new("RGB", (640, 480))).shape)


def blocks(cfg, album):
    dev = encoders.device()
    for name in ["clip", *encoders.CNN_NAMES]:
        model, transform = encoders.image_encoder(name)
        x = torch.randn(album, *input_size(transform), device=dev)
        yield name, (lambda n: model(x[:n])), count_params(model)
        del model
    weights = cfg["paths"]["ram_weights"]
    model, transform = encoders.ram_tagger(
        find_input("ram_swin_large_14m.pth") if weights == "auto" else weights)
    x = torch.randn(album, *input_size(transform), device=dev)
    # Only the tagging path runs; RAM also carries modules that are used in training alone.
    used = [getattr(model, k) for k in
            ("visual_encoder", "image_proj", "tagging_head", "fc", "wordvec_proj", "label_embed")]
    yield "ram", (lambda n: encoders.ram_tags(model, x[:n])), count_params(*used)
    del model, used
    import clip
    full = clip.load(encoders.CLIP_NAME, device=dev)[0]
    params = count_params(full) - count_params(full.visual)
    del full
    encode = encoders.text_encoder("c")
    yield "text_c", (lambda n: encode([TAGS] * n)), params
    from sentence_transformers import SentenceTransformer
    params = count_params(SentenceTransformer(encoders.SBERT_NAME, device="cpu"))
    encode = encoders.text_encoder("s")
    yield "text_s", (lambda n: encode([TAGS] * n)), params


def attention_row(dim, classes, album, opts):
    model = AttentionClassifier(dim, classes).to(encoders.device()).eval()
    x = torch.randn(1, album, dim, device=encoders.device())
    with torch.no_grad():
        flops = count_flops(lambda: model(x))
        ms = timed(lambda: model(x), opts["warmup"], opts["repeats"])
    return {"ms_album": ms[0], "gflops": flops / 1e9, "mparams": count_params(model) / 1e6}


def pipeline(spec, parts, dims, classes, album, opts):
    """Sum of the blocks one feature spec needs, per image and per album."""
    needed, dim = [], 0
    for source in spec.split("+"):
        match = TEXT_SPEC.match(source)
        if match:
            needed += ["ram", f"text_{match.group(2)}"]
            dim += dims[f"text_{match.group(2)}"]
        else:
            needed.append(source)
            dim += dims[source]
    head = attention_row(dim, classes, album, opts)
    row = {"blocks": needed,
           "ms_image": sum(parts[k]["ms_single"] for k in needed),
           "ms_album": sum(parts[k]["ms_album"] for k in needed) + head["ms_album"],
           "gflops_image": sum(parts[k]["gflops"] for k in needed),
           "mparams": sum(parts[k]["mparams"] for k in needed) + head["mparams"],
           "attention": head}
    row["gflops_album"] = row["gflops_image"] * album + head["gflops"]
    return row


DIMS = {"clip": 512, "text_c": 512, "text_s": 384, "mobilenet_v2": 1280, "inception_v3": 2048,
        "resnet101": 2048, "efficientnet_b5": 2048, "efficientnet_b7": 2560}


def run_benchmark(cfg, specs, classes):
    opts, album = cfg["benchmark"], cfg["sampling"]["max_images"]
    parts = {name: measure(name, call, params, album, opts)
             for name, call, params in blocks(cfg, album)}
    rows = {spec: pipeline(spec, parts, DIMS, classes, album, opts) for spec in specs}
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor()
    save_json(Path(cfg["paths"]["outputs"]) / "benchmark.json", {
        "device": gpu, "torch": torch.__version__, "mixed_precision": torch.cuda.is_available(),
        "images_per_album": album, "warmup": opts["warmup"], "repeats": opts["repeats"],
        "blocks": parts, "pipelines": rows})
