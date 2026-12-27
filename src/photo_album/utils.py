import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def atomic_write(path, write):
    """A killed process never leaves a half-written file under the final name."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, lambda f: f.write(json.dumps(value, indent=1).encode()))


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def heartbeat(every=60):
    """Log memory use once a minute, so a stuck run can be told from a slow one."""
    def loop():
        while True:
            time.sleep(every)
            text = "alive"
            try:
                info = dict(line.split(":") for line in open("/proc/meminfo"))
                text += f" | RAM free {int(info['MemAvailable'].split()[0]) / 1e6:.1f} GB"
            except OSError:
                pass
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                text += f" | GPU {(total - free) / 1e9:.1f}/{total / 1e9:.1f} GB"
            log(text)
    threading.Thread(target=loop, daemon=True).start()
