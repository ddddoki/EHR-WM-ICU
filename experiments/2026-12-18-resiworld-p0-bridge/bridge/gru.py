"""Frozen action-GRU hold-minus-stop MAP contrasts on the MIMIC reserved panel.

Set the authorized host, root and expected mount source. Run with low CPU priority.
Only the ensemble contrast remains on disk, in the project's private directory.
"""
import os
import socket
import subprocess
import sys
from pathlib import Path

os.umask(0o077)
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
ROOT = Path(os.environ["RESIWORLD_ROOT"]).resolve()
PROJECT = ROOT / "resiworld_p0_bridge_20261218"
ARCHIVE = ROOT / "csd_baselines_3AkV8qXz"
EVENTS = ROOT / "resiworld_paths_20261218/clinical/private/events.npz"
RESERVED = ROOT / "csd_scaling_20261204/reserved"
HOLD = ROOT / "resiworld_gain_20261217/hold.npz"
SEEDS = (1203, 1204, 1205)
N = 23060

if not __debug__:
    raise RuntimeError("Panel checks require non-optimized Python")
assert socket.gethostname().split(".")[0] == os.environ["RESIWORLD_HOST"]
source = subprocess.check_output(["findmnt", "-n", "-T", str(ROOT), "-o", "SOURCE"], text=True)
assert source.strip() == os.environ["RESIWORLD_MOUNT"]
if os.nice(0) < 12:
    os.nice(12 - os.nice(0))

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class ActionGRU(nn.Module):
    """Inference layers of csd_baselines_3AkV8qXz/run.py, without its training imports."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(34, 96, 2, batch_first=True)
        self.decoder = nn.GRU(2, 96, 2, batch_first=True)
        self.head = nn.Linear(96, 6)

    def map_median(self, hidden, plan):
        z, _ = self.decoder(plan, hidden)
        return self.head(z).reshape(len(plan), 8, 2, 3)[:, :, 1, 1]


def histories():
    # Verify the row order before inference. No outcomes enter model features.
    with np.load(EVENTS) as evt:
        split = evt["part"]
        assert np.bincount(split).tolist() == [43433, 782, N]
        selected = split == 2
        x, a, pid, y = (evt[key][selected] for key in ("x", "a", "pid", "y"))
    assert x.shape == (N, 48, 9) and a.shape == (N, 8, 2)
    data = np.empty((N, 48, 34), dtype=np.float32)
    offset = 0
    for file in sorted(RESERVED.glob("part*.npz")):
        with np.load(file) as z:
            if "sx" not in z:
                continue
            history = z["sx"].astype(np.float32, copy=False)
            window = slice(offset, offset + len(history))
            assert np.array_equal(pid[window], z["sp"])
            assert np.array_equal(y[window], z["sy"][:, :, 1].astype(np.float32), equal_nan=True)
            assert np.array_equal(a[window], z["sa"][:, :, :2].astype(np.float32))
            assert np.array_equal(x[window], history[:, :, [1, 9, 10, 11, 12, 17, 18, 19, 33]])
            data[window] = history
            offset += len(history)
    assert offset == N and np.isfinite(data).all()
    eligible = (x[:, -1, 8] == 0) & np.isfinite(y[:, 3:]).any(1)
    on = eligible & (x[:, -1, 1] > 0)
    assert (eligible.sum(), on.sum(), len(np.unique(pid[on]))) == (22789, 15615, 1616)
    # Preserve all rows, including zero dose and missing follow-up, in the original order.
    hold = np.repeat(x[:, -1:, 1:3], 8, axis=1).astype(np.float32)
    stop = hold.copy()
    stop[:, :, 0] = 0.0
    assert np.array_equal(hold[:, :, 1], stop[:, :, 1])
    return tuple(torch.from_numpy(v).clamp_(-15, 15) for v in (data, hold, stop))


@torch.inference_mode()
def main():
    private = PROJECT / "private"
    assert private.is_dir() and private.resolve() == private
    output = private / "gru.npz"
    if output.exists():
        raise FileExistsError("Private GRU output already exists")
    history, hold, stop = histories()
    print("Reserved panel order and plan inputs verified", flush=True)
    mean = np.zeros((N, 8), dtype=np.float64)
    with np.load(HOLD) as check:
        for seed in SEEDS:
            model = ActionGRU()
            model.load_state_dict(torch.load(ARCHIVE / f"GRU_{seed}.pt",
                                             map_location="cpu", weights_only=True))
            model.eval()
            keep, withdraw = [], []
            for x, u, v in zip(history.split(512), hold.split(512), stop.split(512)):
                _, state = model.encoder(x)
                keep.append(model.map_median(state, u))
                withdraw.append(model.map_median(state, v))
            keep = torch.cat(keep).numpy().astype(np.float64)
            withdraw = torch.cat(withdraw).numpy().astype(np.float64)
            assert keep.shape == withdraw.shape == (N, 8)
            assert np.isfinite(keep).all() and np.isfinite(withdraw).all()
            error = float(np.abs(keep - check[f"GRU_{seed}"]).max())
            assert error < 2e-5, "Held-plan predictions differ from the frozen reference"
            assert np.allclose(keep[hold[:, 0, 0] == 0], withdraw[hold[:, 0, 0] == 0], atol=1e-6)
            # Both predictions are (MAP - 75) / 15. Their common offset cancels.
            mean += (keep - withdraw) * (15.0 / len(SEEDS))
            print(f"Seed {seed} verified, maximum hold discrepancy {error:.3g} standardized", flush=True)
    assert np.isfinite(mean).all() and np.any(mean != 0)
    with output.open("xb") as f:
        np.savez(f, b=mean)
    with np.load(output) as saved:
        assert saved.files == ["b"] and np.array_equal(saved["b"], mean)
    print("Verified private GRU contrast, shape (23060, 8), mmHg", flush=True)


if __name__ == "__main__":
    main()
