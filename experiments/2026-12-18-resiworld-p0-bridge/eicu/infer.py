"""Single-thread frozen inference on unlabeled, de-identified model inputs."""
import os
import sys
import json
import hashlib
from pathlib import Path

os.umask(0o077)
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
import torch
from prepare import replay

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
F = B / "resiworld_evidence_20261218"
REV = B / "csd_full_revision_20261205"
P = HERE / "PRIVATE"
sys.path[:0] = [str(HERE.parent / "clinical"), str(REV)]
from net import Paths
import clinical
train = clinical.load_train(F)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.mha.set_fastpath_enabled(False)


def check_score(fit):
    # Independently verify frozen scoring against the pre-existing MIMIC holdout.
    source = F / "private/raw.npz"
    if not source.is_file():
        return None
    with np.load(source) as archive:
        mp, dp = archive["mp"][-23061:], archive["dp"][-23061:]
        mt, dt = archive["mt"][mp[0]:], archive["dt"][dp[0]:]
        score, n = replay(mt, dt, mp-mp[0], dp-dp[0], fit)
    with np.load(F / "private/evidence.npz") as ref:
        assert np.array_equal(n, ref["n"][-23060:])
        diff = abs(score-ref["full"][-23060:]).max()
        assert diff < 1.e-6
    print("Frozen MIMIC score verified", len(n), "max error", float(diff), flush=True)
    return float(diff)


@torch.inference_mode()
def main():
    fit = json.loads((F / "evidence_summary.json").read_text())
    diff = check_score(fit)
    with np.load(P / "inputs.npz") as data:
        x, a, ll, new = (data[k] for k in ("x", "a", "ll", "new"))
    assert x.shape == (6877, 48, 34) and a.shape == (6877, 8, 2)
    assert all(np.isfinite(z).all() for z in (x, a, ll, new))
    reduced = x[:, :, [1, 9, 10, 11, 12, 17, 18, 19, 33]]
    plans = clinical.schedules(reduced, a, new)
    result = {}
    for seed in clinical.SEEDS:
        model = Paths()
        ck = torch.load(REV / f"f3_s{seed}/path.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck)
        encoder = model.m1.eval()
        states = []
        for start in range(0, len(x), 128):
            history = torch.as_tensor(x[start:start+128], dtype=torch.float32)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                h = encoder.states(history)[:, [-5, -1]].float()
            states.append(encoder.head(h).numpy())
        pred, details = clinical.forecast(train, F / "private", seed, reduced, np.concatenate(states),
                                          plans, ll, fit["log_dose_gain"], fixed=True)
        mu, weights = details["full_mu"], details["full_w"]
        assert np.isfinite(weights).all() and np.allclose(weights.sum(1), 1, atol=1.e-6)
        pred["path_span"] = np.ptp(mu, axis=1)
        for key, v in pred.items():
            if key.endswith(("_recorded", "_new", "_hold")) or key == "path_span":
                result.setdefault(key, []).append(v)
        print("Complete seed", seed, flush=True)
    fingerprint = hashlib.sha256((P / "inputs.npz").read_bytes()).hexdigest()
    np.savez_compressed(P / "output.tmp.npz", **{k: np.stack(v).astype("f") for k, v in result.items()},
                        digest=fingerprint, mimic_error=diff if diff is not None else -1)
    (P / "output.tmp.npz").replace(P / "output.npz")
    print("Done", flush=True)


if __name__ == "__main__":
    main()
