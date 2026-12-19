"""ResiWorld clinical readout after the shared first hour, in mmHg.

    from inference import predict
    from final_model import with_final
    out = with_final(predict(state, base, data, difference), base, old_plan)
    clinical = out["final_plan"]
    analytical_control = out["H_plan"]

base and old_plan are the frozen original post-update forecasts for maintenance
and the specified two-channel schedule. Both use the same history, observed
prefix and seed. Supply either absolute pressures or deviations from 75 mmHg,
consistently across arguments. Convert standardized values to mmHg first.
A change to the future schedule must never change the shared maintenance fit.

Run this file in the authorized workspace to verify saved model outputs. Only
aggregate checks are written. The readout itself requires no cohort files.
"""
import csv
import json
from pathlib import Path

import numpy as np


def final_readout(history_hold, original_hold, original_plan):
    """Apply the original schedule increment to the calibrated hold forecast.

    Inputs are floating NumPy arrays or PyTorch tensors. Each hold has shape
    (..., horizons). A plan may have that shape or (..., plans, horizons).
    Native tensor operations retain device, dtype and gradients.
    """
    if history_hold.shape != original_hold.shape or not history_hold.ndim:
        raise ValueError("Hold forecasts must have matching shapes and a horizon axis")
    if original_plan.shape != original_hold.shape:
        shape = original_hold.shape
        if (original_plan.ndim != original_hold.ndim + 1
                or original_plan.shape[:-2] != shape[:-1]
                or original_plan.shape[-1] != shape[-1]):
            raise ValueError("Plans must match the holds except for an optional plan axis")
        history_hold = history_hold[..., None, :]
        original_hold = original_hold[..., None, :]
    return history_hold + (original_plan - original_hold)


def with_final(outputs, original_hold, original_plan):
    """Add final_plan to a copy of inference.predict's outputs, preserving H_plan."""
    return dict(outputs, final_plan=final_readout(outputs["H"], original_hold, original_plan))


def verify():
    """Verify fixed and recorded forecasts against the archived paired evaluation."""
    import torch

    root = Path(__file__).resolve().parent
    previous = root.parent / "resiworld_persistence_p0_20261221" / "private"
    results = root / "results"

    def rows(file):
        with (results / file).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    table = {(r["site"], r["task"], r["model"]): r for r in rows("clinical_mae.csv")
             if r["group"] == "all"}
    seeds = {(r["site"], r["seed"], r["model"]): r for r in rows("clinical_seeds.csv")}
    effects = {(r["site"], r["task"], r["model"]): r for r in rows("clinical_gain.csv")
               if r["group"] == "all" and r["ref"] == "rw"}
    seed_ids = sorted({s for _, s, _ in seeds})
    if not seed_ids:
        raise ValueError("No clinical seed entries")
    sources = []
    for seed in seed_ids:
        with np.load(root / "private" / f"out_{seed}.npz", allow_pickle=False) as f:
            sources.append({k: f[k] for k in ("rw", "record", "H", "contrast", "C")})

    def gap(a, b, tolerance=2e-5):
        max_diff = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        if not np.isfinite(max_diff) or max_diff > tolerance:
            raise ValueError(f"Mismatch exceeds tolerance, max absolute difference {max_diff}")
        return max_diff

    def identity(data):
        hold, planned, level = (data[k] for k in ("rw", "record", "H"))
        combined = np.stack((hold, planned), axis=-2)
        preds = final_readout(level, hold, combined)
        check = with_final({"H": level, "H_plan": level + data["contrast"]}, hold, planned)
        tensor = final_readout(*(torch.from_numpy(x) for x in (level, hold, combined)))
        return {
            "maintenance_max_error": gap(preds[:, 0], level, 0),
            "contrast_max_error": gap(preds[:, 1] - preds[:, 0], planned - hold),
            "torch_numpy_max_error": gap(tensor.numpy(), preds, 0),
            "single_batched_max_error": gap(check["final_plan"], preds[:, 1], 0),
            "analytical_control_max_error": gap(check["H_plan"], level + data["contrast"], 0),
        }, preds

    report = {"unit": "mmHg", "seed_checks": {}, "cohorts": {}}
    by_seed = []
    for seed, data in zip(seed_ids, sources):
        report["seed_checks"][seed], values = identity(data)
        by_seed.append(values)
    mean = {k: np.mean([v[k] for v in sources], axis=0) for k in sources[0]}
    report["ensemble_checks"], forecasts = identity(mean)
    report["ensemble_checks"]["order_max_error"] = gap(np.mean(by_seed, axis=0), forecasts)

    # clinical_score.py concatenated MIMIC-IV first and eICU second.
    offset = 0
    for site, prefix in (("reserved", "mimic"), ("eicu", "eicu")):
        with np.load(previous / f"{site}.npz", allow_pickle=False) as z:
            mask = z["mask"]
            target = z["y"][mask] * 15
            people, indices, counts = np.unique(z["pid"][mask], return_inverse=True,
                                                return_counts=True)
            _, clusters = np.unique(z["cluster"][mask], return_inverse=True)
        w = 1. / counts[indices]
        part = slice(offset, offset + len(target))
        offset += len(target)

        def loss(values):
            return np.nanmean(abs(values - target), axis=1)

        def mae(values):
            return float(np.average(loss(values), weights=w))

        def paired(ref, candidate):
            delta = np.bincount(clusters, weights=w * (loss(ref) - loss(candidate)))
            den = np.bincount(clusters, weights=w)
            size = len(den)
            rng = np.random.default_rng(3366)
            draws = []
            for _ in range(10):
                mult = rng.multinomial(size, np.full(size, 1 / size), size=500).astype(float)
                draws.append((mult @ delta) / (mult @ den))
            lo, hi = np.quantile(np.concatenate(draws), [.025, .975])
            return {"gain": mae(ref) - mae(candidate), "lo": float(lo), "hi": float(hi)}

        summary = {"events": len(target), "patients": len(people), "clusters": int(len(set(clusters))),
                   "per_seed": {}}
        for seed, data, pair in zip(seed_ids, sources, by_seed):
            per = {"hold": mae(pair[part, 0]), "record": mae(pair[part, 1])}
            gap(per["hold"], float(seeds[site, seed, "H"]["mae"]), 1e-6)
            gap(mae(data["rw"][part]), float(seeds[site, seed, "rw"]["mae"]), 1e-6)
            summary["per_seed"][seed] = per

        for col, (task, key, ck, uk) in enumerate((
            ("hold", "H", "C", "rw"),
            ("record", "H_orig_delta", "C_orig_delta", "record"),
        )):
            expected = table[site, task, key]
            if len(target) != int(expected["events"]) or len(people) != int(expected["patients"]):
                raise ValueError("Clinical denominators changed")
            with np.load(previous / f"{prefix}_{task}_old.npz", allow_pickle=False) as old:
                reference = old["rw"][old["part"] == 2][mask] * 15
            gap(reference, mean[uk][part], .001)
            candidate = forecasts[part, col]
            comparison = paired(reference, candidate)
            for field, observed in comparison.items():
                gap(observed, float(effects[site, task, key][field]), 1e-6)
            gap(mae(candidate), float(expected["mae"]), 1e-6)
            basic = final_readout(mean["C"], mean["rw"], mean[uk])[part]
            gap(mae(basic), float(table[site, task, ck]["mae"]), 1e-6)
            summary[task] = dict(model_key=key, mae=mae(candidate), original_mae=mae(reference),
                                 ordinary_correction_mae=mae(basic), **comparison)
        analytical = mean["H"][part] + mean["contrast"][part]
        gap(mae(analytical), float(table[site, "record", "H"]["mae"]), 1e-6)
        summary["record_analytical_contrast_control_mae"] = mae(analytical)
        report["cohorts"][site] = summary
    if offset != len(forecasts):
        raise ValueError("Unmatched predictions at end of output")
    report["status"] = "passed"
    (results / "final_model_check.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified the clinical readout for all seeds and both cohorts.")


if __name__ == "__main__":
    verify()
