"""Evaluate the frozen forecasts locally. Never write patient or site identifiers to reports."""
import os
import hashlib
import csv
import json
from pathlib import Path

os.environ.update(MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
os.umask(0o077)
import numpy as np

H = Path(__file__).resolve().parent
P = H / "PRIVATE"
OLD = H.parents[1] / "resiworld_review6_20261217/eicu"
B = 5000
SEED = 181223


def save(name, rows):
    with (H / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reduce_rows(idx, n, values):
    return np.column_stack([np.bincount(idx, weights=col) / n for col in values.T])


def interval(patient, site):
    """Cluster resampling retains every patient in a sampled site, with multiplicity."""
    _, s, count = np.unique(site, return_inverse=True, return_counts=True)
    avg = reduce_rows(s, count, patient)
    n, m = len(patient), len(count)
    assert m > 1 and n >= m
    rng = np.random.default_rng(SEED)
    def ci(draws):
        return np.quantile(draws, [.025, .975], axis=0)
    sw = rng.multinomial(m, np.full(m, 1/m), size=B)
    cluster = ci(((sw * count) @ avg) / (sw @ count)[:, None])
    macro = ci(sw @ avg / m)
    person = ci(rng.multinomial(n, np.full(n, 1/n), size=B) @ patient / n)
    loo = (patient.sum(0) - avg * count[:, None]) / (n-count[:, None])
    return [dict(estimate=v, site_lo=cluster[0, j], site_hi=cluster[1, j],
                 patient_lo=person[0, j], patient_hi=person[1, j],
                 equal_site=avg[:, j].mean(), equal_site_lo=macro[0, j], equal_site_hi=macro[1, j],
                 leave_one_site_min=loo[:, j].min(), leave_one_site_max=loo[:, j].max())
            for j, v in enumerate(patient.mean(0))]


def load():
    data = dict(np.load(OLD / "PRIVATE/external.npz"))
    with np.load(P / "inputs.npz") as f:
        assert np.array_equal(data["sx"], f["x"]) and np.array_equal(data["sa"], f["a"])
    n = len(data["sp"])
    assert n == 6877 and np.load(OLD / "PRIVATE/splits.npy")[0] == n
    with np.load(OLD / "PRIVATE/inputs.npz") as f:
        assert np.array_equal(f["x"][:n], data["sx"]) and np.array_equal(f["a"][:n], data["sa"])
    pred = {}
    with np.load(P / "output.npz") as f:
        assert f["digest"].item() == hashlib.sha256((P / "inputs.npz").read_bytes()).hexdigest()
        for model in ("full", "prior", "fixed"):
            for plan in ("recorded", "new", "hold"):
                key = model + "_" + plan
                pred[key] = f[key].astype(float)*15+75
        span = f["path_span"].astype(float)*15
        mimic_error = f["mimic_error"].item()
    with np.load(OLD / "PRIVATE/out.npz") as f:
        for name, model in [("M2", "original"), ("EHR", "EHR"), ("GRU", "GRU")]:
            z = f[name][:, :n].astype(float)
            pred[model + "_recorded"] = z*15+75
            if name != "GRU":
                co = f["co_" + name]
                pred[model + "_mimic_calibrated"] = (z*(1+co[:, 1]) + co[:, 0])*15+75
    assert all(np.isfinite(z).all() and z.shape in [(3, n, 8), (3, n, 5)] for z in pred.values())
    return data, pred, span, mimic_error


def main():
    data, pred, span, mimic_error = load()
    pid, site = data["sp"], data["s_site"]
    target = data["sy"][:, :, 1].astype(float)*15+75
    replay_n = np.load(P / "counts.npy")
    assert np.isfinite(target[:, 3:]).any(1).all()
    masks = dict(fresh_all10=data["unseen_all"], fresh_map17=data["unseen_map"],
                 new_patient=data["archive"] == "new", all=pid > 0,
                 earlier_patients=data["archive"] != "new",
                 new_patients_known_map_sites=(data["archive"] == "new") & ~data["unseen_map"])
    assert masks["fresh_all10"].sum() == 193
    ref = json.loads((OLD / "results.json").read_text())["groups"]
    metrics, diffs, diag = [], [], []
    for group, mask in masks.items():
        for window in ("late", "early"):
            early = window == "early"
            t = slice(0, 2) if early else slice(3, 8)
            valid = mask & np.isfinite(target[:, t]).any(1)
            y = target[valid, t]
            ids, first, idx, counts = np.unique(pid[valid], return_index=True, return_inverse=True, return_counts=True)
            hosp = site[valid][first]
            assert np.array_equal(hosp[idx], site[valid])
            k = np.unique(hosp).size
            meta = dict(group=group, window=window, hospitals=k, patients=len(ids),
                        events=int(valid.sum()), observed_slots=int(np.isfinite(y).sum()))
            def agg(z):
                return reduce_rows(idx, counts, z)
            def reduce(z):
                return np.nanmean(np.where(np.isfinite(y), z, np.nan), axis=-1)
            active = {name: (z[:, valid, t] if z.shape[2] == 8 else z[:, valid])
                      for name, z in pred.items() if z.shape[2] == 8 or not early}
            errors = {}
            for name, z in active.items():
                combo = np.concatenate([z.mean(0, keepdims=True), z])
                errors[name] = agg(reduce(abs(combo-y)).T)
            if not early:
                prior = ref[group]
                assert (len(ids), k, valid.sum()) == (prior["n"], prior["hospitals"], prior["events"])
                for name, old in [("original_mimic_calibrated", "ResiWorld"),
                                  ("EHR_mimic_calibrated", "EHR-WM"), ("GRU_recorded", "GRU")]:
                    assert abs(errors[name][:, 0].mean()-prior["MAE"][old]) < 1.e-5
            refs = [(f"full_{plan}", f"{model}_{plan}") for model in ("prior", "fixed")
                    for plan in ("new", "hold", "recorded")]
            refs += [("full_new", "full_hold"), ("full_new", "full_recorded"),
                     ("full_hold", "full_recorded")]
            if not early:
                refs += [("full_recorded", key) for key in (
                    "GRU_recorded", "EHR_recorded", "original_recorded",
                    "EHR_mimic_calibrated", "original_mimic_calibrated")]
            items = [*errors.values(), *(errors[a]-errors[b] for a, b in refs)]
            stats = interval(np.column_stack([m[:, 0] for m in items]), hosp)
            for i, z in enumerate(items):
                seed_mae = {f"seed{s}": v for s, v in zip((1203, 1204, 1205), z.mean(0)[1:])}
                if i < len(errors):
                    metrics.append(dict(**meta, model=list(errors)[i], **stats[i], **seed_mae))
                else:
                    a, b = refs[i-len(errors)]
                    diffs.append(dict(**meta, model=a, ref=b, **stats[i], **seed_mae))
            def shift(a, b):
                return reduce(abs(active[a].mean(0)-active[b].mean(0)))
            summary = agg(np.column_stack([
                reduce(span.mean(0)[valid, t]), shift("full_recorded", "prior_recorded"),
                shift("full_new", "full_hold"), shift("full_new", "full_recorded")])).mean(0)
            diag.append(dict(**meta, eligible_events=int(mask.sum()), events_with_history=int((replay_n[valid]>0).sum()),
                             selected_pairs=int(replay_n[valid].sum()), path_span=summary[0],
                             replay_abs_shift=summary[1], new_hold_abs_shift=summary[2],
                             new_recorded_abs_shift=summary[3]))
            if not early:
                print(group, k, len(ids), int(valid.sum()), "full", round(errors["full_recorded"][:, 0].mean(), 6))
                for r in diffs:
                    if (r["group"] == group and r["window"] == window
                            and r["model"] == "full_recorded" and r["ref"] in ("GRU_recorded", "EHR_recorded", "prior_recorded")):
                        print("  minus", r["ref"], *(round(float(r[k]), 6) for k in ("estimate", "site_lo", "site_hi")))
    save("mae.csv", metrics)
    save("paired.csv", diffs)
    save("diagnostics.csv", diag)
    check = dict(seeds=[1203,1204,1205], draws=B, seed=SEED, patients=len(np.unique(pid)),
                 hospitals=len(np.unique(site)), origins=len(pid), nonempty_history=int((replay_n>0).sum()),
                 selected_pairs=int(replay_n.sum()), mimic_replay_max_abs_difference=mimic_error,
                 checked="original patient, site, signal, dose, target and comparator alignment")
    (H / "checks.json").write_text(json.dumps(check, indent=2)+"\n")


if __name__ == "__main__":
    main()
