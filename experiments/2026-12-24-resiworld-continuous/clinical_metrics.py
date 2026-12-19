"""Evaluate the six locked clinical models against the archived comparators.

Run with python -B clinical_metrics.py in the linked evaluation workspace.
The primary task is forecasting observed MAP at 2-4 hours from minute 60
with fixed dosing inputs after the first hour. The record task is retrospective.
The common_H diagnostic substitutes each model's recorded-minus-held increment
on a shared maintenance forecast. It does not estimate treatment effects.

Positive gain = reference MAE minus model MAE (mmHg). Uncertainty is conditional
on the fitted models. Per-seed pairs are available only for aligned seed archives.
Hospital summaries use equal weights for patients within each hospital. A win
count is withheld if it or its nonzero complement is smaller than ten.
"""
import csv
import os
from pathlib import Path
import sys

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'resiworld_real_persistence_20261223'))
import numpy as np
from score import B, J, L, SEEDS, Sampler, err, load

ARMS = 'ABCDEF'
LEGACY = {'H':'H', 'Routine':'C', 'rw':'rw', 'SS':'SS', 'DD':'DD',
          'FF':'FF', 'SC':'SC', 'GRU':'gru', 'EHR':'ehr'}


def candidates(site, mask):
    """Each key contains three aligned seed forecasts or one archived ensemble."""
    mimic = site == 'mimic'
    index = np.flatnonzero(mask) + (44215 if mimic else 0)
    sl = slice(0, 8956) if mimic else slice(8956, None)
    hold, record = {}, {}
    for arm in ARMS:
        values = []
        for seed in SEEDS:
            with np.load(HERE/'private'/f'pred_{seed}_{arm}.npz') as f:
                assert f['iix'].shape == (15697,)
                np.testing.assert_array_equal(f['iix'][sl], index)
                assert f['hold'].shape == f['record'].shape == (15697, 5)
                values.append([f[key][sl].astype(float) for key in ('hold', 'record')])
        hold[arm], record[arm] = np.stack(values, axis=1)
    return hold, record


def cohort(site):
    pid, cluster, y, g, raw, ens = load(site)
    mimic = site == 'mimic'
    sl = slice(0, 8956) if mimic else slice(8956, None)
    with np.load(B/('reserved.npz' if mimic else 'eicu.npz')) as z:
        mask = z['mask']
        a = z['a'][mask]
    if mimic:
        with np.load(L/'timecheck.npz') as f:
            np.testing.assert_allclose(a[:, :2], f['a60'][-len(mask):][mask], atol=1e-5)
    hold, record = candidates(site, mask)
    for name, key in LEGACY.items():
        hold[name] = raw[key] if key in raw else ens[key][None].astype(float)
    orig = []
    for seed in SEEDS:
        with np.load(J/f'out_{seed}.npz') as f:
            orig.append(f['record'][sl].astype(float))
    record['rw'] = np.stack(orig)
    record['H'] = hold['H'] + (record['rw'] - hold['rw'])
    with np.load(B/f'{site}_record_old.npz') as f:
        test = f['part'] == 2
        np.testing.assert_allclose(record['rw'].mean(0), 15*f['rw'][test][mask], atol=.002)
        for name in ('GRU', 'EHR'):
            record[name] = 15*f[name.lower()][test][mask][None].astype(float)
    for k, v in list(hold.items()) + list(record.items()):
        assert v.shape == (1 if k in ('GRU','EHR') else len(SEEDS), len(pid), 5)
        assert np.isfinite(v).all(), k
    assert np.isfinite(y).any(axis=1).all()
    # The raw model's increment is identical to the original H increment.
    # Do not count them twice. Archived comparator ensembles have no individual seeds.
    fixed = {}
    for k in record:
        if k == 'rw':
            continue
        base = hold['H'] if len(hold[k]) > 1 else hold['H'].mean(0, keepdims=True)
        fixed[k] = base + (record[k] - hold[k])
    np.testing.assert_allclose(fixed['H'], record['H'], atol=1.e-9)
    change = (np.abs(a[:, 2:] - a[:, 1:2]) > 1.e-5).any(axis=1)
    groups = {'all':np.ones(len(pid), bool), 'high':g['main'] == 1,
              'NE_only':change[:, 0] & ~change[:, 1]}
    return pid, cluster, y, groups, {'hold':hold, 'record':record, 'common_H':fixed}


class Pool:
    """The same 5,000 paired cluster draws for all models in a cohort."""
    def __init__(self, sampler, mask):
        self.mask = mask
        self.info = sampler.info(mask)
        assert min(self.info.values()) >= 10
        _, inv, count = np.unique(sampler.pid[mask], return_inverse=True, return_counts=True)
        self.weights = 1./count[inv]
        keys, self.idx = np.unique(sampler.idx[mask], return_inverse=True)
        self.denom = np.bincount(self.idx, weights=self.weights)
        self.mult = sampler.mult if len(keys) == len(sampler.keys) else sampler.mult[:, keys]
        self.boot_denom = self.mult @ self.denom
        assert (self.boot_denom > 0).all()
        np.testing.assert_allclose(self.denom.sum(), self.info['patients'])

    def mean(self, x):
        return np.average(x[self.mask], axis=0, weights=self.weights)

    def reduce(self, losses):
        # Inputs are events by models. Only aggregate summaries leave memory.
        num = np.stack([np.bincount(self.idx, weights=self.weights * v)
                        for v in losses[self.mask].T], axis=1)
        avg = num.sum(axis=0)/self.denom.sum()
        boot = (self.mult @ num)/self.boot_denom[:, None]
        loo = (num.sum(axis=0)-num)/(self.denom.sum()-self.denom[:, None])
        by_cluster = num/self.denom[:, None]
        return avg, boot, loo, by_cluster


def comparisons(keys):
    # Compare all six with each available old control, plus all unordered arm pairs.
    for model in ARMS:
        for ref in keys:
            if ref not in ARMS or ref < model:
                yield ref, model


def bounds(v):
    return tuple(np.quantile(v, [.025, .975]))


def evaluate(site, outputs):
    mae, paired, hospitals = outputs
    pid, cluster, y, groups, batches = cohort(site)
    sampler = Sampler(pid, cluster)
    external = site == 'eicu'
    for name, mask in groups.items():
        pool = Pool(sampler, mask)
        for task, batch in batches.items():
            if name == 'NE_only' and task != 'common_H':
                continue
            info = dict(site=site, task=task, group=name, **pool.info)
            keys = list(batch)
            means = {k:v.mean(axis=0) for k,v in batch.items()}
            losses = np.column_stack([err(means[k], y) for k in keys])
            avg, boot, loo, by = pool.reduce(losses)
            seed_mae = {}
            for i, k in enumerate(keys):
                if len(batch[k]) == len(SEEDS):
                    seed_mae[k] = pool.mean(err(batch[k], y).T)
                lo, hi = bounds(boot[:, i])
                mae.append(dict(**info, model=k, mae=avg[i], lower=lo, upper=hi,
                                hospital_mae=by[:, i].mean() if external else '',
                                **{f's{s}':seed_mae[k][j] if k in seed_mae else ''
                                   for j,s in enumerate(SEEDS)}))
            for ref, model in comparisons(keys):
                i, j = keys.index(ref), keys.index(model)
                gain = avg[i]-avg[j]
                lo, hi = bounds(boot[:, i]-boot[:, j])
                gap = pool.mean(err(means[ref]-means[model], np.where(np.isfinite(y), 0., np.nan)))
                assert abs(gain) <= gap + 1.e-7
                seed_diff = seed_mae[ref]-seed_mae[model] if ref in seed_mae else ['']*len(SEEDS)
                detail = dict(**info, reference=ref, model=model)
                paired.append(dict(**detail, ref_mae=avg[i], model_mae=avg[j], gain=gain,
                                   lower=lo, upper=hi, prediction_gap=gap,
                                   **{f's{s}':v for s,v in zip(SEEDS, seed_diff)}))
                if external:
                    diff = by[:,i]-by[:,j]
                    omit = loo[:,i]-loo[:,j]
                    wins = int((diff > 1.e-10).sum())
                    if 0 < wins < 10 or 0 < len(diff)-wins < 10:
                        wins = ''
                    # Equal-hospital bootstrap resamples the active hospitals.
                    hlo, hhi = bounds((pool.mult @ diff)/pool.mult.sum(axis=1))
                    hospitals.append(dict(**detail, hospital_gain=diff.mean(),
                                           hospital_lower=hlo, hospital_upper=hhi,
                                           hospitals_won=wins, patient_gain=gain,
                                           loo_min=omit.min(), loo_max=omit.max()))
    print(site, 'checked', len(pid), 'events,', len(sampler.keys), 'resampling clusters')


def main():
    outputs = [[], [], []]
    for site in ('mimic','eicu'):
        evaluate(site, outputs)
    folder = HERE/'results'
    folder.mkdir(exist_ok=True)
    for key, rows in zip(['mae','pairs','sites'], outputs):
        with (folder/f'clinical_{key}.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            for row in rows:
                writer.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v
                                 for k,v in row.items()})


if __name__ == '__main__':
    main()
