"""Reproduce the clinical panel and test whether replay is useful where evidence is stronger."""
from pathlib import Path
import argparse
import csv
import json
import os

os.umask(0o077)
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

ap = argparse.ArgumentParser()
for path in ('private', 'evidence', 'events', 'frozen', 'registry', 'output'):
    ap.add_argument('--' + path, type=Path, required=True)
ap.add_argument('--verify-only', action='store_true', help='Check the archived results only')
args = ap.parse_args()
seeds = (1203, 1204, 1205)
out = args.output
out.mkdir(exist_ok=True, parents=True)


def save(name, rows):
    if rows:
        with (out / name).open('w', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def check(condition, message):
    if not condition:
        raise ValueError(message)


# Array labels are local to each partition. Cross-partition validation uses
# the prior registry audit with original patient identifiers on the server.
check(int(json.loads(args.registry.read_text())['registry_development_reserved_subject_overlap']) == 0,
      'Development and reserved subjects overlap')
with np.load(args.frozen / 'sample.npz') as f:
    pid, y, ok, dose, typ = (f[k] for k in ['p', 'y', 'sel', 'dose', 'typ'])
y = y.astype('d')
observed = np.isfinite(y[:, 3:])
with np.load(args.events / 'events.npz') as f:
    part = f['part']
    train, held = part == 0, part == 2
    check(np.bincount(part).tolist() == [43433, 782, 23060], 'Panel counts changed')
    subjects = f['pid']
    check(not np.intersect1d(subjects[train], subjects[part == 1]).size, 'Fit/selection overlap')
    check(np.array_equal(subjects[held], pid), 'Row order changed')
    check(np.array_equal(f['y'][held], y, equal_nan=True), 'Targets changed')
    current = f['x'][held, -1, :]
    check(np.array_equal(current[:, 1], dose), 'Dose mismatch')
    check(np.array_equal((current[:, 8] == 0) & observed.any(1), ok), 'Eligibility changed')
check(np.unique(pid[ok]).size == 1707 and ok.sum() == 22789, 'Wrong clinical panel')
check(np.bincount(typ[ok].astype(int)).tolist() == [9507, 11282, 2000], 'Wrong action mix')
with np.load(args.evidence / 'evidence.npz') as f:
    count, amp, power, ll = (f[k].astype('d') for k in ['n', 'amp', 'power', 'full'])
    n = count[held]
check(((n > 0) & ok).sum() == 16965, 'Usable history counts changed')
groups = dict(all=ok, increased=typ == 0, reduced=typ == 1, stopped=typ == 2,
              none=n == 0, any_event=n > 0, multiple=n >= 2,
              large=(n > 0) & (amp[held] >= .5 - 1e-6))
cuts, signals = [], {}


def stratify(name, score):
    check(score.shape == part.shape and np.isfinite(score).all(), 'Invalid evidence score')
    active = train & (count > 0)
    q = np.quantile(score[active], [.25, .5, .75])
    cuts.append(dict(signal=name, q25=q[0], q50=q[1], q75=q[2], origins=int(active.sum())))
    bucket = np.digitize(score[held], q)
    for i in range(4):
        groups[name + '_q' + str(i + 1)] = (n > 0) & (bucket == i)
    signals[name] = score[held]


def get(files, key):
    values = []
    for f in files:
        arr = f[key]
        if arr.shape[0] == len(part):
            arr = arr[held]
        check(arr.shape[0] == len(pid) and np.isfinite(arr).all(), 'Invalid prediction ' + key)
        values.append(arr)
    return np.stack(values).astype('d')


def horizons(v):
    return np.where(observed, v[..., 3:], 0.).sum(-1) / np.maximum(1, observed.sum(1))


def errors(mu):
    check(mu.shape == (3, len(pid), 8) and np.isfinite(mu).all(), 'Bad point predictions')
    # Average the point predictions first. Individual models are scored separately.
    forecasts = np.concatenate([mu.mean(0, keepdims=True), mu], 0)
    return horizons(np.abs(forecasts - y) * 15.)


def mixture(mu, w):
    return (mu * w[..., None]).sum(2)


def posterior(prior, log_increment):
    raw = np.log(prior.clip(1e-35)) + log_increment
    z = np.exp(raw - raw.max(2, keepdims=True))
    return z / z.sum(2, keepdims=True)


def paths(name, mu, w, prior, d, *, controls=True):
    check(mu.shape == d.shape == (3, len(pid), 4, 8), 'Bad trajectory shape')
    for weight in (w, prior):
        check(weight.shape == (3, len(pid), 4) and weight.min() >= 0 and
              np.max(np.abs(weight.sum(2) - 1)) < 2e-5, 'Bad probabilities ' + name)
    post, pre = mixture(mu, w), mixture(mu, prior)
    err[name] = errors(post)
    lower, upper = mu.min(2), mu.max(2)
    lo, hi = lower.mean(0), upper.mean(0)
    if controls:
        err[name + '_prior'] = errors(pre)
        err[name + '_equal'] = errors(mu.mean(2))
        # Infeasible lower bound using future MAP and per-horizon weights.
        oracle = horizons(np.abs(y - np.clip(y, lo, hi)) * 15.)
        check(np.max(oracle[ok] - err[name][0, ok]) < 2e-4, 'Oracle bound violated')
        err[name + '_oracle'] = np.broadcast_to(oracle, err[name].shape)

    def path_sd(z):
        center = mixture(z, w)
        return np.sqrt(mixture((z - center[:, :, None])**2, w).mean(0)) * 15.

    tv = np.abs(w - prior).sum(2) / 2.
    move = np.abs((post - pre).mean(0)) * 15.
    # Add the exact finite-precision residual for non-unit sums of float32 weights.
    rounding = np.abs((upper + lower) * .5 * (w - prior).sum(2)[..., None])
    bound = ((upper - lower) * tv[..., None] + rounding).mean(0) * 15.
    check(np.max(move - bound) < 1e-7, 'TV envelope violated')
    change = horizons(move)
    gain = errors(pre)[0] - err[name][0]
    check(np.max(np.abs(gain) - change) < 1e-7, 'MAE shift envelope violated')
    b = path_sd(d)
    diag[name] = dict(span=horizons(hi - lo) * 15., within_span=horizons((lo <= y) & (y <= hi)),
                      path_sd=horizons(path_sd(mu)), tv=tv.mean(0), tv_span_bound=horizons(bound),
                      mean_abs_shift=change, shift_over_0_1=horizons(move > .1),
                      shift_over_1=horizons(move > 1.), plan_sd_30m=b[:, 0], plan_sd_2h=b[:, 3],
                      plan_sd_4h=b[:, 7], plan_abs_4h=np.abs(mixture(d, w).mean(0)[:, 7]) * 15.,
                      plan_shift_4h=np.abs((mixture(d, w) - mixture(d, prior)).mean(0)[:, 7]) * 15.,
                      effective_paths=np.exp(-(w * np.log(w.clip(1e-35))).sum(2)).mean(0),
                      prior_minus_model=gain)


stratify('power', power)
frozen = [np.load(args.frozen / f'seed{s}.npz') for s in seeds]
archive = [np.load(args.evidence / f'pred{s}.npz') for s in seeds]
err = {k: errors(get(frozen, k)) for k in ('base', 'gru', 'ehr')}
diag = {}
paths('original', get(frozen, 'path_fact'), get(frozen, 'original'), get(frozen, 'prior'),
      get(frozen, 'path_maintain') - get(frozen, 'path_stop'))
for arm in ('full', 'fixed'):
    mu, w, prior, d = (get(archive, arm + '_' + k) for k in ('mu', 'w', 'prior', 'b'))
    expected = prior if arm == 'fixed' else posterior(prior, ll[held])
    check(np.max(np.abs(w - expected)) < 2e-5, 'Archived replay does not match evidence')
    paths('prev_' + arm, mu, w, prior, d, controls=arm == 'full')
pairs = [('prev_full', 'prev_fixed'), ('prev_full', 'prev_full_prior')]
benefit = [('prev_full', 'prev_full_prior')]

if not args.verify_only:
    new = [np.load(args.private / f'pred{s}.npz') for s in seeds]

    def history_score(key):
        v = np.stack([f[key].astype('d') for f in new])
        check(v.shape == (3, len(part)) and np.isfinite(v).all(), 'Invalid score ' + key)
        if key == 'gate':
            check(v.min() >= -1e-6 and v.max() <= 1 + 1e-6, 'Invalid gate')
        stratify(key, v.mean(0))

    history_score('strength')
    history_score('gate')
    mu, prior, d = (get(new, k) for k in ('mu', 'prior', 'b'))
    for value, key in [(prior, 'full_prior'), (d, 'full_b'), (get(new, 'always'), 'full_w')]:
        check(np.max(np.abs(value - get(archive, key))) < 2e-5, 'Head mismatch ' + key)
    shift = mu - get(archive, 'full_mu')
    check(np.max(np.ptp(shift, axis=2)) < 2e-5, 'Correction must be shared by all paths')
    paths('prior', mu, prior, prior, d, controls=False)
    err['equal'] = errors(mu.mean(2))
    lower, upper = mu.min(2).mean(0), mu.max(2).mean(0)
    oracle = horizons(15. * np.abs(y - np.clip(y, lower, upper)))
    err['oracle'] = np.broadcast_to(oracle, err['prior'].shape)
    for arm in ('always', 'physical', 'adaptive'):
        paths(arm, mu, get(new, arm), prior, d, controls=False)
        check(np.max(oracle[ok] - err[arm][0, ok]) < 2e-4, 'Oracle bound violated')
    for arm in ('adaptive', 'always', 'prior', 'physical'):
        for ref in ('original', 'base', 'gru', 'ehr', 'prev_full', 'prev_fixed'):
            pairs.append((arm, ref))
    pairs.extend([('prior', 'prev_full_prior'), ('adaptive', 'prev_full_prior'),
                  ('adaptive', 'prior'), ('adaptive', 'always'), ('adaptive', 'physical'),
                  ('adaptive', 'equal'), ('adaptive', 'oracle'), ('always', 'prior'),
                  ('physical', 'prior'), ('always', 'physical'), ('prior', 'equal')])
    # Test whether stronger evidence identifies origins where forced replay
    # improves factual accuracy even without selection by the adaptive gate.
    benefit.extend([('always', 'prior'), ('adaptive', 'prior'), ('adaptive', 'always'),
                    ('physical', 'prior'), ('adaptive', 'prev_fixed')])

pairs.extend([('prev_full', 'original'), ('prev_fixed', 'original'), ('original', 'gru'),
              ('original', 'ehr')])
save('training_cuts.csv', cuts)


def boot(size, seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        yield rng.multinomial(size, np.full(size, 1. / size), size=250)


def by_subject(v, mask, inv, num):
    return np.bincount(inv, weights=v[mask]) / num


def per_seed(x, hide=False):
    return {f'seed{s}': ('' if hide else value.mean()) for s, value in zip(seeds, x[1:])}


def group_metrics():
    rows, diagnostics, paired = [], [], []
    for seq, (name, mask) in enumerate(groups.items()):
        sel = ok & mask
        subjects, inv, num = np.unique(pid[sel], return_inverse=True, return_counts=True)
        size = len(subjects)
        if size < 20:
            continue
        meta = dict(group=name, stay_groups=size, origins=int(sel.sum()))

        def agg(v):
            return by_subject(v, sel, inv, num)

        pt = {model: np.stack([agg(v) for v in m]) for model, m in err.items()}
        for model, m in pt.items():
            rows.append(dict(**meta, model=model, mae=m[0].mean(),
                             **per_seed(m, model.endswith('oracle'))))
        for model, metrics in diag.items():
            t = {k: agg(v).mean() for k, v in metrics.items()}
            shift = t['mean_abs_shift']
            t['gain_over_shift'] = t['prior_minus_model'] / shift if shift > 1e-5 else ''
            diagnostics.append(dict(**meta, model=model, **t))
        diff = np.stack([pt[a] - pt[b] for a, b in pairs], axis=2)
        draws = np.vstack([z @ diff[0] / size for z in boot(size, 181220 + seq)])
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        for j, (a, b) in enumerate(pairs):
            delta = diff[:, :, j]
            paired.append(dict(**meta, model=a, ref=b, delta=delta[0].mean(), lo=lo[j], hi=hi[j],
                               **per_seed(delta, b.endswith('oracle'))))
    archive_mae = {'base': 8.066656558845564, 'gru': 8.098395468059273, 'ehr': 8.163820963333427,
                   'original': 8.061802165001964, 'prev_full': 8.05546360522891,
                   'prev_fixed': 8.053039049197888, 'prev_full_prior': 8.05350672095491}
    actual = {r['model']: r['mae'] for r in rows if r['group'] == 'all'}
    for model, value in archive_mae.items():
        check(abs(actual[model] - value) < 1e-9, 'Archived score mismatch ' + model)
    for model, value in actual.items():
        print(model, round(value, 8), flush=True)
    save('metrics.csv', rows)
    save('paths.csv', diagnostics)
    save('paired.csv', paired)


def high_low():
    """Bootstrap all three seeds jointly using the same patients in both strata."""
    rows = []
    subjects = np.unique(pid[ok])
    index = np.searchsorted(subjects, pid)
    for name in signals:
        masks = [ok & groups[name + '_q' + i] for i in ['4', '1']]
        nums = [np.bincount(index[mask], minlength=len(subjects)) for mask in masks]
        for shared in (False, True):
            keep = (np.minimum(*nums) if shared else np.maximum(*nums)) > 0
            size = int(keep.sum())
            sizes = [int(np.count_nonzero(num[keep])) for num in nums]
            if min(sizes) < 20:
                continue
            valid = np.stack([num[keep] > 0 for num in nums], 1)
            vals = []
            for a, b in benefit:
                delta = err[a][0] - err[b][0]
                for mask, num in zip(masks, nums):
                    sums = np.bincount(index[mask], weights=delta[mask], minlength=len(subjects))
                    vals.append(sums[keep] / np.maximum(num[keep], 1))
            data = np.column_stack([valid] + vals)

            def effect(z):
                groups_n = np.maximum(z[..., :2], 1.)
                return z[..., 2::2] / groups_n[..., 0:1] - z[..., 3::2] / groups_n[..., 1:2]

            estimate = effect(data.sum(0))
            draws = np.vstack([effect(z @ data) for z in boot(size, 181230)])
            lo, hi = np.quantile(draws, [.025, .975], axis=0)
            for j, (model, ref) in enumerate(benefit):
                rows.append(dict(signal=name, only_shared=int(shared), stay_groups=size,
                                 q4_stays=sizes[0], q1_stays=sizes[1], model=model, ref=ref,
                                 delta_q4_minus_q1=estimate[j], lo=lo[j], hi=hi[j]))
    save('heterogeneity.csv', rows)


def utility():
    """Discrimination of forced-replay gains per patient without conditioning on gate."""
    rows = []
    sel = ok & (n > 0)
    _, inv, num = np.unique(pid[sel], return_inverse=True, return_counts=True)

    def agg(v):
        return by_subject(v, sel, inv, num)

    # The criterion includes all eligible histories of one patient, including
    # negligible effects. A separate sensitivity check excludes tiny changes.
    for model, ref in [('always', 'prior'), ('physical', 'prior'), ('adaptive', 'prior')]:
        gain = agg(err[ref][0] - err[model][0])
        for tol in (1e-5, .01):
            keep = np.abs(gain) > tol
            size = int(keep.sum())
            pos = (gain[keep] > 0)
            random_seed = 181246
            if min(pos.sum(), size - pos.sum()) < 20:
                continue
            for signal, score in signals.items():
                x = agg(score)[keep]
                order = np.argsort(x, kind='stable')
                starts = np.flatnonzero(np.r_[True, np.diff(x[order]) != 0.])
                y_pos = pos[order]

                def auc(mult):
                    # Rank with half credit for ties. Bootstrap the clusters
                    # before sorting to align all scores in a common resample.
                    w = mult[:, order].astype('d')
                    pos_mass = np.add.reduceat(w * y_pos, starts, axis=1)
                    neg_mass = np.add.reduceat(w * ~y_pos, starts, axis=1)
                    wins = (pos_mass * (np.cumsum(neg_mass, axis=1) - .5 * neg_mass)).sum(1)
                    return wins / (pos_mass.sum(1) * neg_mass.sum(1))

                theta = auc(np.ones((1, size)))[0]
                samples = np.concatenate([auc(z) for z in boot(size, random_seed)])
                lo, hi = np.quantile(samples, [.025, .975])
                rows.append(dict(signal=signal, model=model, ref=ref, min_abs_gain=tol,
                                 all_with_history=len(num), stay_groups=size, improved=int(pos.sum()),
                                 worse=int(size - pos.sum()), mean_gain=gain[keep].mean(), auc=theta,
                                 lo=lo, hi=hi))
    save('benefit_rank.csv', rows)


group_metrics()
high_low()
if not args.verify_only:
    utility()
print('Clinical checks passed', flush=True)
