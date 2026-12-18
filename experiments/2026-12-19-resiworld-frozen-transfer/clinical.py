"""Frozen conditional MAP forecasts, paired coverage-risk analysis. No model fitting."""
import os, sys, time, csv, importlib.util
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.umask(0o077)
import numpy as np

D = Path(__file__).resolve().parent
R = Path(os.environ.get('RESIWORLD_ROOT', D.parent))
OLD = R / 'resiworld_online_20261218'
OUT = D / 'results'
SEEDS = (1203, 1204, 1205)
NBOOT = 2000
EXT = [k + suffix for k in ('gru', 'ehr') for suffix in ('', '_simple', '_level', '_adapt')]
MAIN = 'rw_online'
MODELS = EXT + ['rw', 'rw_simple', 'rw_level', 'rw_adapt', MAIN, 'same_no_path', 'carry']


def dataset(name):
    # Retain all original timestamp, availability, cohort and digest checks.
    spec = importlib.util.spec_from_file_location('previous_score', OLD / 'score.py')
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    person, group, values, masks, _, _ = old.dataset(name)
    i = np.flatnonzero(masks['primary'])
    y = values[i]
    assert y.shape == (len(i), 5) and np.isfinite(y).any(1).all()
    pid, first, j, n = np.unique(person[i], return_index=True, return_inverse=True, return_counts=True)
    assert np.array_equal(group[i][first][j], group[i])
    clusters, g = np.unique(group[i], return_inverse=True)
    expected = (8956, 1445, 1445) if name == 'mimic' else (6741, 698, 49)
    assert (len(i), len(pid), len(clusters)) == expected
    w = 1. / n[j]
    z = {}
    for s in SEEDS:
        with np.load(OLD / 'private' / f'{name}{s}.npz') as f:
            z[s] = {key: f[key][i].astype('d') for key in MODELS}
    predictions = {k: np.stack([z[s][k] for s in SEEDS]) for k in MODELS}
    assert all(np.isfinite(a).all() and a.shape == (3, len(i), 5) for a in predictions.values())
    return i, y, j, g, w, predictions


def selectors(panel, pred):
    # All five nominal horizons enter each score before looking at follow-up masks.
    def sd(v):
        assert np.min(v) >= -1.e-4
        return np.sqrt(np.maximum(v, 0.)).mean(axis=1)
    n = len(pred[MAIN][0])
    t, b, width = [np.asarray(panel[key], dtype='d') for key in ('total', 'between', 'qwidth')]
    assert t.shape == b.shape == width.shape == (n, 5)
    scores = dict(total=sd(t), between=sd(b), without_between=sd(t-b),
                  qwidth=width.mean(1), history=panel['history'])
    for k in ('rw', 'gru', 'ehr'):
        scores[k+'_err'] = panel[k+'_err']
    for k, m in pred.items():
        if k != 'carry':
            scores[k+'_seed'] = m.std(0).mean(1)
    assert all(np.shape(v) == (n,) and np.isfinite(v).all() for v in scores.values())
    return scores


def native(k, rule):
    """Disallow borrowing another model's score in the standalone comparison."""
    if rule in ('all', 'history', k+'_seed'):
        return True
    if k.startswith('gru') and rule == 'qwidth':
        return True
    if k == MAIN and rule in ('total', 'between', 'without_between'):
        return True
    if '_' in k and k != 'same_no_path':
        return rule == k.split('_')[0] + '_err'
    return False


def resample(g, nb):
    m = g.max()+1
    draws = np.random.default_rng(121919).multinomial(m, np.full(m, 1/m), size=nb)
    return np.vstack([np.ones(m), draws])


def rank(scores, errors, w, g, boot, extra):
    """Recompute exact patient-weight cutoffs per resample. Split boundary ties uniformly."""
    order = np.argsort(scores, kind='stable')
    v = scores[order]
    g, w, e = g[order], w[order], errors[order]
    left, right = v.searchsorted(v, 'left'), v.searchsorted(v, 'right')
    out = {c: np.empty((len(boot), e.shape[1])) for c in (50, 80)}
    observed = {}
    num = np.arange(len(v))
    for start in range(0, len(boot), 64):
        ix = slice(start, start+64)
        mass = boot[ix, g] * w
        rows = np.arange(len(mass))
        cum = np.empty((len(mass), len(v)+1))
        cum[:, 0] = 0.
        np.cumsum(mass, axis=1, out=cum[:, 1:])
        for c in out:
            target = c/100 * cum[:, -1]
            cut = (cum[:, 1:] < target[:, None]).sum(1)
            a, b = left[cut], right[cut]
            base = cum[rows, a]
            ratio = ((target-base)/(cum[rows, b]-base)).clip(0, 1)
            keep = np.where(num < a[:, None], 1., np.where(num < b[:, None], ratio[:, None], 0.))
            retained = mass*keep/target[:, None]
            np.testing.assert_allclose(retained.sum(1), 1., atol=1.e-10, rtol=0.)
            out[c][ix] = retained @ e
            if start == 0:
                select = np.empty_like(w)
                select[order] = retained[0]
                observed[c] = (select, select @ extra)
    return out, observed


def all_errors(y, forecasts):
    raw = np.stack([forecasts[k] for k in MODELS], axis=0)
    e = 15*np.nanmean(np.abs(raw.mean(1)-y), axis=2).T
    by_seed = 15*np.nanmean(np.abs(raw-y), axis=3).transpose(2, 0, 1)
    assert np.isfinite(e).all() and np.isfinite(by_seed).all()
    return np.ascontiguousarray(e), by_seed.reshape(len(y), -1)


def ci(z):
    return tuple(np.quantile(z[1:], [.025, .975]))


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name+'.csv')).open('w', newline='', encoding='utf8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def evaluate(name, data, scores, nb=NBOOT):
    _, y, j, g, w, forecasts = data
    n = j.max()+1
    meta = dict(dataset=name, events=len(y), patients=n, clusters=g.max()+1, draws=nb)
    e, extra = all_errors(y, forecasts)
    boot = resample(g, nb)
    mass = np.bincount(g, weights=w)
    sums = np.stack([np.bincount(g, weights=w*v) for v in e.T], axis=1)
    full = (boot @ sums) / (boot @ mass)[:, None]
    with (OLD / 'results' / (name+'_metrics.csv')).open(encoding='utf-8-sig') as f:
        ref = {k['model']: float(k['estimate']) for k in csv.DictReader(f) if k['group'] == 'primary'}
    np.testing.assert_allclose(full[0], [ref[k] for k in MODELS], atol=1.e-6, rtol=0.)
    risk, selection, replicas, rows, pairs, summary = {}, {}, {}, [], [], []

    def add(c, rule, block, weights, seed):
        selection[c, rule] = weights
        for m, k in enumerate(MODELS):
            val = block[:, m]
            lo, hi = ci(val)
            risk[c, k, rule] = val
            z = replicas[c, k, rule] = seed.reshape(-1, 3)[m]
            gain = full[:, m] - val
            l, h = ci(gain)
            rows.append(dict(**meta, coverage=c, model=k, selector=rule, native=int(native(k, rule)),
                             events_touched=int((weights>1.e-12).sum()),
                             patients_touched=int(np.count_nonzero(np.bincount(j, weights=weights)>1.e-12)),
                             mae=val[0], lo95=lo, hi95=hi, gain_vs_all=gain[0], gain_lo95=l, gain_hi95=h,
                             seed1203=z[0], seed1204=z[1], seed1205=z[2]))
    add(100, 'all', full, w/n, (w/n) @ extra)
    for rule, score in scores.items():
        block, observed = rank(score, e, w, g, boot, extra)
        for c in block:
            add(c, rule, block[c], *observed[c])

    for c in (50, 80, 100):
        r = 'all' if c == 100 else 'total'
        def best(models, shared=None):
            return min((k for k in risk if k[0] == c and k[1] in models and
                        (k[2] == shared if shared is not None else native(k[1], k[2]))),
                       key=lambda k: risk[k][0])
        def compare(label, primary, ref, headline=False):
            a, b = risk[primary], risk[ref]
            delta = b-a
            lo, hi = ci(delta)
            sd = replicas[ref]-replicas[primary]
            same = np.minimum(selection[c, primary[2]], selection[c, ref[2]]).sum()
            record = dict(**meta, coverage=c, comparison=label, model=primary[1], selector=primary[2],
                          ref=ref[1], ref_selector=ref[2], mae=a[0], ref_mae=b[0], gain=delta[0],
                          gain_pct=100*delta[0]/b[0], lo95=lo, hi95=hi, shared_weight=same,
                          seed1203=sd[0], seed1204=sd[1], seed1205=sd[2])
            pairs.append(record)
            if headline:
                summary.append(record)
        a, b = (c, MAIN, r), best(EXT)
        compare('strongest_external', a, b, True)
        compare('same_cases_full_score', a, best(EXT, r), True)
        compare('same_cases_external_score', (c, MAIN, b[2]), b, True)
        compare('best_own_rules', best([MAIN]), b, True)
        compare('best_gru', a, best(EXT[:4]))
        compare('best_ehr', a, best(EXT[4:]))
        for model in EXT:
            compare('external_own', a, best([model]))
        for model in MODELS:
            if model != MAIN:
                compare('same_cases_full', a, (c, model, r))
        if c == 100:
            continue
        for rule in ('history', 'qwidth'):
            compare('same_cases_'+rule, (c, MAIN, rule), best(EXT, rule), True)
        for rule in scores:
            if rule != r:
                compare('selector_only', a, (c, MAIN, rule), rule in ['between','without_between'])
        compare('best_external_selector_on_rw', a, (c, MAIN, b[2]), True)
        compare('path_only_vs_external', (c, MAIN, 'between'), b, True)
        compare('rw_selector_on_external', (c, b[1], r), b, True)
    return rows, pairs, summary


def main(name):
    t = time.monotonic()
    data = dataset(name)
    with np.load(D / 'private' / (name+'_frozen.npz')) as frozen:
        np.testing.assert_array_equal(data[0], frozen['idx'])
        scores = selectors(frozen, data[-1])
    rows, pairs, summary = evaluate(name, data, scores)
    for tag, r in [('metrics', rows), ('pairs', pairs), ('summary', summary)]:
        write(name+'_clinical_'+tag, r)
    for row in summary:
        if row['comparison'] in ['strongest_external', 'same_cases_full_score']:
            print(name, row['coverage'], row['comparison'], row['ref'], row['ref_selector'],
                  *(round(row[x], 5) for x in ('mae','ref_mae','gain','lo95','hi95')), flush=True)
    print('clinical done', name, round(time.monotonic()-t, 2), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('mimic', 'eicu'):
        raise SystemExit('Use python -B clinical.py mimic or python -B clinical.py eicu')
    main(sys.argv[1])
