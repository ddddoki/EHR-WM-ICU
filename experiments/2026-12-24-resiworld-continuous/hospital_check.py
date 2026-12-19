"""Post hoc eICU sensitivity by historical site roster. No site identifiers exported."""
from clinical_metrics import HERE, B, Sampler, Pool, cohort, np, csv, bounds, err


def main():
    pid, site, y, groups, batches = cohort('eicu')
    z = np.load(HERE.parent/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
    mask = np.load(B/'eicu.npz')['mask']
    np.testing.assert_array_equal(pid,z['sp'][mask])
    np.testing.assert_array_equal(site,z['s_site'][mask])
    batch = batches['hold']
    keys = list(batch)
    losses = np.column_stack([err(batch[k].mean(0), y) for k in keys])
    rows = []
    for roster in ('unseen_map', 'unseen_all'):
        active = z[roster][mask].astype(bool)
        assert np.array_equal(active, np.isin(site,np.unique(site[active])))
        sub = Pool(Sampler(pid[active],site[active]),np.ones(active.sum(),bool))
        avg, boot, _, by = sub.reduce(losses[active])
        j = keys.index('E')
        for i, k in enumerate(keys):
            if i==j:
                continue
            gain = avg[i]-avg[j]
            low, high = bounds(boot[:,i]-boot[:,j])
            delta = by[:,i]-by[:,j]
            lo, hi = bounds((sub.mult @ delta)/sub.mult.sum(axis=1))
            rows.append(dict(roster=roster,**sub.info,reference=k,model='E',
                             ref_mae=avg[i],model_mae=avg[j],gain=gain,lower=low,
                             upper=high,hospital_gain=delta.mean(),hospital_lower=lo,hospital_upper=hi))
    with (HERE/'results'/'hospital_check.csv').open('w',encoding='utf8',newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,8) if isinstance(v,np.floating) else v for k,v in r.items()})


if __name__ == '__main__':
    main()
