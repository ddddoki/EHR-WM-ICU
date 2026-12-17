"""Replay MIMIC-IV observation clocks over an independent finite bank of synthetic step responses.
Do not export clocks or row-level predictions. Requires the original restricted cohort plus the prior audit code.
"""
from clocks import reconstruct, AUDIT
from pathlib import Path
from itertools import product
import csv
import warnings
import numpy as np

HERE = Path(__file__).resolve().parent
N_BOOT = 2000
SEED = 181203


def save(name, rows):
    with (HERE / (name+".csv")).open("w", encoding="utf8", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({key:('' if not np.isfinite(v) else round(float(v),8)) if isinstance(v,(float,np.floating)) else v for key,v in row.items()})


def bank():
    # Replicate the preceding feedback experiment on a fine time grid.
    specs = [('10-45',10,45),('15-90',15,90)]
    groups, params = [], []
    for (pair,a,b),gain in product(specs,[0,2,4]):
        groups.append((pair,gain))
        for flip,g,k,t in product([0,1],[.85,1.15],[.85,1.15],[.85,1.15]):
            params.append([b if flip else a,a if flip else b,g,k*gain,t*90])
    r,tau,g,k,tc = np.array(params).T
    def f(z):
        d,y,c=z
        return np.stack([(-1-d)/r, (g*d-y+c)/tau, (k*np.maximum(-y,0)-c)/tc])
    def integrate(dt):
        z=np.zeros((3,len(params)))
        y=[z[1].copy()]
        for _ in range(round(240/dt)):
            v=f(z)
            w=f(z+dt*v/2)
            x=f(z+dt*w/2)
            t=f(z+dt*x)
            z += dt*(v+2*w+2*x+t)/6
            y.append(z[1].copy())
        return np.array(y).T
    y=integrate(.25)
    assert np.max(np.abs(y-integrate(.125)[:,::2])) < 1e-6
    truth=1+y[:,-1]/(-y[:,20::20].min(1))
    assert np.allclose(truth[:16],0) and np.allclose(truth[48:64],0)
    with (AUDIT.parent/"sim"/"thresholds.csv").open(encoding="utf-8-sig") as f:
        checks={(row["pair"],int(row["k"])):row for row in csv.DictReader(f)
                if float(row["cv"])==.15 and float(row["cutoff"])==.5}
    for j,key in enumerate(groups):
        if key[1]==0: continue
        a,b=truth[16*j:16*(j+1)].reshape(2,8)
        check=checks[key]
        np.testing.assert_allclose(np.mean(abs(a-b)),float(check["fraction_gap"]),atol=1e-8)
        assert ((a>=.5)!=(b>=.5)).mean()==float(check["flip"])
    return groups,y,truth


def windows(vals):
    # Shape: [templates, 8 bins, parameters]. B=0 since pre-step deviation is zero.
    count=np.isfinite(vals[:,:,0])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        early=np.nanmin(vals[:,:2], axis=1)
        late=np.nanmedian(vals[:,4:],axis=1)
    with np.errstate(invalid='ignore',divide='ignore'):
        f=1+late/(-early)
    return -early,f,count[:,:2].sum(1),count[:,4:].sum(1)


def sparse(y,n,i,b,t):
    # Linear interpolation at the exact recorded timestamps, with medians within bins.
    key=i*8+b
    times=np.arange(961)*.25
    h=np.array([np.interp(t,times,r) for r in y]).T
    vals=np.full((n*8,len(y)),np.nan)
    assert np.all(np.diff(key)>=0)
    groups,start,count=np.unique(key,return_index=True,return_counts=True)
    for c in np.unique(count):
        where=count==c
        vals[groups[where]]=np.median(h[start[where,None]+np.arange(c)],axis=1)
    return windows(vals.reshape(n,8,-1))


def divide(a,b):
    return a/b if b else np.nan


def main():
    groups,y,truth=bank()
    pat,stable,base,full,i,b,t,live = reconstruct()
    n=len(pat)
    all_rows=np.ones(n,dtype=bool)
    # 0,5,...,235 follow the original half-open clinical windows. Truth uses 5,...,240.
    dense=windows(np.median(y[:,0:-1:20].reshape(len(y),8,6),axis=-1).T[None])
    observed=sparse(y,n,i,b,t)
    censored=sparse(y,n,i[live],b[live],t[live])
    np.testing.assert_allclose(censored[0][stable],observed[0][stable],equal_nan=True)
    np.testing.assert_allclose(censored[1][stable],observed[1][stable],equal_nan=True)
    protocols=[
        ('dense',dense,all_rows),
        ('dense_followup',dense,full),
        ('dense_stable',dense,stable),
        ('sparse_clock',observed,base),
        ('sparse_followup',observed,base & full),
        ('sparse_before_stop',censored,base),
        ('sparse_stable',censored,base & stable)]
    # A 'sparse_before_stop' score can use pre-stop readings without knowing the 4 h endpoint.
    # It is a sensitivity check only; 'sparse_stable' enforces 4 h of unchanged treatment.
    rng=np.random.default_rng(SEED)
    c=pat.max()+1
    weights=rng.multinomial(c,np.full(c,1/c),size=N_BOOT).astype(float)
    den=weights @ np.bincount(pat)
    peaks=-y[:,20::20].min(1)
    scales={'peak20':20/peaks, 'peak10':10/peaks, 'peak30':30/peaks,
            'input40':np.ones(len(y))*40}
    mainrows,rows,flags,bridge,diagnostics=[],[],[],[],[]
    cache={}
    for mode,(drop,frac,ne,nl),valid in protocols:
        for want in [2,1]:
            ready=valid & (ne>=want) & (nl>=2)
            flags.append(dict(mode=mode,early_bins=want,origins=n,eligible_templates=int(ready.sum()),
                              eligible_pct=100*ready.mean(),patients_with_eligible_templates=len(np.unique(pat[ready]))))
            for j,(pair,k) in enumerate(groups):
                m=slice(16*j,16*(j+1))
                ref=truth[m]
                target=dense[1][0,m]
                f=frac[:,m]
                for scale,factor in scales.items():
                    for cutoff in (14,10,5):
                        # For each observation rule, all templates cross all 16 parameters.
                        score=ready[:,None] & (drop[:,m]*factor[None,m]>=cutoff-1.e-9) & np.isfinite(f)
                        correct=(f>=.5)==(ref>=.5)
                        err=np.where(score,f-ref,0)
                        discrepancy=np.where(score,f-target,0)
                        tot=score.size
                        ok=score.sum()
                        tp=(score & (ref>=.5) & (f>=.5)).sum()
                        fp=(score & (ref<.5) & (f>=.5)).sum()
                        fn=(score & (ref>=.5) & (f<.5)).sum()
                        tn=ok-tp-fp-fn
                        assert ok==tp+fp+fn+tn and fp+fn==(score & ~correct).sum()
                        result=dict(pair=pair,feedback=k,scale=scale,drop_required=cutoff,mode=mode,early_bins=want,
                            origins=n,parameters=16,eligible_templates=int(ready.sum()),
                            templates_with_any_score=int(score.any(1).sum()),
                            coverage_pct=100*ok/tot,correct_and_scored_pct=100*(tp+tn)/tot,
                            truth_positive_pct=100*(ref>=.5).mean(),truth_positive_if_scored_pct=divide(100*(tp+fn),ok),
                            fraction_mae=divide(np.abs(err).sum(),ok),fraction_bias=divide(err.sum(),ok),
                            class_error_pct=divide(100*(fp+fn),ok),fpr_pct=divide(100*fp,fp+tn),fnr_pct=divide(100*fn,fn+tp),
                            vs_dense_mae=divide(np.abs(discrepancy).sum(),ok),
                            vs_dense_class_error_pct=divide(100*(score & ((target>=.5)!=(f>=.5))).sum(),ok))
                        rows.append(result)
                        if scale!='peak20' or cutoff!=14: continue
                        # Resample the 1,126 source patients with replacement. Replicates of one
                        # event across all grid combinations always receive the same weight.
                        counts=np.column_stack([np.bincount(pat,weights=a.mean(1),minlength=c) for a in
                            (score,np.abs(err),score & ~correct)])
                        btot,mae,miss=(weights@counts).T
                        use=btot>0
                        def ci(x):
                            return np.quantile(x,[.025,.975]) if len(x) else [np.nan,np.nan]
                        cl,ch=ci(100*btot/den)
                        ml,mh=ci(mae[use]/btot[use])
                        el,eh=ci(100*miss[use]/btot[use])
                        mainrows.append({**result,'cov_lo':cl,'cov_hi':ch,'mae_lo':ml,'mae_hi':mh,'class_lo':el,'class_hi':eh,
                                         'boot_with_score':int(use.sum()),'boot_total':N_BOOT})
                        cache[mode,want,pair,k]=(score,f,ref,target)
                        if mode=='sparse_stable':
                            # Conditional comparison against the dense-window estimate on the SAME scored cells.
                            window_error=np.where(score,target-ref,0)
                            bridge.append(dict(pair=pair,feedback=k,early_bins=want,mode=mode,
                                               coverage_pct=100*ok/tot,
                                               window_vs_target_mae=divide(np.abs(window_error).sum(),ok),
                                               sparse_vs_window_mae=result['vs_dense_mae'],
                                               sparse_vs_target_mae=result['fraction_mae'],
                                               window_vs_target_class_pct=divide(100*(score & ((target>=.5)!=(ref>=.5))).sum(),ok),
                                               sparse_vs_window_class_pct=result['vs_dense_class_error_pct'],
                                               sparse_vs_target_class_pct=result['class_error_pct']))
                            # Post hoc: change the two endpoints separately on this identical subset.
                            e_ref=peaks[m]
                            e_clin=dense[0][0,m]
                            l_ref=y[m,-1]
                            l_clin=(target-1)*e_clin
                            for tag,v in [('early_only',1+l_ref/e_clin),('late_only',1+l_clin/e_ref),
                                          ('both',target),('sparse',f)]:
                                v_err=np.where(score,v-ref,0)
                                diagnostics.append(dict(pair=pair,feedback=k,early_bins=want,replacement=tag,
                                    coverage_pct=100*ok/tot,fraction_bias=divide(v_err.sum(),ok),
                                    fraction_mae=divide(np.abs(v_err).sum(),ok),
                                    class_error_pct=divide(100*(score & ((v>=.5)!=(ref>=.5))).sum(),ok)))
    for pair,k in groups:
        for e in [1,2]:
            sparse_a=cache['sparse_stable',e,pair,k][0]
            np.testing.assert_array_equal(sparse_a,cache['sparse_clock',e,pair,k][0] & stable[:,None])
            assert np.all(sparse_a<=cache['sparse_before_stop',e,pair,k][0])
    assert len(rows)==1008 and len(mainrows)==84
    assert not any(row["coverage_pct"] for row in rows if row["scale"]=="peak10" and row["drop_required"]==14)
    for name,data in [('support',flags), ('primary',mainrows), ('sensitivity',rows), ('bridge',bridge),
                      ('posthoc_endpoints',diagnostics)]:
        save(name,data)
    print("Passed grid, endpoint, dropout and dose checks. Wrote five aggregate tables.",flush=True)


if __name__=="__main__":
    main()
