"""Additional path-count and replay-noise checks. All labels for scoring only."""
from score import *
from scenarios import bank,batch
models=['single_direct','two_wide','two_mid','same_direct','same45']
def main():
    a=[np.load(OUT/f'ablate{s}.npz') for s in SEEDS]
    orig=[np.load(OUT/f'pred{s}.npz') for s in SEEDS]
    truth=contrast(orig[0]['test_truth'].astype(float))
    x,dat=batch({p:bank(p) for p in ['old','recent']},'test',2048)
    assert np.array_equal(dat['truth'],orig[0]['test_truth'])
    x=x.reshape(16,2048,16,34)
    sd=x[:,:,0,24]
    assert np.all(x[:,:,:8,9]==1)
    sig_hat=np.std(x[:,:,:8,1],axis=2,ddof=1).clip(.10,1.)
    def load(k):return np.stack([f['test_'+k] for f in (a if k.split('_prior')[0] in models else orig)]).astype(float)
    preds={k+s:contrast(load(k+s)) for k in models+['joint'] for s in ['','_prior']}
    paths=contrast(load('joint_path'));prior=load('joint_prior_w');alpha=load('joint_w')
    l0=np.log(prior.clip(1e-30))
    ll=np.log(alpha.clip(1e-30))-l0
    def mix(scale):
        lw=l0+ll*((sd**2+.08**2)/(scale**2+.08**2))[None,:,:,None]
        w=np.exp(lw-lw.max(axis=-1,keepdims=True));w/=w.sum(-1,keepdims=True)
        return (paths*w[...,None,None]).sum(3)
    np.testing.assert_allclose(preds['joint'],mix(sd),atol=2.e-5)
    preds.update(estimated_replay_sd=mix(sig_hat),fixed_replay_sd=mix(.4))
    rows=[]
    for i in (3,0,1,2):
        err={k:np.abs((v.mean(0) if i==3 else v[i])-truth).mean((2,3)) for k,v in preds.items()}
        for k,v in err.items():
            for g,ix in GROUPS.items():
                rows.append(dict(seed=SEEDS[i] if i<3 else 'ensemble',model=k,group=g,mae=v[ix].mean(),**ci(v[ix]-err['joint'][ix])))
                if g=='all' and i==3:print(k,v.mean(),ci(v-err['joint']))
    save('ablation',rows)
if __name__=='__main__':main()
