"""Post-hoc attribution. Use the same scores and weights as evaluate.py."""
from evaluate import *
def run(opt):
    files=[np.load(opt.input/f'pred{s}.npz') for s in SEEDS]
    with np.load(opt.old/'events.npz') as f:
        active=(f['part']==2)&(f['x'][:,-1,8]==0)&np.isfinite(f['y'][:,3:]).any(1)
        pid=f['pid'][active];actual=f['y'][active].astype(float)
    def get(k):return np.stack([f['full_'+k][active] for f in files]).astype(float)
    mu=get('mu');w=weight(get('w'));p=weight(get('prior'));common=get('var').mean(0)
    m=mean(mu,w)
    e=error(actual,m.mean(0))
    g,weight0,n=group(pid)
    assert n==1707 and active.sum()==22789
    seed_var=m.var(0)
    x=common+seed_var
    signals={'total':avg(np.sqrt(x+var(mu,w))),'common_seed':avg(np.sqrt(x)),
             'total_prior':avg(np.sqrt(x+var(mu,p))),'within':avg(np.sqrt(common))}
    boot=np.random.default_rng(411).multinomial(n,np.full(n,1/n),2000).astype(float)
    ticket=np.random.default_rng(27).random(len(e));rows=[]
    for pct in COVER:
        target=n*pct/100
        for k,s in signals.items():
            r=np.lexsort((ticket,s))
            keep=choose(r,weight0,target)
            value=(keep*weight0)@e/target
            bs=bootstrap_rank(boot,g,weight0,e,r,target)
            if k=='total':
                v0=value;bs0=bs;keep0=keep
            else:
                lo,hi=ci(bs0-bs)
                rows.append(dict(pct=pct,total=v0,ref=k,ref_mae=value,total_minus_ref=v0-value,lo=lo,hi=hi,changed_mass=.5*weight0@np.abs(keep0-keep)/n))
    opt.output.mkdir(exist_ok=True,parents=True)
    write(opt.output,'total_check',rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=NEW/'private')
    p.add_argument('--old',type=Path,default=OLD)
    p.add_argument('--output',type=Path,default=HERE/'results')
    run(p.parse_args())
