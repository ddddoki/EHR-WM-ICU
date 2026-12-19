"""Locked clinical heads applied to regenerated archived schedules with known truth."""
from model import *
from surface import fit,ROOT,J
sys.path.insert(0,str(ROOT/'resiworld_review_ab_20261220'))
import bdata as sim
from evaluate import checkpoint
sim.I.m.DEVICE=sim.I.tr.dev=DEV
t.set_num_threads(1)
def params(rng,n,ood=False):
 r,tau=np.array([[10,45],[45,10],[90,15],[15,90]])[rng.integers(4,size=n)].T
 gain=rng.choice([.65,.85,1.15,1.35],n)*rng.choice([1.,1.,.5,2.],n)
 k=rng.choice([0.,0.,3.4,4.6],n)
 tc=rng.choice([76.5,103.5],n)
 if ood:
  r=rng.uniform(6,115,n);tau=rng.uniform(9,140,n);gain*=1.2
 return t.as_tensor(np.column_stack([r,tau,gain,k,tc]),device=DEV,dtype=t.float64)
def backbone(seed):
 sys.path.insert(0,str(ROOT/'csd_full_revision_20261205'))
 import net
 m=net.Paths()
 m.load_state_dict(sim.I.state(ROOT/'csd_full_revision_20261205'/f'f3_s{seed}'/'path.pt'))
 return m.m1.eval().to(DEV)

# Only the device placement changes from the original simulator and encoder.
sim.params=params
# Older trajectory code imports its own M1 from a module also named model.
sys.modules.pop('model',None)
def basic(x,u,early,tick):
    h=x[:,:,0]*15;y=early*15
    v=t.where(y[:,1].isfinite(),y[:,1],y[:,0])
    ne=u[:,:2,0].clamp(0,15).log1p()
    co=u[:,:2,1]
    pre=x[:,-1,1].clamp(0,15).log1p()
    return t.column_stack([h[:,-1],h[:,-4:].mean(1),h[:,-12:].mean(1),h.std(1),h[:,-4:].std(1),x[:,-1,6],sim.I.m.noise_scale(x),
        v,y.nan_to_num(),y.isfinite().float(),tick.nan_to_num(),v-h[:,-1],(v-h[:,-1]).abs(),pre,ne,ne-pre[:,None],co,x[:,-1,2],x[:,-8:,2].mean(1)])
@t.no_grad()
def run(reg,backend=False):
    chosen=json.loads((O/'selection.json').read_text())['chosen']
    if backend:
        chosen={'B_cpu':'B13','B12':'B12'}
    src=sim.panel()
    X,x,u,tick,early,target,h,rate=sim.synth(src,reg,661931)
    print('generated',reg,flush=True)
    ref=np.load(J/f'sim_{reg}.npz')
    np.testing.assert_array_equal(src[5],ref['pid'])
    np.testing.assert_allclose(arr(target),ref['truth'],atol=.0005,rtol=.0001)
    # Include a copy of hold in the unused recorded-policy slot.
    a=u[:,[0,0,1,2]]
    q={'a':arr(a),'basic':arr(basic(x,u[:,0],early,tick)),
       'fresh':arr(((x[:,:,5]>0)&(x[:,:,7]>0)&(x[:,:,8]==0)&(x[:,:,6]<1/48)).sum(1))}
    pieces=[]
    for i in range(0,len(x),768):
        w=slice(i,i+768)
        pieces.append(arr(fit(x[w],a[w],tick[w],early[w])))
    q['surface']=np.concatenate(pieces)
    print('surfaces',reg,flush=True)
    ens={k:[] for k in chosen}
    for seed in SEEDS:
        q['z']=arr(sim.encode(backbone(seed),X))
        for k,c in chosen.items():
            if backend and k=='B_cpu' and seed==1205:
                ck=t.load(P/'matched_cpu/model_1205_B13.pt',weights_only=True,map_location=DEV)
            else:ck=checkpoint(seed,c)
            data,_=prep(q,ck['stats'])
            model=Model(data[0].shape[1],c).to(DEV)
            model.load_state_dict(ck['model']);model.eval()
            mu,_,_,_,_,inc=model(*data)
            pred=sim.pair(inc[:,[0,2,3]])
            assert pred.isfinite().all()
            ens[k].append(arr(pred))
        print('frozen',reg,seed,flush=True)
    pid=src[5]
    _,ix,cnt=np.unique(pid,return_inverse=True,return_counts=True)
    assert len(cnt)==1345
    def metric(pred):
        return np.bincount(ix,weights=abs(pred-ref['truth']).mean(1))/cnt
    losses={k:metric(np.mean(v,axis=0)) for k,v in ens.items()}
    losses.update({k:metric(ref[k]) for k in ['single','dual','four','rw','gru','ehr']})
    np.savez(P/(('check_' if backend else 'sim_')+reg+'.npz'),**losses)
    print('done',reg,flush=True)
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
