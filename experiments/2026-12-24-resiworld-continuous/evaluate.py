"""Development-only selection and frozen predictions, including original path contrasts."""
from model import *
from surface import get,J,ROOT
import csv
def checkpoint(seed,arm):
    return t.load(P/f'model_{seed}_{arm}.pt',weights_only=True,map_location=DEV)
def select():
    rows=[checkpoint(seed,k)['meta'] for k in ARMS for seed in SEEDS]
    assert len(rows)==42 and len({d['parameter_count'] for d in rows})==1
    results={k:float(np.mean([d['val'] for d in rows if d['arm']==k])) for k in ARMS}
    chosen={key:min([k for k in results if k.startswith(key)],key=results.get) for key in 'ABCDEF'}
    with (O/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (O/'selection.json').write_text(json.dumps(dict(chosen=chosen,mean_dev=results),indent=2)+'\n')
    print('development selection',chosen,flush=True)

def diagnostics(q,post,r,effect):
    # effect [n,slot,plan,5]; differences use identical path index and weights.
    ef=effect[:,:,2:,:]-effect[:,:,:1,:]
    mix=(post[:,:,None,None]*ef).sum(1)
    gap=ef.amax(1)-ef.amin(1)
    sigma=((post[:,:,None,None]*(ef-mix[:,None]).square()).sum(1)).clamp_min(0).sqrt()
    # Collapse repeated knots for concentration. Use direct counts for A/B/D.
    if float((r[:,3]-r[:,0]).abs().max())<1e-5:prob=post.sum(1,True)
    elif t.equal(r[:,0],r[:,1]) and t.equal(r[:,2],r[:,3]):
        prob=post.reshape(len(r),2,2).sum(2)
    else:prob=post
    eff=1/(prob**2).sum(1)
    if (~q['on']).any():
        assert float(ef[t.as_tensor(~q['on'],device=DEV)].abs().max())<.003
    return dict(r=arr(r),effective=arr(eff),sd=arr(sigma.mean(2)),early=arr(sigma[:,:,0]),
                width=arr(gap.mean(2)),mix=arr(mix),on=q['on'])
def candidate(seed,k,arm,q):
    ck=checkpoint(seed,k)
    data,_=prep(q,ck['stats'])
    net=Model(data[0].shape[1],k).to(DEV)
    net.load_state_dict(ck['model']);net.eval()
    mu,rec,post,r,eff,inc=net(*data)
    assert t.isfinite(mu).all() and t.isfinite(eff).all()
    assert (r.diff(dim=1)>=-1e-6).all()
    # Negative control: modify only the recorded suffix. Routing, knots, maintenance,
    # tapering and stop must stay unchanged, even with extreme recorded values.
    x,b,s,c=[v[:128].clone() for v in data]
    s[:,:,5:10]+=33
    u,_,w,rr,e,_=net(x,b,s,c+30)
    for p,v in [(u,mu),(w,post),(rr,r),(e[:,:,2:],eff[:,:,2:])]:
        t.testing.assert_close(p,v[:128],atol=.0001,rtol=1e-5)
    return dict(iix=q['ii'],hold=arr(mu),record=arr(rec),**diagnostics(q,post,r,eff))
def cohort(part,seed):
    return load(part,seed)
def original(seed,site,q):
    # Reproduce the archived online mixture, including the 45-minute sensitivity update.
    sys.path.insert(0,str(ROOT/'resiworld_frozen_20261219'))
    os.environ['RESIWORLD_ROOT']=str(ROOT)
    import infer as I
    I.m.DEVICE=I.tr.dev=DEV
    t.set_num_threads(1)
    def move(s):
        if t.is_tensor(s) or isinstance(s,nn.Module):return s.to(DEV)
        if isinstance(s,dict):return {k:move(v) for k,v in s.items()}
        return s
    head,s,_,_,ad=I.load(seed);head=move(head);s=move(s);state=move(ad['rw_online'])
    ids,X,_,early,tick=get(site)
    sl=slice(17782,None) if site=='mimic' else slice(None)
    assert np.array_equal(ids[sl],q['ii'])
    X=T(X[sl]);p=T(q['z']);a=T(q['a'])
    obs={'map60':T(early[sl]),'chart60':T(tick[sl])}
    if site=='mimic':ll=T(np.load(I.B/'private/evidence.npz')['full'][q['ii']])
    else:ll=T(np.load(I.E)['ll'][q['ii']])
    ys=[];ww=[];spread=[]
    for k in range(4):
        v=X[:,-1,1:2].clamp(0,15)
        d=I.tr.make(X,a[:,k],p)
        d.update(full=ll,g0=t.full_like(v,I.GAIN),hold0=d['contrast'][:,0]*p[:,1,6:7]*v/v.log1p().clamp_min(1e-5))
        d['f']=((d['f']-s['loc'])/s['scale']).clamp(-5,5)
        mu,w,_,_,_=head(d,'full')
        z=I.m.features(X,a[:,k],I.mix(w,mu),w,mu,obs)
        _,dw=I.bridge.read(z,state)
        post=w+dw
        y=I.m.apply(state,z)*15
        ys.append(y);ww.append(post)
        spread.append(mu[:,:,3:]*15)
    for w in ww:t.testing.assert_close(w,ww[0],atol=1e-5,rtol=1e-5)
    base=np.load(J/f'base_{site}_{seed}.npz')
    for k,plan in enumerate(['hold','record']):
        np.testing.assert_allclose(arr(ys[k]),base[plan][sl],atol=.002,rtol=1e-5)
    rel=t.stack(spread,2)-spread[0][:,:,None]
    common=t.stack(ys,1)-ys[0][:,None]-(ww[0][:,:,None,None]*rel).sum(1)
    eff=rel+common[:,None]
    r=T(GRID)[None].expand(len(X),4)
    return dict(iix=q['ii'],**diagnostics(q,ww[0],r,eff))
@t.no_grad()
def run(seed):
    chosen=json.loads((O/'selection.json').read_text())['chosen']
    batches=[cohort(n,seed) for n in ['internal','external']]
    for label,k in list(chosen.items())+[('H','original')]:
        if label=='H':values=[original(seed,site,q) for site,q in zip(['mimic','eicu'],batches)]
        else:values=[candidate(seed,k,label,q) for q in batches]
        payload={k:np.concatenate([z[k] for z in values]) for k in values[0]}
        np.savez_compressed(P/f'pred_{seed}_{label}.npz',**payload)
        print('verified',seed,label,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:run(int(sys.argv[1]))
