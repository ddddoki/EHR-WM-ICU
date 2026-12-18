"""One-hour updates. Training-only scalar controls with matched, disjoint timing."""
from score import *
import json
def window(y):
    return np.isfinite(y[:,:2]).any(1)&np.isfinite(y[:,3:]).any(1)
def get(y,base,pr):
    options=np.stack([base]+[base+h*(pr[:,i]-base) for h in [.25,.5,.75,1.] for i in range(4)])
    assert window(y).all()
    def early_resid(z):
        return np.nanmean(y[:,:2]-z[...,:2],axis=-1,keepdims=True)
    def loss(z):
        return 15*np.nanmean(abs(z[...,3:]-y[:,3:]),axis=-1)
    def select(k=0.):
        e=np.nanmean(abs(options[:,:,:2]+k*early_resid(base)-y[:,:2]),axis=2)
        return options[e.argmin(0),np.arange(len(y))]
    path=select()
    return loss,select,early_resid,path
def train():
    ev=np.load(R/'resiworld_paths_20261218/clinical/private/events.npz')
    keep=(ev['part']==0)&window(ev['y'])&(ev['x'][:,-1,8]==0)
    y=ev['y'][keep].astype(float)
    pid=ev['pid'][keep]
    _,idx,c=np.unique(pid,return_inverse=True,return_counts=True)
    out=[];pr=[]
    for s in SEEDS:
        q=np.load(R/f'resiworld_evidence_20261218/private/pred{s}.npz')
        mu=q['full_mu'][keep].astype(float);w=q['full_w'][keep].astype(float)
        out.append((mu*w[:,:,None]).sum(1));pr.append(mu)
    ref=np.mean(out,0)
    loss,select,res,path=get(y,ref,np.mean(pr,0))
    coeff={}
    for name,b in [('level',ref),('path',path)]:
        grid=np.arange(21)/20
        mae=[]
        for k in grid:
            u=loss(b+k*res(b))
            mae.append(float((np.bincount(idx,weights=u)/c).mean()))
        coeff[name]=float(grid[np.argmin(mae)])
        coeff[name+'_errors']=mae
    coeff.update(events=len(pid),patients=len(c))
    (O/'update.json').write_text(json.dumps(coeff,indent=2)+'\n')
    print('train',len(pid),len(c),coeff['level'],coeff['path'])
def test(data):
    conf=json.loads((O/'update.json').read_text())
    pid,site,y,n,s=load(data)
    e=window(y);y=y[e];pid=pid[e];site=site[e]
    pr=s['paths'][:,e].mean(0);ref=s['full'][:,e].mean(0)
    loss,select,res,path=get(y,ref,pr)
    level=conf['level']*res(ref)
    methods={'full':ref,'first_hour_path':path,'level':ref+level,
        'path_then_level':path+conf['path']*res(path),'level_then_path':select(conf['level'])+level}
    masks={'any':np.ones(len(pid),bool),'two':np.isfinite(y[:,:2]).all(1)}
    rows=[]
    for key,mask in masks.items():
        if len(np.unique(site[mask]))<3:continue
        panel=Panel(pid,site,mask)
        vals=panel.avg([loss(u) for u in methods.values()]).T
        for k,z in zip(methods,vals):
            for method in ['full','level']:
                if k==method:continue
                gain=ci(vals[list(methods).index(method)]-z)
                rows.append(dict(group=key,**panel.meta,model=k,ref=method,mae=z[0],**gain))
                if key=='any':print(data,k,method,*(round(x,5) for x in gain.values()))
    write(data+'_update',rows)
if __name__=='__main__':
    if sys.argv[1]=='mimic':train()
    test(sys.argv[1])
