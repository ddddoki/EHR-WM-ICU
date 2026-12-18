"""Paired clinical diagnostics on the authorized host or approved local eICU archive."""
import csv,os,sys,hashlib
from itertools import product
from pathlib import Path
os.umask(0o077)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
D=Path(__file__).resolve().parent
R=Path(os.environ.get('RESIWORLD_ROOT',D.parent))
P=D/'private';O=D/'results';O.mkdir(exist_ok=True)
SEEDS=[1203,1204,1205]
def write(name,rows):
    with (O/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def load(data):
    if data=='mimic':
        f=R/'resiworld_paths_20261218/clinical/private/events.npz'
        ev=np.load(f);h=ev['part']==2
        pid,y=ev['pid'][h],ev['y'][h].astype(float)
        n=np.load(R/'resiworld_evidence_20261218/private/evidence.npz')['n'][h]
        use=np.isfinite(y[:,3:]).any(1)&(ev['x'][h,-1,8]==0)
        assert use.sum()==22789 and np.unique(pid[use]).size==1707
        site=pid
        z=[np.load(P/f'mimic{s}.npz') for s in SEEDS]
    else:
        bridge=R/'resiworld_p0_bridge_20261218/eicu/PRIVATE'
        a=np.load(R/'resiworld_review6_20261217/eicu/PRIVATE/external.npz')
        pid,y,site=a['sp'],a['sy'][:,:,1].astype(float),a['s_site']
        inp=bridge/'inputs.npz';pr=np.load(inp)
        assert np.array_equal(a['sx'],pr['x']) and np.array_equal(a['sa'],pr['a'])
        assert np.isfinite(y[:,3:]).sum()==33661 and len(np.unique(pid))==709
        n=np.load(bridge/'counts.npy')
        use=np.isfinite(y[:,3:]).any(1)
        z=[np.load(P/f'ex{s}.npz') for s in SEEDS]
        assert all(q['digest'].item()==hashlib.sha256(inp.read_bytes()).hexdigest() for q in z)
        old=np.load(R/'resiworld_clinical_gate_20261218/private/external.npz')
        for k in ['joint','full','no_score']:np.testing.assert_allclose(np.stack([q[k] for q in z]),old[k],atol=2.e-6)
    stack={k:np.stack([q[k][use] for q in z]).astype(float) for k in z[0].files if k!='digest'}
    return pid[use],site[use],y[use],n[use],stack

class Panel:
    def __init__(self,pid,site,sel):
        self.sel=sel
        ids,first,self.i,self.counts=np.unique(pid[sel],return_index=True,return_inverse=True,return_counts=True)
        loc=site[sel][first]
        assert np.array_equal(loc[self.i],site[sel])
        units,self.j,self.size=np.unique(loc,return_inverse=True,return_counts=True)
        self.meta={'events':int(sel.sum()),'patients':len(ids),'clusters':len(units)}
        assert len(units)>1
        self.draws=np.random.default_rng(181267).multinomial(len(units),np.ones(len(units))/len(units),size=5000).astype('f')
    def avg(self,values):
        def eu(x):
            p=np.bincount(self.i,weights=x[self.sel])/self.counts
            return np.bincount(self.j,weights=p)
        d=np.column_stack([eu(v) for v in values])
        assert np.isfinite(d).all()
        return np.vstack([d.sum(0)/self.size.sum(),(self.draws@d)/(self.draws@self.size)[:,None]])
def ci(x):
    a,b=np.quantile(x[1:],[.025,.975])
    return dict(estimate=x[0],lo95=a,hi95=b)
def cor(x,y,xx,yy,xy):
    return (xy-x*y)/np.sqrt(np.maximum(1.e-16,(xx-x*x)*(yy-y*y)))
def project(v):
    b=-np.sort(-v,axis=-1)
    z=(b.cumsum(-1)-1)/np.arange(1,5)
    u=(b>z).sum(-1,keepdims=True)
    return np.maximum(v-np.take_along_axis(z,u-1,axis=-1),0.)
def audit(data):
    pid,site,y,n,s=load(data);d={k:v.mean(0) for k,v in s.items()}
    m=np.isfinite(y).astype(float)
    early=m[:,:2].sum(1)>0
    def ave(z,k=slice(3,None)):
        return (np.nan_to_num(z[...,k])*m[:,k]).sum(-1)/m[:,k].sum(1).clip(1)
    def err(z):return 15*ave(abs(z-y))
    ref=d['full'];pr=d['paths'];r=d['strength']
    assert np.ptp(s['strength'],axis=0).max()<1.e-6
    np.testing.assert_allclose((s['paths']*s['weight'][:,:,:,None]).sum(2),s['full'],atol=1.e-6)
    spread=15*ave(np.ptp(pr,axis=1))
    dev=15*ave(np.ptp(s['paths'],axis=2))
    bound=.5*(s['strength']*dev).mean(0)
    actual=(s['tv']*dev).mean(0)
    move=15*ave(abs(d['joint']-ref))
    assert (move<actual+1.e-4).all() and (actual<bound+1.e-4).all()
    allm=np.ones(len(y),bool)
    options=[ref]+[ref+h*(pr[:,i]-ref) for h in [.25,.5,.75,1.] for i in range(4)]
    def choose(options,k):
        stack=np.stack(options)
        loss=ave(abs(stack-y),k)
        return stack[loss.argmin(0),np.arange(len(y))]
    earlychoice=choose(options,slice(0,2));latechoice=choose(options,slice(3,None))
    # Each sign pattern uses the same update signs across all 3 seeds throughout one episode.
    corners=[ref]
    for sign in product([-1.,1.],repeat=4):
        q=project(s['weight']+.25*s['strength'][:,:,None]*np.array(sign))
        corners.append((q[:,:,:,None]*s['paths']).sum(2).mean(0))
    rlate=choose(corners,slice(3,None))
    rearly=choose(corners,slice(0,2))
    # Movement matching uses the size, not the direction, of the early-choice correction.
    # This is a diagnostic check against a simple persistence of the early residual.
    sign=np.sign(ave(y-ref,slice(0,2)))[:,None]
    persistence=ref+sign*abs(earlychoice-ref)
    prior_err=err(ref)
    benefits=prior_err-err(latechoice)
    subset={'all':allm,'early_available':early,'no_update':r==0,'small_update':(r>0)&(r<.1),
        'strong_update':r>=.1,'two_pairs':n>=2,'history':n>0,'none':n==0,
        'wide':spread>=3.,'early_wide':early&(spread>=3.)}
    if data=='mimic':
        valid=d['valid']==1
        assert (s['valid']==s['valid'][0]).all()
        subset.update(proxy_valid=valid,one_change=valid&(d['simple']==1),repeat=valid&(d['repeat']==1))
    real=['joint','no_score','unshrink']+(['direct','direct_free'] if data=='mimic' else [])
    pred={k:d[k] for k in real}
    pred.update(hindsight=latechoice,corner_hindsight=rlate)
    stat=[];rows=[];reliability=[];history=[]
    for group,use in subset.items():
        if len(np.unique(site[use]))<3 or use.sum()<50:continue
        panel=Panel(pid,site,use)
        base=dict(group=group,**panel.meta)
        values={'spread':spread,'individual_spread':dev.mean(0),'r':r,'tv':d['tv'],
            'bound':bound,'tv_bound':actual,'joint_move':move,'open_move':15*ave(abs(d['unshrink']-ref)),
            'full_mae':prior_err,'no_update':(r==0).astype(float),'over_1mm':(spread>1).astype(float),
            'over_3mm':(spread>=3).astype(float),'paired_history':(n>0).astype(float)}
        pp=pred.copy()
        if group.startswith('early_'):
            pp.update(early_choice=earlychoice,corner_early=rearly,persistence=persistence)
        if group in ('proxy_valid','one_change','repeat'):
            pp.update(eligible_free=d['eligible_free'],privileged_free=d['privileged_free'])
        pairs={k:('full',v,ref) for k,v in pp.items()}
        pairs['joint_vs_no_score']=('no_score',d['joint'],d['no_score'])
        if group.startswith('early_'):pairs['early_choice_vs_persistence']=('persistence',earlychoice,persistence)
        if 'privileged_free' in pp:
            pairs['privileged_vs_eligible']=('eligible_free',d['privileged_free'],d['eligible_free'])
        for k,(name,v,u) in pairs.items():
            values['mae_'+k]=err(v);values['gain_'+k]=err(u)-err(v)
        vals=panel.avg(values.values())
        sums=dict(zip(values,vals.T))
        for k in list(values):
            if not k.startswith(('mae_','gain_')):stat.append(dict(**base,variable=k,**ci(sums[k])))
        for k,(name,v,u) in pairs.items():
            model=k.split('_vs_')[0] if k!='privileged_vs_eligible' else 'privileged_free'
            gain=sums['gain_'+k]
            seeds=['']*3
            if model in s:
                seeds=panel.avg(err(s[name])-err(s[model]))[0].tolist()
            rows.append(dict(**base,method=model,ref=name,mae=sums['mae_'+k][0],**ci(gain),
                             gain1203=seeds[0],gain1204=seeds[1],gain1205=seeds[2]))
        if group in ['all','early_available','proxy_valid']:
            print(group,base,[(k,round(sums[k][0],6)) for k in sums if not k.startswith('mae_')],flush=True)
        if data!='mimic':continue
        if group not in ['proxy_valid','one_change','repeat','strong_update','two_pairs']:continue
        if group in ['strong_update','two_pairs']:
            if len(np.unique(pid[use&valid]))<3:continue
            panel=Panel(pid,site,use&valid);base=dict(group=group,**panel.meta)
        target=d['proxy']
        for key,left,right in [('constant_noise',target,d['fixed']),('last_map',target,d['last']),
                ('noise',target,d['noise']),('count',target,d['count']),('opportunity',target,benefits),
                ('old_corrected',target,d['oldscore']),('process',target,d['process'][:,0]),
                ('history24',target,d['state24'][:,0]),('history24_fixed',d['fixed'],d['state24'][:,1]),
                ('split_half',d['odd'],d['even'])]:
            if key=='split_half' and group!='repeat':continue
            if key=='count' and np.std(right[panel.sel])==0:continue
            a,b,c,e,f,g=panel.avg([left,right,left**2,right**2,left*right,abs(left-right)]).T
            reliability.append(dict(**base,measure=key,**ci(cor(a,b,c,e,f)),mean_x=a[0],mean_y=b[0],
                                    sd_x=np.sqrt(c[0]-a[0]**2),sd_y=np.sqrt(e[0]-b[0]**2),mad=g[0]))
        for j,key in enumerate(['proxy','fixed']):
            u=d[key]
            estimators={k:d[k][:,j] for k in ('mean','process','map4','dose4','both4','both24','state24')}
            if not j:estimators.update(archived=d['oldscore'])
            loss=panel.avg([(v-u)**2 for v in estimators.values()]).T
            for k,l in zip(estimators,loss):
                base2=ci((loss[1]-l)/loss[0])
                history.append(dict(**base,target=key,model=k,mse=l[0],**ci(1-l/loss[0]),
                    vs_process=base2['estimate'],vs_lo95=base2['lo95'],vs_hi95=base2['hi95']))
    write(data+'_ranges',stat);write(data+'_contrasts',rows)
    if data=='mimic':
        write('reliability',reliability);write('history',history)
if __name__=='__main__':audit(sys.argv[1])
