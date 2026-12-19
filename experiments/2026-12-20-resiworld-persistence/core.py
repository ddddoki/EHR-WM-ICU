import os,sys,numpy as np,torch as t
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
F=R/'resiworld_frozen_20261219'
P=D/'private'
os.environ['RESIWORLD_ROOT']=str(R)
sys.path.insert(0,str(F))
import infer as I
import truth
I.m.DEVICE=I.tr.dev='cuda'
I.t.backends.cudnn.allow_tf32=False
T=I.T
arr=I.arr
def cuda(s):
 if t.is_tensor(s):return s.to('cuda')
 if isinstance(s,t.nn.Module):return s.cuda()
 if isinstance(s,dict):return {k:cuda(v) for k,v in s.items()}
 if isinstance(s,tuple):return tuple(map(cuda,s))
 return s
def testgpu():
 print(t.cuda.get_device_name(0),t.__version__,flush=True)
if __name__=='__main__':testgpu()


import csv,json,time
from itertools import combinations
O=D/'results'
t.set_grad_enabled(False)
def log(*x):print(*x,flush=True)
def save(name,rows):
 assert rows
 with (O/(name+'.csv')).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def caldata():
 ev=np.load(I.A/'events.npz'); c=np.load(I.L/'private/timecheck.npz')
 ok=(ev['part']==1)&(ev['x'][:,-1,8]==0)&c['aligned60']&np.isfinite(c['map60']).any(1)&np.isfinite(ev['y'][:,3:]).any(1)&(ev['a'][:,1,0]>1.e-5)
 ii=np.flatnonzero(ok); X=np.load(I.L/'private/history34.npy',mmap_mode='r')[ii]
 return ii,X,T(ev['x'][ii]),T(np.load(I.B/'private/evidence.npz')['full'][ii]),T(ev['a'][ii]),ev['pid'][ii],T(c['chart60'][ii])
def panel():
 ii,_,X,x,ll,a,pid,c=I.data('mimic')
 q=arr(a[:,1,0]>1.e-5)
 assert q.sum()==7842 and len(np.unique(pid[q]))==1345
 return ii[q],X[q],x[q],ll[q],a[q],pid[q],c['chart60'][q]
def pair(z):
 return (z[:,[0,0,1]]-z[:,[1,2,2]]).flatten(1)
def avg(v):
 return {k:t.stack([x[k] for x in v]).mean(0) for k in v[0]}
def filterkernel(h,r=(0,10,45,90),tau=30.):
 h=h.double().clamp_min(0)[...,None];r=t.as_tensor(r,dtype=h.dtype,device=h.device)
 return 1-(tau*(-h/tau).exp()-r*(-h/r.clamp_min(.001)).exp())/(tau-r)
def fixed(x,plans,tick,prefix):
 # Same population scale and same slope shrinkage as the previous analytical comparator.
 u=plans[:,:,:,0].double().clamp(0,15).log1p()
 d=t.diff(u,dim=2,prepend=x[:,None,-1:,1].clamp(0,15).double().log1p().expand(-1,u.shape[1],1))*5.207179
 k=filterkernel(30*(T([4,5,6,7,8])[:,None]-T(range(8)))).mean(-1)
 raw=d@k.T
 z=(filterkernel(tick.nan_to_num()[:,:,None]-T([0,30])).mean(-1)@d[:,0,:2,None]).squeeze(-1)*tick.isfinite()
 err=15*(prefix.double()-x[:,[-1],0]).nan_to_num()
 sd=15*I.m.noise_scale(x).double()
 coef=(1+(z*(err-z)).sum(1)/(z.square().sum(1)+(sd[:,0]/.30).square())).clamp_min(0)
 return raw,raw*coef[:,None,None]
def forward(models,X,x,p,ll,plans):
 out=[];parts=[]
 for a in plans.unbind(1):
  v=I.evaluate(models,X,x,p,ll,a);out.append(v)
  d=I.tr.make(x,a,p);s=models[1]
  z=models[0].nn(((d['f']-s['loc'])/s['scale']).clamp(-5,5))
  gains=I.GAIN+.38*z[:,4:8].tanh()
  shared=.32*z[:,8:9].tanh()
  prior=z[:,:4].softmax(1)
  paths=d['resp']*gains[:,:,None]
  parts.append((d['base'][:,3:],shared*d['resp'].mean(1)[:,3:],paths[:,:,3:],prior,d['resp'][:,:,3:]))
  if len(out)>1:
   for h,(b,c) in enumerate(zip(out[0],v)):
    if h!=1:b=b[...,:2];c=c[...,:2]
    t.testing.assert_close(b,c,atol=2.e-5,rtol=1.e-5)
 return models,out,[t.stack(ls,1) for ls in zip(*parts)]
def predict(raw,x,plans,tick,prefix,full=True):
 models,outs,(base,shared,paths,prior,kernels)=raw
 tmp=[I.update(models,x,a,dict(map60=prefix,chart60=tick),out) for a,out in zip(plans.unbind(1),outs)]
 post=tmp[0][1][:,None,:,None];w=outs[0][1][:,None,:,None]
 for v in tmp[1:]: t.testing.assert_close(v[1],post[:,0,:,0],atol=2e-5,rtol=1e-5)
 u={k:15*t.stack([v[0][k] for v in tmp],1) for k in tmp[0][0]}
 y={'rw':u['rw_online'],'gru':u['gru_adapt'],'ehr':u['ehr_adapt'],'no_online':u['same_no_path']}
 raw_delta=lambda v:v-v[:,0:1,:]
 # All candidate heads leave the original maintenance forecast unchanged.
 y['positive']=y['rw'][:,0:1]+15*raw_delta((post*paths).sum(2))
 y['anchor']=y['rw'][:,0:1]+15*I.GAIN*raw_delta((post*kernels).sum(2))
 y['fixed_tau_patient']=y['rw'][:,0:1]+15*I.GAIN*raw_delta(kernels.mean(2))
 y['prior_patient']=y['rw'][:,0:1]+15*I.GAIN*raw_delta((prior[:,:,:,None]*kernels).sum(2))
 h=15*(post-w).mul(paths).sum(2)
 hist=15*((w-prior[:,:,:,None])*paths).sum(2)
 y['no_replay_direct']=y['rw']-hist
 y['neither_direct']=y['no_online']-hist
 y['bdelta']=((post*(15*paths-(15*paths*post).sum(2,keepdim=True))**2).sum(2))
 if full:
  s=[15*base,15*shared,15*((prior[:,:,:,None]-.25)*paths).sum(2),hist,u['same_no_path']-u['rw'],h]
  v=0
  for key,a in zip(['direct','shared','prior','history','sensitivity','online_weight'],s):
   v=v+raw_delta(a)
   y['to_'+key]=v
   y['minus_'+key]=y['rw']-raw_delta(a)
  t.testing.assert_close(v,raw_delta(y['rw']),atol=1.0e-4,rtol=1e-5)
  t.testing.assert_close(raw_delta(u['rw_simple']),raw_delta(u['rw']),atol=1e-4,rtol=1e-5)
 return y
def loss(pred,truth):
 return (pred-truth).abs().mean(1)
def weights(pid):
 _,ix,n=np.unique(pid,return_inverse=True,return_counts=True)
 return T(1./n[ix]/len(n))
def weighted_scale(v,z,pid):
 # Nonnegative global L1 multiplier, calibrated only on development simulations.
 a=t.cat(v); b=t.cat(z);w=weights(np.tile(pid,len(v)))[:,None]*a.abs()
 q=(b/a).nan_to_num().flatten();ix=q.argsort();ww=w.flatten()[ix].double().cumsum(0)
 return float(q[ix[(ww>=.5*ww[-1]).long().argmax()]].clamp_min(0))
def stats(tag,block,pid,pred,truth,keys=('rw','slope','ehr'),seed='ensemble'):
 r=[];scores={}; z=truth.double()
 _,ix,n=np.unique(pid,return_inverse=True,return_counts=True)
 def agg(x):return np.bincount(ix,weights=arr(x.double().mean(1)))/n
 for name,b in pred.items():
  b=b.double()
  assert b.shape==z.shape and b.isfinite().all(),name
  scores[name]=agg(abs(b-z));mag=agg(abs(abs(b)-abs(z))).mean()
  r.append(dict(panel=block,seed=seed,n=len(pid),patients=len(n),model=name,mae=scores[name].mean(),magnitude=mag,opposite=scores[name].mean()-mag,sign=agg(.5+.5*b.sign()*z.sign()).mean(),abs_pred=agg(abs(b)).mean(),abs_truth=agg(abs(z)).mean()))
 g=np.random.default_rng(9821)
 names=list(scores)
 if seed=='ensemble':
  w=g.multinomial(len(n),np.full(len(n),1/len(n)),size=5000).astype(float)/len(n)
  boot=w@np.stack(list(scores.values()),1)
  for ref in keys:
   if ref not in scores: continue
   lo,hi=np.quantile(boot[:,[names.index(ref)]]-boot,[.025,.975],axis=0)
   for i,u in enumerate(r):u.update({ref+'_save':scores[ref].mean()-u['mae'],ref+'_lo':lo[i],ref+'_hi':hi[i]})
 return r,scores
