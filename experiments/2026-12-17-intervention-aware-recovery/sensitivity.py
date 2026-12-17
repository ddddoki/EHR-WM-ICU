"""Post hoc checks of attenuation and direct corrections, without selecting on the reserved cohort."""
from study import *
import inspect
from fit import wts
from memory import components
s=inspect.getsource(memory)
assert s.count(',.35,1.)')==1
exec(s.replace('def memory(', 'def equal_memory(').replace(',.35,1.)',',1.,1.)'))
dev,ds=get('dev');ev,es=get('reserved')
pr=dict(np.load('predictions.npz'))
for k in ['raw','four']:
    r,ref,y,w,tr,a,b=next(fitdata(apply(dev,k),apply(ev,k)))
    x=equal_memory(r,len(y),ref,12,'longitudinal')
    pr['equal_'+k]=update(x,tr,y,w,a,.003)[0][~tr]
# Direct contrast on the logistic anchor, no context projection or 0.35 downweight.
def pure(key):
    z=np.vstack([dev['delta'][key],ev['delta'][key]])
    z=np.c_[z[:,0],z[:,1]-.5*z[:,0]]
    i=r[:,0].astype(int)
    def pool(weight):
        def agg(v):return np.bincount(i,weights=v,minlength=len(y))
        return np.column_stack([agg(v*weight) for v in z.T])/(1+agg(weight)[:,None])
    quality=np.sqrt(np.minimum(r[:,7],2)*np.minimum(r[:,8],2))/2
    recent=pool(quality*np.exp2(-(r[:,1]-4.25)/12))
    x=np.c_[recent,recent-pool(quality)]
    return update(x,tr,y,w,a,.003)[0][~tr]
pr['pure_four']=pure('four');pr['pure_direct']=pure('direct')
i,j=ev['pairs']['matched']['ids'].T
p=ev['p'];y=ev['y'];wt=wts(p,np.arange(len(p)))
scores={k:point(y,v,wt) for k,v in pr.items()}
out={'overall':scores,'checks':{}}
for m,n in [('equal_four','equal_raw'),('pure_four','Logistic'),('pure_four','pure_direct'),('four_recent','raw_recent'),('four_only','raw_only'),('pre','raw')]+[('seed'+str(k),'raw') for k in (1203,1204,1205)]:
    z=compare(p,y,np.c_[i,j],dict(longitudinal=pr[m],control=pr[n]))
    a1=np.sign(pr[m][i]-pr[m][j]);a0=np.sign(pr[n][i]-pr[n][j])
    out['checks'][m+'_vs_'+n]=dict(model=z['models']['longitudinal'][0],control=z['models']['control'][0],
      diff=z['delta']['control'],improved=int((a1>a0).sum()),worse=int((a1<a0).sum()),avg_abs_pp=abs(pr[m]-pr[n]).mean()*100)
    print(m,n,np.round([z['models'][label][0]*100 for label in ['longitudinal','control']],4),np.round(z['delta']['control'],6))
save('sensitivity.json',out)
