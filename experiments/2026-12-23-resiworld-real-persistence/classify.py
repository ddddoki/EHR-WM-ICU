"""Lock thresholds on training histories and produce only derived private indicators."""
from history import *
import hashlib, json
def dif(q):return abs(q[:,-1]-q[:,-2])
def groups(q,lo,hi):
    d=np.round(dif(q),3)
    return np.select([d<=lo,d>=hi,np.isfinite(d)],[1,-1,0],default=-2)
def checkhash(ii,tick,obs):
    a=np.nan_to_num(np.column_stack([ii,tick,obs]),nan=-999.)
    return hashlib.sha256(np.rint(a*1000).astype('<i8').tobytes()).hexdigest()
def run():
    t=np.load(P/'pair_mimic.npz')['main'][:N]
    lo,hi=np.round(np.nanquantile(dif(t),[1/3,2/3]),2)
    assert lo<hi
    print('training cutoffs',lo,hi)
    (D/'results'/'cut.json').write_text(json.dumps(dict(train_pairs=int(np.isfinite(dif(t)).sum()),low_gap=lo,high_gap=hi),indent=2)+'\n')
    for site in ['mimic','eicu']:
        z=np.load(P/f'pair_{site}.npz')
        ii,x,a,obs,tick=get(site)
        np.testing.assert_array_equal(ii,z['ii'])
        sl=slice(V,None) if site=='mimic' else slice(None)
        x,a,obs,tick=[q[sl] for q in [x,a,obs,tick]]
        sel={k:groups(z[k][sl],lo,hi) for k in z.files if k!='ii'}
        b,_,lag,da,db,_,pa,ra,rb=z['main'][sl].T
        # A gap of at least one bin separates baseline and previous response.
        r=np.arange(len(x));j=np.where(lag==1,0,1)
        dp=np.log1p(a[:,0,0].clip(0,15))-np.log1p(x[:,-1,1].clip(0,15))
        last=x[:,-1,0]*15
        future=obs[r,j]*15-last
        ratio=dp/db
        prev=x[r,np.nan_to_num(b).astype(int),2]>0
        comparable=(ratio>=.5)&(ratio<=2)&(abs(last-pa)<=10)&(b+lag<47)&(abs(dp)>.01)
        comparable&=measured(x)[:,-1]&(prev==(x[:,-1,2]>0))&(prev==(a[:,0,1]>0))
        comparable&=(j==0)|(prev==(a[:,1,1]>0))
        comparable&=np.isfinite(future)
        sel['third_mae']=np.where(comparable,abs(future-(ra+rb)/2),np.nan)
        sel['third_zero']=np.where(comparable,abs(future),np.nan)
        sel['strong']=(np.sign(ra)==np.sign(rb))&(np.minimum(abs(ra),abs(rb))>=3.)
        sel['separated']=b+lag<47
        sel['isolated_pat']=np.all(x[:,:,2]==0,axis=1)&np.all(a[:,:2,1]==0,axis=1)
        sel['same_direction']=(da*dp>0)&(abs(dp)>.01)
        sel['gap']=dif(z['main'][sl])
        sel['duration']=lag
        sel['density']=measured(x).sum(1)
        sel['intersection']=checkhash(ii[sl],tick,obs)
        print(site,'repeatable / variable / matched third',np.sum(sel['main']==1),np.sum(sel['main']==-1),np.sum(comparable))
        np.savez_compressed(P/f'groups_{site}.npz',**sel)
if __name__=='__main__':run()
