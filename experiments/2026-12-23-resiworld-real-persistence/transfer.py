"""Exploratory historical transfer and locked matched-pair audit."""
from history import *
from classify import groups
import json
def design(site):
    ii,x,a,obs,tick=get(site)
    j=np.arange(4,46)
    yp=x[:,:,0]*15.; u=np.log1p(x[:,:,1].clip(0,15))
    du=np.diff(u,axis=1,prepend=u[:,:1])
    co=x[:,:,2]>0
    med=measured(x)
    ok=med[:,j]&med[:,j+2]&(abs(du[:,j])>.01)
    for k in range(-4,3):ok&=x[:,j+k,8]==0
    for k in range(-1,3):ok&=co[:,j+k]==co[:,j]
    # No later dose or MAP measurements are passed as regressors.
    da=np.log1p(a[:,0,0].clip(0,15))-u[:,-1]
    act=np.stack([du[:,j-l] for l in range(4)],-1)
    state=np.stack([yp[:,j],u[:,j-1],co[:,j]],-1)
    at=np.stack([da,du[:,-1],du[:,-2],du[:,-3]],-1)
    st=np.stack([yp[:,-1],u[:,-1],co[:,-1]],-1)
    y=yp[:,j+2]-yp[:,j]
    ys=obs[:,1]*15-yp[:,-1]
    new=med[:,-1]&(abs(da)>.01)&np.isfinite(ys)&((a[:,0,1]>0)==co[:,-1])&((a[:,1,1]>0)==co[:,-1])&(x[:,-4:,8]==0).all(1)
    # Do not share input bins or response endpoints between the two halves.
    A=ok&(j<=21)
    B=ok&(j>=28)&(j<=44)
    for h in [A,B]:
        for k in range(1,len(j)):
            h[:,k]&=~h[:,max(0,k-2):k].any(1)
    return x,np.dstack([state,act]).astype(float),y,A,B,np.column_stack([st,at]).astype(float),ys,new
def main():
    config=json.loads((D/'results'/'cut.json').read_text())
    for site in ('mimic','eicu'):
        x,h,y,a,b,at,ys,new=design(site)
        if site=='mimic':
            eligible=(a|b)[:N]
            raw=h[:N][eligible]
            loc=raw.mean(0);scale=raw.std(0).clip(.025)
            fit=np.column_stack([np.ones(len(raw)),(raw-loc)/scale])
            beta=np.linalg.lstsq(fit,y[:N][eligible],rcond=None)[0]
        def standardize(z):return ((z-loc)/scale).clip(-8,8)
        def pop(z):return beta[0]+standardize(z)@beta[1:]
        residual=y-pop(h)
        X=standardize(h)[:,:,-4:]
        Xt=X.swapaxes(1,2)*a[:,None]
        coef=np.linalg.solve(Xt@X+4*np.eye(4),(Xt@residual[:,:,None]))[:,:,0]
        shift=(residual*a).sum(1)/(4+a.sum(1))
        nz=(a.sum(1)>=2)&(b.sum(1)>=2)
        def err(e):return (abs(e)*b).sum(1)/b.sum(1).clip(1)
        def label(v):return np.where(nz,np.where(v>0,1,-1),-2)
        diff=err(residual)-err(residual-(X*coef[:,None,:]).sum(-1))
        lev=err(residual)-err(residual-shift[:,None])
        next_resid=ys-pop(at)
        boost=(standardize(at)[:,-4:]*coef).sum(-1)
        g=groups(pairs(x,'only60'),config['low_gap'],config['high_gap'])
        sl=slice(V,None) if site=='mimic' else slice(None)
        data=dict(transfer=label(diff),level=label(lev),fixed60=g,
                 third_pop=np.where(nz&new,abs(next_resid),np.nan),
                 third_ind=np.where(nz&new,abs(next_resid-boost),np.nan))
        np.savez_compressed(P/f'transfer_{site}.npz',**{k:v[sl] for k,v in data.items()})
        print(site,int(nz[sl].sum()),int((nz&(diff>0))[sl].sum()),int((nz&new)[sl].sum()))
if __name__=='__main__':main()
