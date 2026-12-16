"""Pair candidates by context before inspecting the two outcome labels."""
import numpy as np
def pairs(p,t,b,old,new,h,y,clean):
    allids=[]
    for pid in np.unique(p):
        ix=np.flatnonzero(p==pid)
        if len(ix)>1:
            i,j=np.triu_indices(len(ix),1)
            allids.append(np.column_stack([ix[i],ix[j]]))
    i,j=np.vstack(allids).T
    delta=old-new
    gap=abs(h[i]-h[j])
    age=gap>4.25+1e-6
    same=t[i]==t[j]
    def ratio(z):return abs(np.log((z[i]+.2)/(z[j]+.2)))
    dist=np.column_stack([abs(b[i]-b[j])/10,ratio(old)/np.log(2),ratio(delta)/np.log(2),abs(delta[i]/old[i]-delta[j]/old[j])/.25])
    close=same&(dist.max(1)<=1+1e-6)
    def disjoint(mask):
        out=np.zeros(len(i),bool);used=set()
        for k in np.argsort((dist**2).sum(1),kind='stable'):
            if not mask[k] or i[k] in used or j[k] in used:continue
            out[k]=True;used.update([i[k],j[k]])
        return out
    filters=dict(all=np.ones(len(i),bool),separate=age,same=age&same,matched=age&close,
       one_use=disjoint(age&close),long=gap>28.25+1e-6,matched_long=close&(gap>28.25+1e-6),
       clean=age&clean[i]&clean[j],overlap=~age)
    flip=y[i]<y[j]
    ij=np.c_[np.where(flip,j,i),np.where(flip,i,j)]
    out={}
    for k,m in filters.items():
        sel=m&(y[i]!=y[j]);arr=ij[sel]
        u,n=np.unique(p[i[sel]],return_counts=True)
        out[k]=dict(ids=arr,patients=len(u),pairs=len(arr),events=len(np.unique(arr)),candidates=int(m.sum()),maximum=int(n.max(initial=0)))
    return out
