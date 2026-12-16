"""Reconstruct chart-visible prior dose decreases without conditioning on the current outcome."""
import sys, numpy as np
def episodes(rt,rv,obs,end):
    # Input is the chart-available dose timeline, not final corrected order starts.
    events=[]
    v=sorted((t,rank,a,val) for k,t,a,val,rank in obs if k=='map' and 0<=t<=a<=end)
    if not v:return events
    t,_,a,m=np.array(v).T
    def vals(lo,hi,cut,include_right=True):
        ii=np.arange(np.searchsorted(t,lo,'right'),np.searchsorted(t,hi,'right' if include_right else 'left'))
        ii=ii[a[ii]<=cut]
        if len(ii):ii=ii[np.r_[t[ii][:-1]!=t[ii][1:],True]]
        return m[ii]
    for j in np.flatnonzero((rv[:-1,0]-rv[1:,0]>1e-5)&(rv[:-1,2]==0)&(rv[1:,2]==0)):
        tm=rt[j];closed=tm+4.25
        if tm<0 or closed>end:continue
        b=vals(tm-2,tm,np.nextafter(tm,-np.inf),False)
        e=vals(tm,tm+1.25,tm+1.25)
        late=vals(tm+2-1e-9,closed,closed)
        if min(len(b),len(e),len(late))<1:continue
        old,new=rv[j,0],rv[j+1,0]
        window=rv[j+1:np.searchsorted(rt,closed,'right')+1]
        if window[:,2].max()>0:continue
        changed=float(np.ptp(window[:,0])>1e-5 or np.ptp(window[:,1])>0)
        rescue=float(window[:,0].max()>new+1e-5 or window[:,1].max()>rv[j+1,1])
        events.append([tm,b[-1],old,new,e.mean(),late.mean(),len(e),len(late),changed,rescue,rv[j+1,1]])
    return events

def link(events,origins):
    rows=[];clock=np.array([v[0] for v in events])
    for i,tm in enumerate(origins):
        for j in range(np.searchsorted(clock,tm-4.25-1e-6)):
            x=events[j]
            rows.append([i,tm-x[0],*x[1:]])
    return rows
