"""Post-hoc common evaluation of the recorded and retrospective baseline clocks."""
from audit import *
a=load('reserved');h=np.load('hidden_reserved.npz')
v=h['available']>0;orig=a['raw'][:,18]*24
p=a['p'];d=a['d']
q=dict(different_record=int(v.sum()),later_measurement=int((v&(h['age']<orig-1.e-4)).sum()),
       different_pressure=int((v&(abs(h['updated']-h['visible'])>.01)).sum()))
for k,ix in [('any',v),('up',v&(d>0)),('down',v&(d<0)),('no_change',~v)]:
    z=h['updated']-h['visible']
    q[k]=means(p[ix],dict(hidden=z[ix],absolute=abs(z[ix]),age=orig[ix]*60,new_age=h['age'][ix]*60))
    print(k,q[k]['n'],q[k]['patients'],q[k]['values']['hidden'])
for name,ij in pairs(a)[0].items():
    i,j=ij.T
    def diff(b):return (a['y'][i]-b[i])-(a['y'][j]-b[j])
    first=diff(a['b']);second=diff(h['updated'])
    q[name]=means(p[i],dict(observed=abs(first),retrospective=abs(second),diff=abs(second)-abs(first),
        direction_change=(first*second<0).astype(float)),None if name in ('within','repeat') else p[j])
    print(name,q[name]['values']['direction_change'],q[name]['values']['diff'])
u=np.load('resid.npz')['u'];available=np.zeros(len(p),bool)
for k in np.unique(p):
    ix=np.where(p==k)[0]
    t=a['time'][ix]
    available[ix]=((t[:,None]-t)>4.250001).sum(1)>=2
q['random_scale']=means(p[available],dict(abs_u=abs(u[available])))
save('timing',q)
