"""Exploratory after observing cross-site differences. Hold the event panel fixed."""
from update import *
def compare(data):
    pid,site,y,n,s=load(data)
    use=np.isfinite(y[:,:2]).all(1)
    pid,site,y=pid[use],site[use],y[use].copy()
    ref=s['full'][:,use].mean(0);pr=s['paths'][:,use].mean(0)
    panel=Panel(pid,site,np.ones(len(pid),bool))
    k=json.loads((O/'update.json').read_text())['level']
    gain={}
    for label,remove in [('two',None),('30min',1),('60min',0)]:
        v=y.copy()
        if remove is not None:v[:,remove]=np.nan
        loss,choose,res,path=get(v,ref,pr)
        simple=ref+k*res(ref)
        routing=choose(k)+k*res(ref)
        # Same magnitude, correcting only the direction with the early residual.
        direction=simple+np.sign(res(ref))*abs(routing-simple)
        gain[label]=loss(simple)-loss(routing)
        gain[label+'_vs_direction']=loss(direction)-loss(routing)
        gain[label+'_simple_mae']=loss(simple)
        gain[label+'_routing_mae']=loss(routing)
    gain['two_minus_30']=gain['two']-gain['30min']
    gain['two_minus_60']=gain['two']-gain['60min']
    for arm in ('simple','routing'):
        for point in ('30min','60min'):
            gain[arm+'_gain_vs_'+point]=gain[point+'_'+arm+'_mae']-gain['two_'+arm+'_mae']
    rows=[]
    for label,diff in zip(gain,panel.avg(gain.values()).T):
        rows.append(dict(**panel.meta,contrast=label,**ci(diff)))
        print(data,label,*[round(v,5) for v in ci(diff).values()])
    write(data+'_thin',rows)
if __name__=='__main__':compare(sys.argv[1])
