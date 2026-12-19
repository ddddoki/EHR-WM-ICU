"""Inference using the saved pressure heads and known co-pressor schedules, without targets."""
from clinical_joint import *
@t.inference_mode()
def predict(state,base,data,difference):
    # base is the original maintenance forecast in mmHg, difference is the declared
    # co-pressor sequence minus the final prefix bin. The all-zero sequence is maintenance.
    basic=t.column_stack([data['basic'],base,data['var']])
    F=data['four']
    hist=t.column_stack([data['extra'],F[:,0]-base,data['single'][:,0]-base,data['lin'][:,0]-base])
    agent=data['drug']
    drug=t.cat([agent,agent[:,:,:5]*data['ne'][:,None,None],
                agent[:,:,:5]*basic[:,[7],None]/15],2).flatten(1)
    xs=[((a-m.to(a))/s.to(a)).clamp(-5,5) for a,(m,s) in zip([basic,drug,hist],state['stats'])]
    result={}
    for key,d,h in [('C',0,0),('D',1,0),('H',0,1),('J',1,1)]:
        x=t.cat([xs[0],xs[1]*d,xs[2]*h],1)
        model=nn.Sequential(nn.Linear(x.size(1),64),nn.SiLU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5)).to(x).eval()
        if state[key] is not None:
            model.load_state_dict(state[key])
            result[key]=base+6*t.tanh(model(x))
        else:result[key]=base
    shift=[]
    for j in range(5):
        dec=t.arange(j+1,-1,-1,device=base.device,dtype=base.dtype)
        z=t.stack([t.einsum('nhdl,h->ndl',difference[:,:j+2],(-30*dec/b).softmax(0)) for b in [30,120]],-1).flatten(1)
        z=t.cat([z,z*xs[0][:,[7]],z*xs[0][:,[18]]],1)
        shift.append(z@state['suffix'][j].to(z))
    result['joint_shift']=t.stack(shift,1).clamp(-5,5)
    result['J_plan']=result['J']+F[:,1]-F[:,0]+result['joint_shift']
    result['H_plan']=result['H']+F[:,1]-F[:,0]
    return result
def check(seed):
    state=t.load(P/f'joint_{seed}.pt',weights_only=True,map_location='cpu')
    prev=np.load(P/f'out_{seed}.npz')
    for site,ix,sl in [('mimic',slice(M,None),slice(None,8956)),('eicu',slice(None),slice(8956,None))]:
        v=np.load(P/f'block_{site}.npz')
        b=np.load(P/f'base_{site}_{seed}.npz')
        z={k:T(v[k][ix]) for k in ['basic','four','lin','extra','single','drug','ne']}
        z['var']=T(b['var'][ix])
        base=T(b['hold'][ix]);f=T(v['future'][ix])
        q=predict(state,base,z,f)
        hold=predict(state,base,z,t.zeros_like(f))
        assert hold['joint_shift'].abs().max()==0
        gap=0
        for k in ['C','D','J','H','joint_shift']:
            if k!='joint_shift':t.testing.assert_close(q[k],hold[k],rtol=0,atol=0)
            gap=max(gap,float(np.max(abs(npy(q[k])-prev[k][sl]))))
        print(site,seed,'max reload difference',gap,flush=True)
        assert gap<.0001
if __name__=='__main__':
 for s in [1203,1204,1205]:check(s)
