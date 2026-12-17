"""Post hoc clock-only diagnostic: same trained dual prior, fixed fully activated timing filters, common patient-specific gain."""
from calibrate import *
@t.no_grad()
def run_hard():
    data=np.load(root/'events.npz')
    test=data['part']==2
    p=T(np.load(root/f'cache{seed}.npz')['p'][test])
    d=encode(T(data['x'][test]),T(data['a'][test]),p)
    c=t.load(root/f'head{seed}_both.pt',map_location=dev,weights_only=True)
    m=PathHead().to(dev).eval()
    m.load_state_dict(c['model'])
    d['f']=((d['f']-c['loc'])/c['scale']).clamp(-5,5)
    prior=m.encoder(d['f'])[:,0,:4]
    g=d['g']
    mu=d['ref'][:,None]+d['k']*g[:,1,None,None]
    t.testing.assert_close(mu[:,0],d['base'],atol=1e-5,rtol=1e-5)
    replay=d['kh']*g[:,0,None,None]
    ll=-.5*((d['err'][:,None]-replay).square()*d['wt'][:,None]).sum(-1)
    alpha=(prior+ll).softmax(1)
    contrast=d['hold_stop']*g[:,1,None,None]
    np.savez(root/f'stress{seed}.npz',hard_mu=tod(mu),hard_prior=tod(prior.softmax(1)),hard_w=tod(alpha),
             hard_contrast=tod(contrast),hard_gates=np.ones((len(mu),2,4),'f'))
    log('stress',seed)
if __name__=='__main__':run_hard()
