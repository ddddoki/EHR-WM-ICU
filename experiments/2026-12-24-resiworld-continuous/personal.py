"""Post-hoc sensitivity. Replace each patient's knots by the training cohort mean."""
from evaluate import *
@t.no_grad()
def run(seed):
    t.set_num_threads(1)
    train=cohort('training',seed)
    test=[cohort('internal',seed),cohort('external',seed)]
    payload={}
    for arm in 'DEF':
        ck=checkpoint(seed,arm)
        data,_=prep(train,ck['stats'])
        net=Model(data[0].size(1),arm).to(DEV);net.load_state_dict(ck['model']);net.eval()
        r,_=net.nodes(net.personal(net.net(data[0][:N])))
        mean=r.mean(0)[None]
        true_nodes=net.nodes
        def population(z):
            return mean.expand(len(z),4),true_nodes(z)[1]
        net.nodes=population
        values=[]
        for q in test:
            data,_=prep(q,ck['stats'])
            pred,_,post,rr,_,inc=net(*data)
            t.testing.assert_close(rr,mean.expand(len(rr),4))
            values.append(dict(hold=arr(pred),stop=arr(inc[:,3])))
        for k in values[0]:payload[arm+k]=np.concatenate([v[k] for v in values])
        payload[arm+'mean']=arr(mean[0])
    np.savez_compressed(P/f'personal_{seed}.npz',**payload)
    print('training mean check',seed)
if __name__=='__main__':run(int(sys.argv[1]))
