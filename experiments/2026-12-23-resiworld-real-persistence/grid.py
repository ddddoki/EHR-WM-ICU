from history import *
from bank import fit,t
device='cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu'
t.set_num_threads(1)
def T(x):return t.as_tensor(x,dtype=t.float32,device=device)
@t.no_grad()
def run(site):
    ii,x,a,obs,tick=get(site)
    chunks=[]
    for l in range(0,len(ii),2048):
        q=slice(l,l+2048)
        z=fit(T(x[q]),T(a[q,None]),T(tick[q]),T(obs[q]))
        chunks.append({k:v.cpu().numpy() for k,v in z.items()})
    z={k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    old=np.load(J/f'block_{site}.npz')
    # Different BLAS backends may differ in the last digits.
    print(site,'max archival difference',abs(z['F']-old['four'][:,0]).max())
    np.testing.assert_allclose(z['F'],old['four'][:,0],atol=.002,rtol=1.e-4)
    np.savez(P/f'grid_{site}.npz',**z)
if __name__=='__main__':run(sys.argv[1])
