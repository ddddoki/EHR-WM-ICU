"""Per-history paired analysis with fixed cell weights. No patient data."""
import csv,json,sys,os
from pathlib import Path
import numpy as np
from itertools import product
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get('RESI_PATHS',HERE.parent/'resiworld_paths_20261218'))
private=HERE/'private'
seeds=[1203,1204,1205]
design=list(product([0,4],['old','recent'],[.2,.6],[.15,.35]))
f=np.array([1 if j[0] else -1 for j in design])
l=np.array([1 if j[2]==.2 else -1 for j in design])
def normal(mask):
    return mask/mask.sum()
groups={'all':np.ones(16)/16,'feedback':normal(f>0),'linear':normal(f<0),
        'quiet':normal(l>0),'noisy':normal(l<0)}
for s,a in [('feedback',1),('linear',-1)]:
    for q,b in [('quiet',1),('noisy',-1)]:
        groups[s+'_'+q]=normal((f==a)&(l==b))
inter={'feedback_minus_linear':f/8,'quiet_minus_noisy':l/8,
       'feedback_x_quiet':f*l/4,
       'feedback_effect_quiet':(l>0)*f/4,'feedback_effect_noisy':(l<0)*f/4,
       'quiet_effect_feedback':(f>0)*l/4,'quiet_effect_linear':(f<0)*l/4}
assert all(np.isclose(w.sum(),1) for w in groups.values())
assert all(np.isclose(w.sum(),0) for w in inter.values())
def diff(x):
    return x[...,[0,0,1],:]-x[...,[1,2,2],:]
def estimate(x,w):
    assert x.shape==(4,16,2048)
    means=x.mean(axis=2)@w
    se=np.sqrt((x[0].var(axis=1,ddof=1)@np.square(w))/x.shape[2])
    return [means[0],means[0]-1.96*se,means[0]+1.96*se,*means[1:]]
def scores(p,y):
    x=np.concatenate([p.mean(0,keepdims=True),p],axis=0)
    return np.abs(diff(x)-diff(y)).mean(axis=(-1,-2))
def run(archived=False):
    out=HERE/('archive_check' if archived else 'results')
    out.mkdir(exist_ok=True)
    def table(name,cols,data):
        with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as stream:
            wr=csv.writer(stream,lineterminator='\n')
            wr.writerow(cols)
            wr.writerows(data)
    pred=[]
    if archived:
        old=Path(os.environ.get('PREVIOUS_RUN',SRC.parent/'resiworld_replay_20261218'))/'outputs'
        for seed in seeds:
            with np.load(SRC/'outputs'/f'pred{seed}.npz') as j,np.load(SRC/'outputs'/f'ablate{seed}.npz') as a,np.load(old/f'pred{seed}.npz') as g:
                assert np.array_equal(j['test_truth'],g['test_truth'])
                pred.append(dict(A=a['test_same_direct'],B=a['test_same45'],E=j['test_joint'],GRU=g['test_gru'],truth=j['test_truth']))
    else:
        allmeta=[]
        for seed in seeds:
            with np.load(private/f'pred{seed}.npz') as src:pred.append(dict(src))
            m=json.loads((private/f'fit{seed}.json').read_text())
            assert m['seed']==seed and m['parameters']==33196
            assert list(map(tuple,m['design']))==design
            assert len(set(r['init'] for r in m['runs'].values()))==1
            assert all(min(r['gradient_norms'])>0 for r in m['runs'].values())
            allmeta.append(m)
        info=allmeta[0]['runs']
        assert len(info)==11 and len(set(tuple(sorted(set(r['ids']))) for r in info.values()))==11
        assert all(m['sha']==allmeta[0]['sha'] and {k:r['ids'] for k,r in m['runs'].items()}=={k:r['ids'] for k,r in info.items()} for m in allmeta)
        nscale={k:len(set(r['ids'])) for k,r in info.items()}
        val={k:np.mean([min(m['runs'][k]['validation']) for m in allmeta]) for k in info}
        selected=min((k for k in info if nscale[k]==2),key=val.get)
        print('validation-selected pair',selected)
        table('selection',['model','minutes','n_scales','parameters','mean_select_mse','selected_pair','ep1203','ep1204','ep1205'],
              [[k,'/'.join(str([0,10,45,90][i]) for i in info[k]['ids']),nscale[k],33196,val[k],int(k==selected),*[m['runs'][k]['epoch'] for m in allmeta]] for k in info])
        (out/'fits.json').write_text(json.dumps(allmeta,indent=2)+'\n')
    y=pred[0]['truth'].astype(float)
    assert all(np.array_equal(x['truth'],y) for x in pred)
    errors={}
    for key in pred[0]:
        if key=='truth':continue
        p=np.stack([x[key] for x in pred]).astype(float)
        assert p.shape==(3,16,2048,3,8) and np.isfinite(p).all()
        errors[key]=scores(p,y)
    if not archived:
        for count in (1,2):
            errors['average_'+str(count)]=np.mean([errors[k] for k in info if nscale[k]==count],axis=0)
    values=[]; ints=[]; cells=[]
    for key,x in errors.items():
        delta=x-errors['E']
        for group,w in groups.items():
            m=x.mean(2)@w
            e=estimate(delta,w)
            values.append([key,group,m[0],m[0]-e[0],100*e[0]/m[0],*e,*m[1:]])
            if group=='all':print(key,round(m[0],7),round(e[0],7))
        for name,w in inter.items():
            if key!='E':ints.append([key,name,*estimate(delta,w)])
        for j,cell in enumerate(design):
            cells.append([key,j,*cell,x[0,j].mean(),*estimate(delta,np.eye(16)[j])])
        ag={s:estimate(delta,w)[0] for s,w in groups.items()}
        assert np.isclose(ag['feedback_quiet']-ag['linear_quiet']-ag['feedback_noisy']+ag['linear_noisy'],estimate(delta,inter['feedback_x_quiet'])[0])
    common=['gain_E','low95','high95','gain1203','gain1204','gain1205']
    table('effects',['model','group','mae','mae_E','relative_gain_E_pct',*common,'mae1203','mae1204','mae1205'],values)
    table('interaction',['model','contrast',*common],ints)
    table('cells',['model','cell','feedback_k','timing','sd','cv','mae',*common],cells)
    print('analysis complete')
if __name__=='__main__':run('--archive' in sys.argv)
