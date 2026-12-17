from design import *
def stats(x):
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def means(p,values,p2=None):
    keys=list(values)
    v=np.column_stack(list(values.values())).astype('d')
    rng=np.random.default_rng(1701)
    if p2 is None:
        ids,k,n=np.unique(p,return_inverse=True,return_counts=True)
        x=np.column_stack([np.bincount(k,weights=z)/n for z in v.T])
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),2500)
        z=np.vstack([x.mean(0),w@x/len(ids)])
    else:
        ids,k=np.unique(np.r_[p,p2],return_inverse=True)
        i,j=np.split(k,2);w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),2500)
        weight=w[:,i]*w[:,j]
        z=np.vstack([v.mean(0),(weight@v)/weight.sum(1)[:,None]])
    return dict(n=len(v),patients=len(ids),values={s:stats(t) for s,t in zip(keys,z.T)})
def pairs(a):
    ix=a['pairs']
    c=a['c'];d=a['d'];raw=a['raw'];p=a['p']
    i,j=cKDTree(c).query_pairs(1,p=np.inf,output_type='ndarray').T
    ok=(a['h'][i]==a['h'][j])&(raw[i,10]==raw[j,10])
    i,j=i[ok],j[ok]
    same=(p[i]==p[j])&(abs(a['time'][i]-a['time'][j])>4.25+1.e-6)
    near=(abs(d[i]-d[j])<=.1)&(d[i]*d[j]>0)
    far=abs(d[i]-d[j])>=.25
    dist=((c[i]-c[j])**2).sum(1)
    u={'within':ix[ix[:,3]==1,:2],'cross':ix[ix[:,3]==0,:2]}
    for name,use in [('repeat',same&near),('repeat_cross',(p[i]!=p[j])&near)]:
        used=set();cand=[]
        for k in np.argsort(dist,kind='stable'):
            if use[k] and i[k] not in used and j[k] not in used:
                used.update((i[k],j[k]));cand.append([i[k],j[k]])
        u[name]=np.array(cand)
    support={name:len(np.unique(np.r_[i[mask],j[mask]])) for name,mask in [('near',near),('different',far),('same_near',same&near),('same_diff',same&far),('opposite',far&(d[i]*d[j]<0))]}
    return u,support
def errors(y,pred):
    e={key:np.abs(q-y) for key,q in pred.items()}
    v={**e}
    for model,ref in [('dose','history'),('dose','original'),('contrast','history'),('oracle','history'),('oracledose','dose'),('oracledose','oracle'),('original','hold'),('dose','contrast')]:
        v[model+'-'+ref]=e[model]-e[ref]
    return v
def run():
    a=load('reserved');p=a['p'];b=a['b'];y=a['y'];d=a['d']
    z=np.load('hidden_reserved.npz')
    m=z['available']>0
    pr={'original':a['original'],'hold':a['hold'],'last':a['b']}
    models={}
    for mode in ['history','dose','contrast','oracle','oracledose']:
        models[mode]=np.load('pred_'+mode+'.npz')
        pr[mode]=models[mode]['ensemble']
    res={}
    for label,mask in {'all':p>=0,'late_entry':m,'no_late':~m,'fresh':a['fresh'],'30min':a['h']==0,'60min':a['h']==1,'with_prior':a['history']>0,'entered75':z['shift75']>0}.items():
        v=errors(y,pr)
        v.update({k+'_MSE':(q-y)**2 for k,q in pr.items()})
        v['abs_hidden']=abs(z['updated']-b)
        v['age_min']=a['raw'][:,18]*1440
        v['actual_age_min']=z['age']*60
        v['hidden_in_dose_direction']=np.sign(d)*(z['updated']-b)
        for kind in ('ridge','hgb','extra'):
            x1=abs(models['history'][kind]-y);x2=abs(models['dose'][kind]-y)
            v[kind+'_base']=x1;v[kind+'_dose']=x2;v[kind+'_diff']=x2-x1
        res[label]=means(p[mask],{k:q[mask] for k,q in v.items()})
    groups,support=pairs(a);res['support']=support
    for label,ij in groups.items():
        i,j=ij.T
        def diff(q):return (q[i]-b[i])-(q[j]-b[j])
        v=errors(diff(y),{k:diff(q) for k,q in pr.items()})
        v.update({'abs_delta_action':abs(d[i]-d[j]),'abs_b':abs(b[i]-b[j]),'rms2':diff(y)**2,
            'abs_response_delta':abs(diff(y)),'opposite_response':((y[i]-b[i])*(y[j]-b[j])<0).astype(float),
            'direction_accuracy':(diff(y)*diff(pr['dose'])>0)+.5*(diff(y)*diff(pr['dose'])==0),
            'dose_sign':(diff(y)*(d[i]-d[j])>0)+.5*(diff(y)*(d[i]-d[j])==0)})
        res[label]=means(p[i],v,None if label in ['within','repeat'] else p[j])
    save('audit',res)
    for k,u in res.items():
        if k!='support':
            print(k,u['n'],u['patients'],[round(u['values'][r][0],4) for r in ['last','original','history','dose','contrast','oracle','oracledose']],np.round(u['values']['dose-history'],4))
        else: print(u)
if __name__=='__main__':run()
