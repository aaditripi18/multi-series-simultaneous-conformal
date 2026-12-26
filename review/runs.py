"""Exploratory runs after the pre-submission review (see PLAN.md). Imports the locked code unchanged; writes ../results/review."""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,time,pickle,warnings;import numpy as np;warnings.simplefilter('ignore')
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(H,'..','study'));import data,forecasters as fc;from methods import *
ORIGINS=(.40,.45,.50,.55,.60);OUT=os.path.join(H,'..','results','review');SAVED=os.path.join(H,'..','results','study')
def shared_scale(F,tr,per,h,x,lam=1.):
    "janet_scale with the panel mean replaced by the shared input x (one value per step)"
    T,d=F.shape;L=[h,h+1,h+2]+[l for l in(per[0],per[0]+1) if l>=h];M=np.nan_to_num(F,nan=1.);S=np.empty((T,d));lag=lambda v,l:np.r_[np.ones(l),v[:-l]];P=[lag(x,l) for l in L];r=slice(tr//2,tr)
    for i in range(d):
        X=np.column_stack([lag(M[:,i],l) for l in L]+P+[np.ones(T)]);a=X[r];w=np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@M[r,i]);S[:,i]=np.maximum(X@w,.1)
    return S
def forest(x,W,per,h,level,ref=100,trees=50,leaf=10):
    "quantile regression forest forecast of the level-quantile of x_t from x_{t-h} and earlier, trained on the latest W pairs"
    from sklearn.ensemble import RandomForestRegressor as RF
    z=np.log(x+1e-12);T=len(z);L=sorted(set(range(h,h+24))|{l for p in per for l in(p,p+1) if h<=l<W});F=np.column_stack([np.r_[np.full(l,z[:W].mean()),z[:-l]] for l in L]);q=np.full(T,np.nan)
    for t in range(W+h-1,T,ref):
        s=slice(t-h+1-W,t-h+1);y=z[s];m=RF(trees,min_samples_leaf=leaf,max_features=1/3,n_jobs=1,random_state=0).fit(F[s],y);a=m.apply(F[s]);b=m.apply(F[t:t+ref]);w=np.zeros((len(b),W))
        for j in range(trees):e=b[:,j][:,None]==a[:,j];w+=e/e.sum(1,keepdims=True)
        o=np.argsort(y);c=np.cumsum(w[:,o],1)/trees;q[t:t+ref]=y[o][np.minimum((c<level-1e-9).sum(1),W-1)]
    return np.exp(q)
def mlp(Y,per,tr,h=1,seed=0,n=60000):
    import torch;torch.set_num_threads(1);torch.manual_seed(seed);T,d=Y.shape;K=min(2*per[0],96);L=h+K-1;g=np.random.default_rng(seed);t=g.integers(L,tr,n);i=g.integers(0,d,n);lags=np.arange(h,h+K)
    f=lambda t,i:np.column_stack([Y[t-l,i]-Y[t-h,i] for l in lags[1:]]);X=f(t,i);y=Y[t,i]-Y[t-h,i];s=X.std()+1e-9;c=lambda a:torch.tensor(np.clip(a/s,-20,20),dtype=torch.float32);X,y=c(X),c(y)[:,None]
    m=torch.nn.Sequential(torch.nn.Linear(K-1,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,1));o=torch.optim.Adam(m.parameters(),1e-3);r=torch.Generator().manual_seed(seed)
    for _ in range(10):
        for b in torch.randperm(n,generator=r).split(512):o.zero_grad();((m(X[b])-y[b])**2).mean().backward();o.step()
    E=np.full(Y.shape,np.nan);tt=np.arange(L,T)
    with torch.no_grad():
        for j in range(d):E[L:,j]=Y[L:,j]-Y[L-h:T-h,j]-s*m(c(f(tt,np.full(len(tt),j)))).numpy()[:,0]
    return E
def prepare(E,tr,W=None):
    cal=np.abs(E[tr//2:tr]);sg=cal.mean(0);ok=sg>1e-6;F=np.abs(E[:,ok])/sg[ok];return F,F[tr:],E[:,ok]/sg[ok],W or min(500,(len(E)-tr)//3)
def core(F,A,tr,per,h,W,a,delta,k=None,V=None,VP=None):
    "the five main methods at any setting"
    d=A.shape[1];k=tolerance(W,d,a,delta) if k is None else k;i=dict(W=W,d=d,k=k,start=W+h-1);R=lambda x,l:rollq(x,W,l,h);Q={}
    Q['scp']=R(A,1-a);Q['static']=np.broadcast_to(R(kmax(A,k),1-delta),A.shape);Q['janet_own']=R(kmax(A/V,k),1-delta)*V;Q['janet']=R(kmax(A/VP,k),1-delta)*VP
    s=kmax(A/V,k);g=shared_forecast(s,W,per,h)[:,None];Q['main']=R(s/g[:,0],1-delta)*g*V;return Q,i
def pack(Q,A,i,a=.1,base=None):
    r={m:score(q,A,i,a) for m,q in Q.items()};b=base or r['static'];o={}
    for m,c in r.items():o[m]=dict(bad=c['bad'],repeat=c['repeat'],coverage=c['coverage'],width=float(np.log(np.median(c['width']/b['width']))),score=float(np.log(np.median(c['interval']/b['interval']))))
    return o,r
def job(n,kd,h,oi):
    f=f'{n}__{kd}__h{h}__o{int(ORIGINS[oi]*100)}.pkl';p=os.path.join(OUT,f)
    if os.path.exists(p):return
    try:
        t0=time.time();Y,per,tr=data.load(n,ORIGINS[oi]);E=mlp(Y,per,tr,h,seed=oi) if kd=='mlp' else fc.ALL[kd](Y,per,tr,h,seed=oi);F,A,Z,W=prepare(E,tr);T,d=A.shape;V=janet_scale(F,tr,per,h,panel=False)[tr:];VP=janet_scale(F,tr,per,h)[tr:];o={}
        Q,i=core(F,A,tr,per,h,W,.1,.1,V=V,VP=VP);o['base'],raw=pack(Q,A,i);k=i['k'];st=raw['static'];s0=i['start'];info=dict(panel=n,forecaster=kd,h=h,origin=ORIGINS[oi],d=d,k=k,W=W)
        if kd!='mlp':
            old=pickle.load(open(os.path.join(SAVED,f),'rb'));info['match']=all(raw[m]['bad']==old[m]['bad'] and np.array_equal(raw[m]['misses'],old[m]['misses']) and np.allclose(raw[m]['interval'],old[m]['interval'],rtol=1e-6) for m in raw)
            R=lambda x,l:rollq(x,W,l,h);M=np.nan_to_num(F,nan=1.);srt=np.sort(M,1);c=int(.1*d);J={}
            for m,x in(('janet_median',np.median(M,1)),('janet_trim',srt[:,c:d-c].mean(1)),('janet_kth',srt[:,d-1-k])):v=shared_scale(F,tr,per,h,x)[tr:];J[m]=R(kmax(A/v,k),.9)*v
            s=kmax(A/V,k);g=shared_forecast(s,W,per,h);J['selc_aci']=aci(s/g,W,.1,h=h)*g[:,None]*V;J['own_series']=R(A/V,.9)*V;gm=shared_forecast(np.median(A/V,1),W,per,h)[:,None];J['own_series_fc']=R(A/V/gm,.9)*V*gm
            qf=forest(s,W,per,h,.9);J['selc_forest']=qf[:,None]*V;o['variants'],_=pack(J,A,i,base=st)
            if h==1:
                r=s/g;al=.1;b=[];inf=0
                for t in range(s0,T):
                    kk=int(np.ceil((W+1)*(1-al)-1e-9));q=0. if al>=1 else np.inf if kk>W else np.partition(r[t-W:t],kk-1)[kk-1];inf+=q==np.inf;b.append(r[t]>q);al+=.01*(.1-b[-1])
                b=np.array(b);o['literal']=dict(bad=float(b.mean()),repeat=float(b[1:][b[:-1]].mean()) if b[:-1].any() else 0.,infinite=float(inf/len(b)))
                X=A[s0:]>Q['scp'][s0:];rg=np.random.default_rng(oi);o['shift']=dict(bad=float((np.column_stack([np.roll(X[:,j],rg.integers(len(X))) for j in range(d)]).sum(1)>k).mean()),plain=float((X.sum(1)>k).mean()))
                o['settings']={}
                for nm,a,de,w,kk in(('alpha 0.05',.05,.1,W,None),('alpha 0.20',.2,.1,W,None),('delta 0.05',.1,.05,W,None),('delta 0.20',.1,.2,W,None),('k halved',.1,.1,W,max(1,round(k/2))),('k doubled',.1,.1,W,min(d-1,2*k)),('W 250',.1,.1,min(250,T//3),None),('W 1000',.1,.1,min(1000,T//3),None)):
                    q,j=core(F,A,tr,per,h,w,a,de,kk,V,VP);o['settings'][nm]=dict(pack(q,A,j,a)[0],k=j['k'],W=j['W'],target=de)
                if kd!='naive':
                    E2=fc.ALL[kd](Y,per,tr//2,h,seed=oi);E2=np.vstack([E2[:tr],E[tr:]])
                    F2,A2,_,_=prepare(E2,tr);q,j=core(F2,A2,tr,per,h,W,.1,.1,V=janet_scale(F2,tr,per,h,panel=False)[tr:],VP=janet_scale(F2,tr,per,h)[tr:]);o['oos']=pack(q,A2,j)[0]
            if d<=100:
                C=Z[tr//2:tr];mu=C.mean(0);S=np.cov(C.T);l,U=np.linalg.eigh(S);u=l>=1e-3;Zs=Z[tr:]-mu;e=(((Zs@U[:,u])**2)/l[u]).sum(1);sd=np.sqrt(((U[:,u]**2)*l[u]).sum(1));B=np.abs(Zs);o['region']={}
                for m,q in(('ellipsoid',rollq(e,W,.9,h)[:,0]),('mdspci',forest(e,W,per,h,.9))):
                    v=e[s0:]>q[s0:];x=score(np.sqrt(q)[:,None]*sd,B,i);o['region'][m]=dict(out=float(v.mean()),again=float(v[1:][v[:-1]].mean()) if v[:-1].any() else 0.,bad=x['bad'],repeat=x['repeat'],coverage=x['coverage'],width=float(np.log(np.median(x['width']/st['width']))),score=float(np.log(np.median(x['interval']/st['interval']))),dropped=int((~u).sum()),rows=len(C))
        info['sec']=time.time()-t0;o['info']=info;pickle.dump(o,open(p+'.t','wb'));os.replace(p+'.t',p)
    except Exception as e:import traceback;print('FAIL',f,repr(e),traceback.format_exc()[-300:],flush=True)
if __name__=='__main__':
    from joblib import Parallel,delayed;os.makedirs(OUT,exist_ok=True);P=data.DISCOVERY+data.CONFIRMATION
    if sys.argv[1:]:J=[(n,k,h,2) for n in sys.argv[1].split(',') for k in sys.argv[2].split(',') for h in(1,6)]
    else:J=[(n,k,h,o) for o in(2,0,1,3,4) for h in(1,6) for k in list(fc.ALL)+['mlp'] for n in P]
    t=time.time();Parallel(10,batch_size=1)(delayed(job)(*j) for j in J);print('DONE',len(J),'jobs',round(time.time()-t),'s; files',len([x for x in os.listdir(OUT) if x.endswith('.pkl')]),flush=True)
