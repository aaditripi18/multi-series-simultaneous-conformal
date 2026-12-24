"""Exploratory diagnostics after the locked study (see PLAN.md). Uses the locked code unchanged; writes ../results/posthoc."""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,time,pickle,warnings;import numpy as np;warnings.simplefilter('ignore')
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(H,'..','study'));import data,forecasters as fc;from methods import *
ORIGINS=(.40,.45,.50,.55,.60);OUT=os.path.join(H,'..','results','posthoc');SAVED=os.path.join(H,'..','results','study')
def logs(x,W):return np.log(x+1e-3*np.median(x[:W])+1e-12)
def finish(g,z,x,W,ref=100,keep=3000,h=1):
    "clipping and constant of the locked forecast"
    o=np.full(len(z),z[:W//2].mean())
    for t in range(W//2,len(z),ref):
        e=t-h+1;s=slice(max(0,e-keep),e);lo,hi=np.quantile(z[s],[.01,.99]);o[t:t+ref]=np.clip(g[t:t+ref],lo,hi)
    return np.exp(o)+.1*x[:W].mean()
def features(x,W,per,h):
    z=logs(x,W);T=len(z);L=[h,h+1,h+2]+[l for p in per for l in(p,p+1) if h<=l<W];m=z[:W//2].mean();mean=np.convolve(np.r_[np.full(23+h,m),z[:T-h]],np.ones(24)/24,'valid')[:T]
    return z,np.column_stack([np.r_[np.full(l,m),z[:-l]] for l in L]+[mean,np.ones(T)])
def ewma(x,W,per,h,a=.3):
    z=logs(x,W);v=z[:W//2].mean();g=np.full(len(z),v)
    for t in range(h,len(z)):v+=a*(z[t-h]-v);g[t]=v
    return finish(g,z,x,W,h=h)
def rmedian(x,W,per,h,n=24):
    z=logs(x,W);g=np.full(len(z),z[:W//2].mean())
    for t in range(h+n-1,len(z)):g[t]=np.median(z[t-h-n+1:t-h+1])
    return finish(g,z,x,W,h=h)
def fitted(x,W,per,h,kind,ref=100,keep=3000):
    "one-step refit loop of the locked forecast with either learner; also returns the mean squared error on the training pairs"
    import lightgbm as lgb;z,F=features(x,W,per,h);g=np.full(len(z),z[:W//2].mean());tr=[]
    for t in range(W//2,len(z),ref):
        e=t-h+1;s=slice(max(0,e-keep),e);a=F[s]
        if kind=='ridge':w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@z[s]);p=lambda b:b@w
        else:
            b_=lgb.train(dict(objective='l2',num_leaves=31,learning_rate=.05,verbose=-1,num_threads=1,seed=0,deterministic=True),lgb.Dataset(a[:,:-1],z[s]),200);p=lambda b:b_.predict(b[:,:-1],num_threads=1)
        g[t:t+ref]=p(F[t:t+ref]);tr.append(((p(a)-z[s])**2).mean())
    return finish(g,z,x,W,h=h),float(np.sqrt(np.mean(tr)))
def job(n,kd,h,oi):
    f=f'{n}__{kd}__h{h}__o{int(ORIGINS[oi]*100)}.pkl';p=os.path.join(OUT,f)
    if os.path.exists(p):return
    try:
        Y,per,tr=data.load(n,ORIGINS[oi]);E=fc.ALL[kd](Y,per,tr,h,seed=oi);old=pickle.load(open(os.path.join(SAVED,f),'rb'));cal=np.abs(E[tr//2:tr]);sg=cal.mean(0);ok=sg>1e-6;F=np.abs(E[:,ok])/sg[ok];A=F[tr:];T,d=A.shape;W=min(500,T//3);k=tolerance(W,d);i=dict(W=W,d=d,k=k,start=W+h-1);s0=i['start']
        V=janet_scale(F,tr,per,h,panel=False)[tr:];s=kmax(A/V,k);z=logs(s,W);G={};sec={};trn={}
        def run(m,fn):
            t=time.perf_counter();r=fn();sec[m]=time.perf_counter()-t
            if isinstance(r,tuple):r,trn[m]=r
            G[m]=r
        run('none',lambda:np.ones(T));run('ridge',lambda:shared_forecast(s,W,per,h));run('ewma',lambda:ewma(s,W,per,h));run('median',lambda:rmedian(s,W,per,h));run('lgbm',lambda:fitted(s,W,per,h,'lgbm'))
        rr,trn['ridge']=fitted(s,W,per,h,'ridge');same_ridge=bool(np.allclose(rr,G['ridge'],rtol=1e-9));o={}
        for m,g in G.items():
            Q=rollq(s/g,W,.9,h)*g[:,None]*V;c=score(Q,A,i);u=(z-np.log(g))[s0:]
            o[m]=dict(bad=c['bad'],repeat=c['repeat'],score=float(np.log(np.median(c['interval']/old['static']['interval']))),disp=float(u.std()),persist=float(np.corrcoef(u[h:],u[:-h])[0,1]),rmse=float(np.sqrt((u**2).mean())) if m!='none' else np.nan,train=trn.get(m,np.nan),sec=sec[m])
            if m in('none','ridge'):
                q=old['main' if m=='ridge' else 'janet_own'];o[m]['match']=bool(c['bad']==q['bad'] and c['repeat']==q['repeat'] and np.array_equal(c['misses'],q['misses']) and np.allclose(c['interval'],q['interval'],rtol=1e-6))
        o['info']=dict(panel=n,forecaster=kd,h=h,origin=ORIGINS[oi],same_ridge=same_ridge,zero=float((s<=0).mean()));pickle.dump(o,open(p+'.t','wb'));os.replace(p+'.t',p)
    except Exception as e:print('FAIL',f,repr(e),flush=True)
if __name__=='__main__':
    from joblib import Parallel,delayed;os.makedirs(OUT,exist_ok=True);J=[(n,k,h,o) for h in(1,6) for o in(2,0,1,3,4) for k in fc.ALL for n in data.DISCOVERY+data.CONFIRMATION]
    if len(sys.argv)>1:J=J[:int(sys.argv[1])]
    t=time.time();Parallel(8,batch_size=1)(delayed(job)(*j) for j in J);print(len(J),'jobs',round(time.time()-t),'s; files',len([x for x in os.listdir(OUT) if x.endswith('.pkl')]))
