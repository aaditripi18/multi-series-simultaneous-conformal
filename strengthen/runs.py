"""Runs of PLAN.md (U, L, H, T). Imports the locked code unchanged. python runs.py U|L|H|T [panel,...]; results in ../results/strengthen/<part>."""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,time,pickle,warnings;import numpy as np;warnings.simplefilter('ignore')
HD=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.join(HD,'..')
for x in('study','review','posthoc'):sys.path.insert(0,os.path.join(ROOT,x))
import data,forecasters as fc,methods as me;from methods import radii,score,rollq,kmax,tolerance,janet_scale,shared_forecast
import importlib.util as iu
def mod(p,n):s=iu.spec_from_file_location(n,os.path.join(ROOT,p));m=iu.module_from_spec(s);s.loader.exec_module(m);return m
rv=mod('review/runs.py','review_runs');ph=mod('posthoc/diagnostics.py','posthoc_diag')
ORIGINS=(.40,.45,.50,.55,.60);STUDY=data.DISCOVERY+data.CONFIRMATION;NEW='uscrn_solar canada_flow groundwater dwd_humidity taxi nyc311 smhi_flow stocks ember_price ieso_gen'.split();TS=os.path.join(ROOT,'data_raw','ts');OUT=os.path.join(ROOT,'results','strengthen')
MAIN=['scp','static','static_aci','janet_own','janet','main']
def load(n,o):
    if n not in NEW:return data.load(n,o)
    z=np.load(f'{TS}/PU/{n}.npz');Y=z['Y'].astype(float);tr=int(len(Y)*o);return Y/(np.abs(Y[:tr]).mean(0)+1e-9),tuple(int(p) for p in z['per']),tr
def strict(n,o):
    "section L: which series are used, and how gaps are filled, depends on the training period only"
    import pandas as pd;z=np.load(f'{TS}/RAW/{n}.npz');X=z['Y'][-12000:];tr=int(len(X)*o);X=X[:,np.isnan(X[:tr]).mean(0)<.05];Y=pd.DataFrame(X).ffill().values.copy()
    for i in np.where(np.isnan(Y[0]))[0]:j=np.isnan(Y[:,i]).argmin();Y[:j,i]=Y[j,i]
    s=Y[:tr].std(0)>1e-9;X,Y=X[:,s],Y[:,s]
    if Y.shape[1]>500:s=np.sort(np.random.default_rng(5).choice(Y.shape[1],500,replace=False));X,Y=X[:,s],Y[:,s]
    C=np.nan_to_num(np.corrcoef(np.diff(Y[:tr],axis=0).T));k=[]
    for i in range(Y.shape[1]):
        if not k or C[i,k].max()<.95:k.append(i)
    X,Y=X[:,k],Y[:,k].astype(np.float32).astype(float);return Y/(np.abs(Y[:tr]).mean(0)+1e-9),tuple(int(p) for p in z['per']),tr,float(np.isnan(X[tr:]).mean())
def split(E,tr):cal=np.abs(E[tr//2:tr]);sg=cal.mean(0);ok=sg>1e-6;F=np.abs(E[:,ok])/sg[ok];return F,F[tr:]
def trimmed(E,tr,per,h):
    "JANET with the 10% trimmed mean as panel input, as in review/runs.py"
    F,A=split(E,tr);T,d=A.shape;W=min(500,T//3);k=tolerance(W,d);c=int(.1*d);x=np.sort(np.nan_to_num(F,nan=1.),1)[:,c:d-c].mean(1);v=rv.shared_scale(F,tr,per,h,x)[tr:];return rollq(kmax(A/v,k),W,.9,h)*v
def pack(Q,A,i,h):
    r={m:score(q,A,i) for m,q in Q.items()};b=r['static'];o={}
    for m,c in r.items():
        x=c['misses']>i['k'];o[m]={**{a:c[a] for a in('bad','repeat','longest','coverage')},'lag':float(x[h:][x[:-h]].mean()) if x[:-h].any() else 0.,'width':float(np.log(np.median(c['width']/b['width']))),'score':float(np.log(np.median(c['interval']/b['interval'])))}
    return o
def job(part,n,kd,h,oi):
    f=f'{n}__{kd}__h{h}__o{int(ORIGINS[oi]*100)}.pkl';p=os.path.join(OUT,part,f)
    if os.path.exists(p):return
    try:
        fill=0.
        if part=='L':Y,per,tr,fill=strict(n,ORIGINS[oi])
        else:Y,per,tr=load(n,ORIGINS[oi])
        t0=time.time();E=fc.ALL[kd](Y,per,tr,h,seed=oi);o={}
        if part in'UL':
            Q,A,i=radii(E,tr,per,h=h,only=[m for m in MAIN if part=='U' or m!='static_aci']);Q['janet_trim']=trimmed(E,tr,per,h);o['m']=pack(Q,A,i,h)
        else:o['m'],i=six(Y,E,per,tr,kd,h,oi)
        o['info']=dict(panel=n,forecaster=kd,h=h,origin=ORIGINS[oi],d=i['d'],k=i['k'],W=i['W'],T=len(Y),filled=fill,sec=time.time()-t0);pickle.dump(o,open(p+'.t','wb'));os.replace(p+'.t',p)
    except Exception as e:import traceback;print('FAIL',part,f,repr(e),traceback.format_exc()[-300:],flush=True)
def fit(F,z,x,W,h,kind='ridge',ref=100,keep=3000):
    "refit loop of the locked forecast with any inputs (last column: intercept)"
    g=np.full(len(z),z[:W//2].mean())
    for t in range(W//2,len(z),ref):
        e=t-h+1;s=slice(max(0,e-keep),e);a=F[s]
        if kind=='ridge':g[t:t+ref]=F[t:t+ref]@np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@z[s])
        else:
            import lightgbm as lgb;b=lgb.train(dict(objective='l2',num_leaves=31,learning_rate=.05,verbose=-1,num_threads=1,seed=0,deterministic=True),lgb.Dataset(a[:,:-1],z[s]),200);g[t:t+ref]=b.predict(F[t:t+ref][:,:-1],num_threads=1)
    return ph.finish(g,z,x,W,ref,keep,h)
def six(Y,E,per,tr,kd,h,oi):
    F,A=split(E,tr);T,d=A.shape;W=min(500,T//3);k=tolerance(W,d);i=dict(W=W,d=d,k=k,start=W+h-1);V=janet_scale(F,tr,per,h,panel=False)[tr:];s=kmax(A/V,k);z,X=ph.features(s,W,per,h);m=z[:W//2].mean()
    lag=lambda v,l,c:np.r_[np.full(l,c),v[:-l]];avg=lambda v,n,c:np.convolve(np.r_[np.full(n-1+h,c),v[:T-h]],np.ones(n)/n,'valid')[:T]
    F1,A1=split(fc.ALL[kd](Y,per,tr,1,seed=oi),tr);V1=janet_scale(F1,tr,per,1,panel=False)[tr:];s1=kmax(A1/V1,tolerance(W,A1.shape[1]));z1=ph.logs(s1,W);m1=z1[:W//2].mean()
    lng=[lag(z,l,m) for l in range(h+3,h+12)]+[avg(z,48,m),avg(z,168,m)];one=[lag(z1,l,m1) for l in(h,h+1,h+2)]+[avg(z1,24,m1)];c=lambda *g:np.column_stack([*g,X])
    G=dict(main=shared_forecast(s,W,per,h),ridge_check=fit(X,z,s,W,h),long=fit(c(*lng),z,s,W,h),fast=fit(X,z,s,W,h,ref=20,keep=1000),onestep=fit(c(*one),z,s,W,h),lgbm=fit(X,z,s,W,h,'lgbm'),lgbm_all=fit(c(*lng,*one),z,s,W,h,'lgbm'))
    assert np.allclose(G.pop('ridge_check'),G['main'],rtol=1e-8);R=lambda x:rollq(x,W,.9,h);Q={'static':np.broadcast_to(R(kmax(A,k)),A.shape),'janet_own':R(s)*V}
    for n,g in G.items():Q[n]=R(s/g)*g[:,None]*V
    return pack(Q,A,i,h),i
def timing(P):
    import json;o={}
    for n in P:
        Y,per,tr=load(n,.5);t=time.perf_counter();E=fc.ridge(Y,per,tr);r=dict(d=Y.shape[1],T=len(Y),stream=len(Y)-tr,forecaster=time.perf_counter()-t)
        fs={m:(lambda m=m:radii(E,tr,per,only=[m])) for m in['scp','aci','tod','tow','cojer','batchpi','wtqa','static','static_aci','janet_own','janet','main']};fs['janet_trim']=lambda:trimmed(E,tr,per,1);fs['preparation']=lambda:radii(E,tr,per,only=[])
        for m,f in fs.items():
            x=[]
            for _ in range(3):t=time.perf_counter();f();x.append(time.perf_counter()-t)
            r[m]=float(np.median(x))
        o[n]=r;print(n,{a:round(b,2) for a,b in r.items()},flush=True)
    return o
if __name__=='__main__':
    from joblib import Parallel,delayed;part=sys.argv[1];P=sys.argv[2].split(',') if len(sys.argv)>2 else {'U':NEW,'T':NEW}.get(part,STUDY+NEW);t=time.time()
    if part=='T':import json;os.makedirs(OUT,exist_ok=True);json.dump(timing(P),open(os.path.join(OUT,'timing.json' if len(sys.argv)<3 else 'timing_test.json'),'w'),indent=1);sys.exit()
    os.makedirs(os.path.join(OUT,part),exist_ok=True);J=[(part,n,k,h,o) for o in(2,0,1,3,4) for h in((6,) if part=='H' else (1,6)) for k in fc.ALL for n in P]
    Parallel(10,batch_size=1)(delayed(job)(*j) for j in J);print('DONE',part,len(J),'jobs',round(time.time()-t),'s; files',len([x for x in os.listdir(os.path.join(OUT,part)) if x.endswith('.pkl')]),flush=True)
