"""Full study runner. Refuses to start until PROTOCOL.md is locked (LOCK.txt present and every hash correct).
python run_study.py            all jobs, resumable
Output: ../results/study/{panel}__{forecaster}__h{h}__o{origin}.pkl"""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,time,pickle,hashlib
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE)
ORIGINS=(.40,.45,.50,.55,.60);HORIZONS=(1,6);OUT=os.path.join(HERE,'..','results','study')
def check_lock():
    p=os.path.join(HERE,'..','LOCK.txt')
    if not os.path.exists(p):sys.exit('PROTOCOL.md is not locked: LOCK.txt is missing. Nothing was run.')
    bad=[]
    for l in open(p,encoding='utf8'):
        if l.strip() and l[0]!='#':
            h,f=l.split(maxsplit=1);q=os.path.join(HERE,'..',f.strip().lstrip('*'))
            if not os.path.exists(q) or hashlib.sha256(open(q,'rb').read()).hexdigest()!=h:bad.append(f.strip())
    if bad:sys.exit('Locked files changed: '+', '.join(bad))
def job(n,kd,h,oi):
    import data,forecasters as f;from methods import radii,score,METHODS
    p=os.path.join(OUT,f'{n}__{kd}__h{h}__o{int(ORIGINS[oi]*100)}.pkl')
    if os.path.exists(p):return
    t=time.time()
    try:
        Y,per,tr=data.load(n,ORIGINS[oi]);E=f.ALL[kd](Y,per,tr,h,seed=oi);Q,A,i=radii(E,tr,per,h=h);o={m:score(Q[m],A,i) for m in METHODS};o['info']=dict(i,panel=n,forecaster=kd,h=h,origin=ORIGINS[oi],sec=time.time()-t);pickle.dump(o,open(p+'.t','wb'));os.replace(p+'.t',p);print(n,kd,h,ORIGINS[oi],round(time.time()-t),flush=True)
    except Exception as e:print('FAIL',n,kd,h,ORIGINS[oi],repr(e),flush=True)
if __name__=='__main__':
    check_lock();import data,forecasters as f;from joblib import Parallel,delayed;os.makedirs(OUT,exist_ok=True)
    J=[(n,k,h,o) for o in range(len(ORIGINS)) for h in HORIZONS for k in f.ALL for n in data.DISCOVERY+data.CONFIRMATION];print(len(J),'jobs',flush=True);Parallel(8,batch_size=1)(delayed(job)(*j) for j in J);print('ALL DONE')
