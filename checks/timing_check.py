"""Time of SELC against JANET (own) on the ten further panels, 25 alternating repeats, so that load on the machine hits both alike.
python checks/timing_check.py results/timing_check.json"""
import os,sys,time,json,numpy as np;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','strengthen'));import runs as r
from methods import *
o={}
for n in r.NEW:
    Y,per,tr=r.load(n,.5);E=r.fc.ridge(Y,per,tr);x={m:[] for m in('janet_own','main','forecast')}
    F,A=r.split(E,tr);T,d=A.shape;W=min(500,T//3);k=tolerance(W,d);V=janet_scale(F,tr,per,1,panel=False)[tr:];s=kmax(A/V,k)
    for i in range(25):
        for m in(('janet_own','main') if i%2 else ('main','janet_own')):t=time.perf_counter();r.radii(E,tr,per,only=[m]);x[m].append(time.perf_counter()-t)
        t=time.perf_counter();shared_forecast(s,W,per,1);x['forecast'].append(time.perf_counter()-t)
    o[n]={m:[float(np.median(v)),float(min(v)),float(np.quantile(v,.25)),float(np.quantile(v,.75))] for m,v in x.items()};D=np.array(x['main'])-np.array(x['janet_own']);o[n]['paired']=float(np.median(D))
    print(n,{m:[round(1000*a,1) for a in v] if isinstance(v,list) else round(1000*v,1) for m,v in o[n].items()},flush=True)
for m in('janet_own','main','forecast'):print(m,'median of panel medians',round(1000*np.median([v[m][0] for v in o.values()]),2),'of minima',round(1000*np.median([v[m][1] for v in o.values()]),2))
json.dump(o,open(sys.argv[1],'w'),indent=1)
