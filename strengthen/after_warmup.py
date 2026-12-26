"""Rates of the study methods on the steps whose calibration window no longer contains ratios of the warm-up (note in PLAN.md). Uses the saved misses only."""
import os,sys,glob,json,pickle;import numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));L=[]
for f in glob.glob(os.path.join(H,'..','results','study','*.pkl')):
    r=pickle.load(open(f,'rb'));i=r['info']
    for m in('scp','static','janet_own','janet','main'):
        b=r[m]['misses']>i['k'];x=b[i['W']:];q=lambda v:v[1:][v[:-1]].mean() if v[:-1].any() else 0.;L.append(dict(panel=i['panel'],h=i['h'],m=m,all=b.mean(),late=x.mean(),all_repeat=q(b),late_repeat=q(x),share=len(x)/len(b),n=len(x)))
D=pd.DataFrame(L);P=D.groupby(['h','m','panel'])[['all','late','all_repeat','late_repeat','share','n']].mean();O={str(h):{m:{**{c:float(P.loc[(h,m)][c].median()) for c in P},'max_late':float(P.loc[(h,m)].late.max()),'valid_late':int((P.loc[(h,m)].late<=.125).sum())} for m in('scp','static','janet_own','janet','main')} for h in(1,6)}
json.dump(O,open(os.path.join(H,'..','results','strengthen_warmup.json'),'w'),indent=1)
for h in O:
    for m in O[h]:print(h,m,{k:round(v,3) for k,v in O[h][m].items()})
