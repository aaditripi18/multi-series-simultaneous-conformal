"""Tables of the exploratory diagnostics (see PLAN.md): prints them and writes ../results/posthoc_summary.json."""
import os,glob,pickle,json,sys;import numpy as np,pandas as pd;from scipy.stats import spearmanr,wilcoxon
H=os.path.dirname(os.path.abspath(__file__));RES=os.path.join(H,'..','results')
if os.path.isdir(os.path.join(RES,'posthoc')):   # per-run files written by diagnostics.py
    r=[]
    for f in glob.glob(os.path.join(RES,'posthoc','*.pkl')):
        o=pickle.load(open(f,'rb'));i=o.pop('info');r+=[dict(panel=i['panel'],forecaster=i['forecaster'],h=i['h'],origin=i['origin'],forecast=m,same_ridge=i['same_ridge'],**q) for m,q in o.items()]
    D=pd.DataFrame(r)
else:D=pd.read_csv(os.path.join(RES,'posthoc_runs.csv.gz'),float_precision='round_trip')
c=D[D.forecast.isin(['none','ridge'])];bad=sorted({f'{x.panel}__{x.forecaster}__h{x.h}__{x.origin}' for x in c.itertuples() if not(str(x.match)=='True' and x.same_ridge)})
D=D.rename(columns=dict(forecast='g')).drop(columns=['match','same_ridge','zero','forecaster'],errors='ignore');M=D.groupby(['h','g','panel']).mean(numeric_only=True);out=dict(runs=len(D)//5,mismatches=bad,D1={},D2={},tests={})
def holm(p):
    p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));c=0
    for i,j in enumerate(o):c=max(c,(len(p)-i)*p[j]);a[j]=min(c,1)
    return a
sp=lambda a,b:[round(float(x),4) if j==0 else float(x) for j,x in enumerate(spearmanr(a,b))]
for h in(1,6):
    if h not in D.h.values:continue
    s,n=M.loc[(h,'ridge')],M.loc[(h,'none')];ex=s.bad-.1
    out['D1'][h]=dict(across={m:dict(excess=sp(s[m],ex),abs_excess=sp(s[m],ex.abs()),repeat=sp(s[m],s['repeat'])) for m in('disp','persist')},within={m:sp(n[m]-s[m],n['repeat']-s['repeat']) for m in('disp','persist')},medians={g:{m:float(M.loc[(h,g)][m].median()) for m in('disp','persist','repeat','bad')} for g in('none','ridge')},falls={m:int((n[m]>s[m]).sum()) for m in('disp','persist','repeat')})
    out['D2'][h]={g:dict({m:float(M.loc[(h,g)][m].median()) for m in('bad','repeat','score','rmse','train','sec','disp','persist')},valid=int((M.loc[(h,g)].bad<=.125).sum())) for g in('none','ridge','ewma','median','lgbm')}
    for g in out['D2'][h]:out['D2'][h][g]['score']=float(np.exp(out['D2'][h][g]['score']))
    T=[]
    for m in('repeat','score'):
        for g in('none','ewma','median','lgbm'):
            d=(M.loc[(h,g)][m]-s[m]);T.append(dict(outcome=m,against=g,better=int((d>0).sum()),gain=float(d.median()),p=float(wilcoxon(d).pvalue)))
    for t,a in zip(T,holm([t['p'] for t in T])):t['holm']=float(a)
    out['tests'][h]=T
json.dump(out,open(os.path.join(H,'..','results','posthoc_summary.json'),'w'),indent=1)
M.to_csv(os.path.join(H,'..','results','posthoc_panels.csv'))
print(json.dumps(out,indent=0) if len(sys.argv)<2 else 'ok')
