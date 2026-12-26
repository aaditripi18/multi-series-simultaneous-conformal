"""Section S and the lag-h repeats of section H, from the saved study results. Writes ../results/strengthen_stats.json."""
import os,sys,glob,json,pickle;import numpy as np,pandas as pd;from scipy.stats import binomtest
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(H,'..','study'));import analyse as A
D=A.load('study');R=10000;g=np.random.default_rng(0);O={}
def boot(x,ix):return np.percentile(np.median(x[ix],1) if isinstance(ix,np.ndarray) else np.array([np.median(x[i]) for i in ix]),[2.5,97.5]).tolist()
for h in(1,6):
    M=D[D.h==h].groupby(['m','panel'])[['bad','repeat','width','score']].mean();P=list(M.loc['main'].index);n=len(P);src=np.array([A.SRC.get(p,p) for p in P]);S=sorted(set(src));w=[np.flatnonzero(src==s) for s in S]
    ix=g.integers(0,n,(R,n));cl=[np.concatenate([w[j] for j in g.integers(0,len(S),len(S))]) for _ in range(R)];o=O[str(h)]=dict(median={},tests=[])
    for m in A.RANK:
        for c in('bad','repeat','width','score'):
            x=M.loc[m][c][P].values;f=np.exp if c in('width','score') else (lambda v:v);o['median'].setdefault(m,{})[c]=dict(value=float(f(np.median(x))),panel=[float(f(v)) for v in boot(x,ix)],source=[float(f(v)) for v in boot(x,cl)])
    e=(M.bad-.1).abs().unstack('m').loc[P];rp=M['repeat'].unstack('m').loc[P];sc=M.score.unstack('m').loc[P];X=[('calibration error',m,e[m]-e['main']) for m in A.P1]+[('repeated bad steps',m,rp[m]-rp['main']) for m in A.P2]+[('interval score',m,sc[m]-sc['main']) for m in A.P2];sg=g.choice([-1.,1.],(R,n))
    for a,m,x in X:
        x=x.values;z=x[x!=0];o['tests'].append(dict(outcome=a,against=m,better=int((x>0).sum()),median=float(np.median(x)),ci=boot(x,ix),ci_source=boot(x,cl),mean=float(x.mean()),wilcoxon=float(A.wil(x)),permutation=float((1+(sg@x/n>=x.mean()-1e-15).sum())/(R+1)),sign=float(binomtest(int((z>0).sum()),len(z),alternative='greater').pvalue)))
    for k in('wilcoxon','permutation','sign'):
        for t,q in zip(o['tests'],A.holm([t[k] for t in o['tests']])):t[k+'_holm']=float(q)
L=[]
for f in glob.glob(os.path.join(H,'..','results','study','*.pkl')):
    r=pickle.load(open(f,'rb'));i=r['info']
    for m in('scp','static','janet_own','janet','main'):
        x=r[m]['misses']>i['k'];h=i['h'];L.append(dict(panel=i['panel'],h=h,m=m,lag=x[h:][x[:-h]].mean() if x[:-h].any() else 0.,one=x[1:][x[:-1]].mean() if x[:-1].any() else 0.))
L=pd.DataFrame(L).groupby(['h','m','panel'])[['lag','one']].mean();O['lag']={str(h):{m:{c:float(L.loc[(h,m)][c].median()) for c in L} for m in('scp','static','janet_own','janet','main')} for h in(1,6)}
O['lag_better']={m:int((L.loc[(6,m)].lag>L.loc[(6,'main')].lag).sum()) for m in('scp','static','janet_own','janet')}
json.dump(O,open(os.path.join(H,'..','results','strengthen_stats.json'),'w'),indent=1)
if __name__=='__main__':
    for h in('1','6'):
        for m in('scp','static','janet_own','janet','main'):print(h,m,{c:(round(v['value'],3),np.round(v['panel'],3).tolist(),np.round(v['source'],3).tolist()) for c,v in O[h]['median'][m].items()})
        for t in O[h]['tests']:print(h,t['outcome'][:11],t['against'],t['better'],round(t['median'],4),np.round(t['ci'],4),np.round(t['ci_source'],4),*(f"{k[:4]} {t[k+'_holm']:.2g}" for k in('wilcoxon','permutation','sign')))
    print(json.dumps(O['lag']),O['lag_better'])
