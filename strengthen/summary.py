"""Medians and tests of the runs of PLAN.md (U, L, H). Writes ../results/strengthen_panels.csv and ../results/strengthen_summary.json."""
import os,sys,glob,json,pickle;import numpy as np,pandas as pd;from scipy.stats import wilcoxon
HD=os.path.dirname(os.path.abspath(__file__));R=os.path.join(HD,'..','results');sys.path.insert(0,os.path.join(HD,'..','study'));import analyse as A,data
NEW='uscrn_solar canada_flow groundwater dwd_humidity taxi nyc311 smhi_flow stocks ember_price ieso_gen'.split();STUDY=data.DISCOVERY+data.CONFIRMATION;C=['bad','repeat','lag','longest','coverage','width','score']
f=os.path.join(R,'strengthen_runs.csv.gz')
if os.path.isdir(os.path.join(R,'strengthen')):
    r=[]
    for p in sorted(glob.glob(os.path.join(R,'strengthen','[ULH]','*.pkl'))):
        o=pickle.load(open(p,'rb'));i=o['info']
        if i['panel'] in NEW+STUDY:r+=[dict(part=os.path.basename(os.path.dirname(p)),**{k:i[k] for k in('panel','forecaster','h','origin','T','d','k','W','filled')},m=m,**{c:v[c] for c in C}) for m,v in o['m'].items()]
    D=pd.DataFrame(r);D.to_csv(f,index=False,compression=dict(method='gzip',mtime=0))
D=pd.read_csv(f,float_precision='round_trip');n=D.groupby(['part','panel']).apply(lambda x:x[['forecaster','h','origin']].drop_duplicates().shape[0],include_groups=False);want=dict(U=40,L=40,H=20);miss=[k for k,v in n.items() if v!=want[k[0]]]
P=D.groupby(['part','h','m','panel'])[C].mean();P['cal']=(P.bad-.1).abs();P.round(6).to_csv(os.path.join(R,'strengthen_panels.csv'));Z=dict(runs={p:int(n[p].sum()) for p in n.index.levels[0]},incomplete=miss,med={},tests={})
def med(Q):
    s={c:float(Q[c].median()) for c in C+['cal']};s.update(width=float(np.exp(Q.width.median())),score=float(np.exp(Q.score.median())),valid=int((Q.bad<=.125).sum()),n=len(Q),mean_bad=float(Q.bad.mean()),max_score=float(np.exp(Q.score.max())),max_bad=float(Q.bad.max()));return s
def tests(part,h,pan,L,alt='two-sided',ref='main'):
    T=[]
    for c,m in L:
        x=(P.loc[(part,h,m)][c]-P.loc[(part,h,ref)][c]).loc[pan];T.append(dict(outcome=c,against=m,n=len(x),better=int((x>0).sum()),gain=float(x.median()),effect=A.rb(x.values),p=float(wilcoxon(x,alternative=alt).pvalue) if (x!=0).any() else 1.))
    for t,q in zip(T,A.holm([t['p'] for t in T])):t['holm']=float(q)
    return T
S={'U':[('new',NEW)],'L':[('study',STUDY),('new',NEW)],'H':[('study',STUDY),('new',NEW)]}
JT=['static','static_aci','janet_own','janet','janet_trim'];V=['long','fast','onestep','lgbm','lgbm_all']
for part,G in S.items():
    if part not in Z['runs']:continue
    for nm,pan in G:
        for h in((6,) if part=='H' else (1,6)):
            k=f'{part}_{nm}_{h}';have=[p for p in pan if p in P.loc[(part,h,'main')].index]
            if len(have)<len(pan):continue
            Z['med'][k]={m:med(P.loc[(part,h,m)].loc[pan]) for m in P.loc[(part,h)].index.get_level_values(0).unique()}
            if part=='U':Z['tests'][k]=tests(part,h,pan,[('cal','scp')]+[(c,m) for c in('repeat','score') for m in JT])
            if part=='L':Z['tests'][k]=tests(part,h,pan,[('cal','scp')]+[(c,m) for c in('repeat','score') for m in('static','janet_own','janet')],'greater')
            if part=='H':Z['tests'][k]=[dict(t,better=t['n']-t['better']-0,gain=-t['gain'],effect=-t['effect']) for t in tests(part,h,pan,[(c,m) for c in('repeat','score') for m in V])]   # here 'better' counts panels on which the variant has the lower value
if 'U' in Z['runs']:   # validity condition of the study, and the lag-h repeats
    Z['valid']={str(h):dict(panels=int((P.loc[('U',h,'main')].bad<=.125).sum()),mean=float(P.loc[('U',h,'main')].bad.mean())) for h in(1,6)}
if 'L' in Z['runs']:   # the same seven tests on the study's own runs, and what the training-only rules changed
    s=A.load('study');q=s.groupby(['h','m','panel'])[['bad','repeat','score']].mean();q['cal']=(q.bad-.1).abs()
    for h in(1,6):
        T=[]
        for c,m in [('cal','scp')]+[(c,m) for c in('repeat','score') for m in('static','janet_own','janet')]:x=q.loc[(h,m)][c]-q.loc[(h,'main')][c];T.append(dict(outcome=c,against=m,n=len(x),better=int((x>0).sum()),gain=float(x.median()),p=float(A.wil(x.values))))
        for t,a in zip(T,A.holm([t['p'] for t in T])):t['holm']=float(a)
        Z['tests'][f'study_{h}']=T;Z['med'][f'study_{h}']={m:{c:float((np.exp if c=='score' else float)(q.loc[(h,m)][c].median())) for c in('bad','repeat','score')} for m in('scp','static','janet_own','janet','main')}
        y=(P.loc[('L',h,'main')].loc[STUDY]-q.loc[(h,'main')].loc[STUDY])[['bad','repeat','score']].abs();Z.setdefault('shift',{})[str(h)]={c:dict(median=float(y[c].median()),max=float(y[c].max()),panel=y[c].idxmax()) for c in y}
    L=D[(D.part=='L')&(D.m=='main')&(D.h==1)];Z['series']={p:dict(d=[int(x.d.min()),int(x.d.max())],filled=float(x.filled.mean())) for p,x in L.groupby('panel')}
json.dump(Z,open(os.path.join(R,'strengthen_summary.json'),'w'),indent=1)
if __name__=='__main__':
    print(Z['runs'],'incomplete',miss,Z.get('valid'),Z.get('shift'))
    for k,v in Z['med'].items():
        for m,s in v.items():print(k,m,*(f'{c}={s[c]:.3f}' for c in('bad','repeat','lag','coverage','width','score','max_score','max_bad') if c in s),s.get('valid'))
    for k,T in Z['tests'].items():
        for t in T:print(k,t['outcome'],t['against'],f"{t['better']}/{t['n']}",f"{t['gain']:.4f}",f"p={t['p']:.2g} holm={t['holm']:.2g}")
    if 'series' in Z:print(Z['series'])
