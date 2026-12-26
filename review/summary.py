"""Summary of the exploratory runs: per-panel means (results/review_panels.csv) and medians and tests (results/review_summary.json)."""
import os,sys,glob,json,pickle;import numpy as np,pandas as pd;from scipy.stats import wilcoxon,friedmanchisquare
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(H,'..','study'));import analyse as A,data
R=os.path.join(H,'..','results');L=[];I=[];X=[]
for f in sorted(glob.glob(os.path.join(R,'review','*.pkl'))):
    o=pickle.load(open(f,'rb'));i=o['info'];b=dict(panel=i['panel'],fc=i['forecaster'],h=i['h'],o=i['origin']);I.append(dict(b,d=i['d'],k=i['k'],W=i['W'],match=i.get('match'),sec=i['sec']))
    def add(e,g,t=.1):
        for m,v in g.items():L.append(dict(b,exp=e,m=m,target=t,**{c:v[c] for c in('bad','repeat','coverage','width','score')}))
    if i['forecaster']=='mlp':add('mlp',o['base']);continue
    add('base',o['base']);add('variants',o['variants'])
    if 'oos' in o:add('oos',o['oos'])
    for s,q in o.get('settings',{}).items():add(s,{m:v for m,v in q.items() if isinstance(v,dict)},q['target'])
    if 'region' in o:
        for m,v in o['region'].items():L.append(dict(b,exp='region',m=m,target=.1,**{c:v[c] for c in('bad','repeat','coverage','width','score','out','again')}))
        for m,v in o['base'].items():L.append(dict(b,exp='region',m=m,target=.1,**{c:v[c] for c in('bad','repeat','coverage','width','score')}))
    if 'literal' in o:X.append(dict(b,**{'lit_'+k:v for k,v in o['literal'].items()},shift=o['shift']['bad'],plain=o['shift']['plain'],naive=i['forecaster']=='naive'))
D=pd.DataFrame(L);I=pd.DataFrame(I);X=pd.DataFrame(X);D['cal']=np.nan
P=D.groupby(['exp','h','m','panel'])[['bad','repeat','coverage','width','score','target','out','again']].mean();P['cal']=(P.bad-P.target).abs();P.round(6).to_csv(os.path.join(R,'review_panels.csv'))
Z=dict(runs=int(len(I)),matched=int(I.match.fillna(False).sum()),compared=int(I.match.notna().sum()),med={},tests={});g=lambda e,h,m,c:P.loc[(e,h,m),c]
for (e,h,m),q in P.groupby(['exp','h','m']):
    s=q[['bad','repeat','coverage','out','again','cal']].median().to_dict();s.update(width=float(np.exp(q.width.median())),score=float(np.exp(q.score.median())),valid=int((q.bad<=q.target*1.25+1e-12).sum()),n=len(q),mean_bad=float(q.bad.mean()));Z['med'].setdefault(e,{}).setdefault(str(h),{})[m]=s
def tests(e,ref,h,ms,e2=None,cs=('cal','repeat','score')):
    T=[]
    for c in cs:
        for m in ms:
            a,b=g(e2 or 'base',h,ref,c).align(g(e,h,m,c),join='inner');x=b-a;T.append(dict(outcome=c,against=m,n=len(x),better=int((x>0).sum()),gain=float(x.median()),p=float(wilcoxon(x).pvalue)))
    for t,q in zip(T,A.holm([t['p'] for t in T])):t['holm']=float(q)
    return T
P=pd.concat([P,P.loc[['base']].query('m=="janet"').rename(index={'base':'variants'},level=0)]).sort_index()
Z['max_score']={m:float(np.exp(P.loc[('variants' if m!='main' else 'base',1,m),'score'].max())) for m in('janet','janet_median','janet_trim','janet_kth','main')}
for h in(1,6):
    Z['tests'][f'base_{h}']=tests('base','main',h,['scp','static','janet_own','janet'])
    Z['tests'][f'janet_{h}']=tests('variants','main',h,['janet','janet_median','janet_trim','janet_kth']);Z['tests'][f'other_{h}']=tests('variants','main',h,['selc_aci','own_series','own_series_fc','selc_forest']);Z['tests'][f'region_{h}']=tests('region','main',h,['ellipsoid','mdspci'],'region',('cal','score'))
    Z['tests'][f'mlp_{h}']=tests('mlp','main',h,['scp','static','janet_own','janet'],'mlp')
for e in sorted(set(D.exp)-{'base','variants','region','mlp'}):Z['tests'][e]=tests(e,'main',1,['scp','static','janet_own','janet'],e)
Z['literal']={k:float(v) for k,v in X.groupby('panel')[['lit_bad','lit_repeat','lit_infinite']].mean().median().items()};Z['literal'].update(max_inf=float(X.groupby('panel').lit_infinite.mean().max()),runs_inf=int((X.lit_infinite>0).sum()),runs=len(X))
q=X.groupby('panel')[['shift','plain']].mean();Z['shift']={n:{c:float(q.loc[[p for p in s if p in q.index],c].median()) for c in q} for n,s in dict(all=data.DISCOVERY+data.CONFIRMATION,discovery=data.DISCOVERY,confirmation=data.CONFIRMATION).items()}
# from the saved study results
S=A.load('study');Z['ranks']={};Z['friedman']={};Z['abs_first']={}
for h in(1,6):
    M=S[S.h==h].groupby(['m','panel'])[['bad','repeat','width','score']].mean()
    for c,v in dict(cal=(M.bad-.1).abs(),repeat=M['repeat'],score=M.score).items():
        u=v.unstack('m')[A.RANK];Z['ranks'].setdefault(str(h),{})[c]=u.rank(axis=1).mean().to_dict();f=friedmanchisquare(*[u[m] for m in u]);Z['friedman'].setdefault(str(h),{})[c]=dict(chi2=float(f.statistic),p=float(f.pvalue))
    w=M.width.unstack('m');Z.setdefault('width_scp',{})[str(h)]={m:float(np.exp((w[m]-w['scp']).median())) for m in w}
    a=S[S.h==h].assign(a=lambda t:(t.bad-.1).abs()).groupby(['m','panel']).a.mean().unstack('m');Z['abs_first'][str(h)]={m:dict(median=float(a[m].median()),better=int((a[m]>a['main']).sum()),p=float(wilcoxon(a[m]-a['main'],alternative='greater').pvalue) if m!='main' else None) for m in A.RANK}
json.dump(Z,open(os.path.join(R,'review_summary.json'),'w'),indent=1);print(Z['runs'],'runs;',Z['matched'],'of',Z['compared'],'equal to the saved study runs')
if __name__=='__main__' and len(sys.argv)>1:
    for e in Z['med']:
        for h in Z['med'][e]:
            for m,s in Z['med'][e][h].items():print(e,h,m,*(f"{c}={s[c]:.3f}" for c in('bad','repeat','coverage','width','score','out','again') if s[c]==s[c]),f"valid {s['valid']}/{s['n']}")
    for k,T in Z['tests'].items():
        for t in T:print(k,t['outcome'],t['against'],f"{t['better']}/{t['n']}",f"{t['gain']:.4f}",f"p={t['p']:.2g} holm={t['holm']:.2g}")
    for k in('literal','shift','ranks','friedman','width_scp','abs_first'):print(k,json.dumps(Z[k]))
