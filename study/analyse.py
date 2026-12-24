"""Registered analysis. python analyse.py study | dev. Unit of analysis: panel (mean over forecasters and origins)."""
import sys,os,glob,pickle,itertools,numpy as np,pandas as pd;from scipy.stats import wilcoxon,friedmanchisquare,rankdata,studentized_range
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);import data
SRC={**{p:'usgs' for p in('usgs_or','usgs_pa','usgs_co')},**{p:'aqs' for p in('aqs_42101','aqs_42602','aqs_WIND','aqs_44201','aqs_88101')},'METR-LA':'dcrnn','PEMS-BAY':'dcrnn','opsd_load':'opsd','opsd_res':'opsd','bdg_elec':'bdg','bdg_chw':'bdg'}
P1=['scp','aci','tod','tow','cojer','batchpi','wtqa'];P2=['static','janet_own','janet'];RANK=P1+P2+['static_aci','main'];ALPHA=.01
def load(kind):
    r=[]
    for f in sorted(glob.glob(os.path.join(HERE,'..','results','study' if kind=='study' else 'dev_study','*.pkl'))):
        b=os.path.basename(f)[:-4].split('__');o=pickle.load(open(f,'rb'));s=o['static']
        for m,v in o.items():
            if isinstance(v,dict) and 'bad' in v:r.append(dict(panel=b[0],fc=b[1],h=int(b[2].lstrip('h')),origin=b[3] if len(b)>3 else 'o50',m=m,bad=v['bad'],repeat=v['repeat'],longest=v['longest'],coverage=v['coverage'],worst=v['worst'],width=np.log(np.median(v['width']/s['width'])),score=np.log(np.median(v['interval']/s['interval']))))
    return pd.DataFrame(r)
def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);a=np.empty(len(p));c=0
    for i,j in enumerate(o):c=max(c,(len(p)-i)*p[j]);a[j]=min(c,1)
    return a
def rb(x):
    x=x[x!=0];k=rankdata(abs(x));return float((k[x>0].sum()-k[x<0].sum())/k.sum()) if len(x) else 0.
def wil(x):return wilcoxon(x,alternative='greater').pvalue if (x!=0).any() else 1.
def tests(D,unit='panel'):
    "x > 0 means the main method is better"
    G=D.groupby(["m",unit]);B=G["bad"].mean();e=(B-.10).abs().unstack('m');rp=G['repeat'].mean().unstack('m');sc=G['score'].mean().unstack('m');R=[]
    for m in P1:R.append(('calibration error',m,e[m]-e['main']))
    for m in P2:R.append(('repeated bad steps',m,rp[m]-rp['main']))
    for m in P2:R.append(('interval score',m,sc[m]-sc['main']))
    T=pd.DataFrame([dict(outcome=a,against=m,better=f'{int((x>0).sum())}/{len(x)}',median_gain=x.median(),effect=rb(x.values),p=wil(x.values)) for a,m,x in R]);T['holm']=holm(T.p);T['supported']=(T.holm<ALPHA)&(T.median_gain>0);return T
def friedman(D,col):
    X=D.groupby(['m','panel'])[['bad','score']].mean();X=((X.bad-.1).abs() if col=='calibration error' else X.score).unstack('m')[RANK];r=X.rank(axis=1).mean().sort_values();n,k=X.shape;q=studentized_range.ppf(.95,k,np.inf)/np.sqrt(2);p=friedmanchisquare(*[X[c] for c in X]).pvalue
    print(f'\nFriedman, {col}: p = {p:.2e}, {n} panels, {k} methods, Nemenyi critical difference {q*np.sqrt(k*(k+1)/(6*n)):.2f}');print(r.round(2).to_string())
if __name__=='__main__':
    kind=sys.argv[1];D=load(kind);pd.set_option('display.width',200);exp=(data.DISCOVERY+data.CONFIRMATION) if kind=='study' else data.DEV
    n=D.groupby('panel').apply(lambda x:x[['fc','h','origin']].drop_duplicates().shape[0]);want=40 if kind=='study' else 8;miss=[p for p in exp if n.get(p,0)!=want];print('panels',D.panel.nunique(),'of',len(exp),'incomplete',miss)
    if kind=='study' and miss:sys.exit('Study incomplete: no test is computed.')
    H=D[D.h==1];print('\nMedians over panels, h = 1');M=H.groupby(['m','panel'])[['bad','repeat','longest','coverage','worst','width','score']].mean();S=M.groupby('m').median();S[['width','score']]=np.exp(S[['width','score']]);S['mean_bad']=M.bad.groupby('m').mean();S['valid']=(M.bad<=.125).groupby('m').sum();print(S.round(3).to_string())
    b=M.bad['main'];v=(b<=.125).mean()>=.8 and b.mean()<=.115;print(f'\nV  validity of main: {(b<=.125).sum()}/{len(b)} panels at 12.5% or less, mean {b.mean():.4f}:','PASS' if v else 'FAIL')
    T=tests(H);print('\nPrimary tests, one family, Holm, level',ALPHA);print(T.round(5).to_string());ok=lambda o,m:bool(T[(T.outcome==o)&T.against.isin(m)].supported.all())
    print('\nC1 better calibrated than all seven interval methods without whole-step control:','SUPPORTED' if v and ok('calibration error',P1) else 'NOT SUPPORTED')
    for c,m,t in(('C2','static','static whole-step calibration'),('C3','janet_own','JANET, own history'),('C4','janet','JANET, own and panel history')):
        a,b_=ok('repeated bad steps',[m]),ok('interval score',[m]);print(c,'against',t,': repeats','SUPPORTED' if a else 'NOT SUPPORTED','| interval score','SUPPORTED' if b_ else 'NOT SUPPORTED','| claim','SUPPORTED' if v and a and b_ else 'NOT SUPPORTED')
    for c in('calibration error','interval score'):friedman(H,c)
    if kind=='study':
        print('\nSensitivity: one value per data source');print(tests(H.assign(source=H.panel.map(lambda p:SRC.get(p,p))).groupby(['m','source','panel'],as_index=False)[['bad','repeat','score']].mean(),'source').round(5).to_string())
        for nm,s in(('discovery',data.DISCOVERY),('confirmation',data.CONFIRMATION)):print('\nSensitivity:',nm,'panels only');print(tests(H[H.panel.isin(s)]).round(5).to_string())
    print('\nSecondary: h = 6');print(tests(D[D.h==6]).round(5).to_string());print('\nSecondary: by forecaster, median bad-step rate and interval score of main');print(H[H.m.isin(['main','janet','janet_own','static'])].groupby(['fc','m'])[['bad','repeat','score']].median().round(3).to_string())
