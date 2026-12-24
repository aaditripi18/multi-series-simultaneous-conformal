# run from the repository root: python panels/build_discovery.py nn5 usgs_or ...
# builds one T x d panel per source. Rules, same for all: hourly or daily steps, series with <5% missing, last value carried forward, constant series dropped, at most 500 series (fixed seed), near-duplicates dropped (correlation of changes >=0.95 in the first half), last 12000 steps, T>=750, d>=20
import numpy as np,pandas as pd,zipfile,sys,os
D='data_raw/ts/';Z=D+'z/';O=D+'P/';os.makedirs(O,exist_ok=True)
def save(nm,Y,per,src):
    Y=np.asarray(Y,float);m=np.isnan(Y).mean(0)<.05;Y=pd.DataFrame(Y[:,m]).ffill().bfill().values[-12000:];Y=Y[:,Y[:len(Y)//4].std(0)>1e-9]
    if Y.shape[1]>500:Y=Y[:,np.sort(np.random.default_rng(5).choice(Y.shape[1],500,replace=False))]
    C=np.nan_to_num(np.corrcoef(np.diff(Y[:len(Y)//2],axis=0).T));keep=[]
    for i in range(Y.shape[1]):
        if not keep or C[i,keep].max()<.95:keep.append(i)
    n0=Y.shape[1];Y=Y[:,keep];print(nm,'near-duplicates dropped',n0-len(keep));T,d=Y.shape;ok=T>=750 and d>=20
    if ok:np.savez_compressed(O+nm+'.npz',Y=Y.astype(np.float32),per=np.array(per),src=src)
    print(nm,Y.shape,'kept' if ok else 'TOO SMALL',flush=True)
def tsf(f,agg=1,maxs=10**9):
    z=zipfile.ZipFile(Z+f);o={}
    with z.open(z.namelist()[0]) as h:
        i=0
        for l in h:
            l=l.decode('latin1')
            if l[0] in'@#\r\n':continue
            i+=1
            a=l.rstrip().split(':');v=np.array(a[-1].replace('?','nan').split(','),np.float32)
            if agg>1:n=len(v)//agg*agg;v=v[:n].reshape(-1,agg).mean(1)
            o[a[0]]=pd.Series(v,pd.Timestamp(a[-2].replace(' ',' ').rsplit(' ',1)[0])+pd.to_timedelta(np.arange(len(v)),'h' if FQ=='h' else 'D'))
    return o
def common(o):
    "calendar window in which most series are observed"
    X=pd.DataFrame(o);n=X.notna().sum(axis=1);return X[n>=.6*n.max()].values
def aqs(p):
    h=pd.concat([c[c.columns] for c in pd.read_csv(Z+f'aqs_{p}.zip',usecols=['State Code','County Code','Site Num','Parameter Code','POC','Date GMT','Time GMT','Sample Measurement'],dtype=str,chunksize=2000000)])
    if p=='WIND':h=h[h['Parameter Code']=='61103']
    h['t']=pd.to_datetime(h['Date GMT']+' '+h['Time GMT']);h['k']=h['State Code']+h['County Code']+h['Site Num'];h['v']=h['Sample Measurement'].astype(float);h=h.sort_values('POC').drop_duplicates(['k','t'])
    return h.pivot(index='t',columns='k',values='v').asfreq('h').values
def usgs(s):
    o={}
    r=[l.rstrip('\n').split('\t') for l in open(Z+f'usgs_{s}.rdb',encoding='latin1') if l.startswith('USGS')]
    d=pd.DataFrame([(a[1],a[2],a[3]) for a in r if len(a)>3],columns=['k','t','v']);d['v']=pd.to_numeric(d.v,errors='coerce');d['t']=pd.to_datetime(d.t);return d.drop_duplicates(['k','t']).pivot(index='t',columns='k',values='v').asfreq('D').values
H=(24,168);W=(7,)
def go(nm):
    global FQ;FQ='h'
    if nm=='pedestrian':save(nm,common(tsf('pedestrian.zip')),H,'monash')
    if nm=='london':save(nm,common(tsf('london.zip',2)),H,'monash')
    if nm=='nn5':FQ='D';save(nm,common(tsf('nn5.zip')),W,'monash')
    if nm=='webtraffic':FQ='D';save(nm,common(tsf('webtraffic.zip')),W,'monash')
    if nm=='beijing':save(nm,bj(),(24,),'uci')
    if nm in('opsd_load','opsd_res'):
        c=pd.read_csv(Z+'opsd.csv',nrows=1).columns;k=[x for x in c if (x.endswith('load_actual_entsoe_transparency') if nm=='opsd_load' else x.endswith(('wind_onshore_generation_actual','solar_generation_actual')))]
        save(nm,pd.read_csv(Z+'opsd.csv',usecols=k).values[-14000:-2000],H if nm=='opsd_load' else (24,),'opsd')
    if nm.startswith('aqs_'):save(nm,aqs(nm[4:]),(24,),'epa')
    if nm.startswith('usgs_'):save(nm,usgs(nm[5:]),W,'usgs')
    if nm=='meteo':save(nm,np.load(D+'meteo_wind.npy'),(24,),'era5')
    if nm in('METR-LA','PEMS-BAY'):
        X=pd.read_csv(Z+nm+'.csv',index_col=0).values.astype(float);X[X==0]=np.nan;n=len(X)//12*12;import warnings;warnings.simplefilter('ignore');save(nm,np.nanmean(X[:n].reshape(-1,12,X.shape[1]),1),H,'caltrans')
def bj():
    import io;z=zipfile.ZipFile(Z+'beijing.zip');n=[x for x in z.namelist() if x.endswith('.zip')][0];y=zipfile.ZipFile(io.BytesIO(z.read(n)));o=[]
    for f in sorted(x for x in y.namelist() if x.endswith('.csv')):
        d=pd.read_csv(y.open(f));o.append(d[['PM2.5','PM10','SO2','NO2','CO','O3']].values)
    return np.concatenate(o,1)
if __name__=='__main__':
    for n in sys.argv[1:]:
        try:go(n)
        except Exception as e:print(n,'ERROR',repr(e)[:200],flush=True)
