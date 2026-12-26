"""Builds the panels of PLAN.md with the unchanged save() rule of the study, and stores the unfiltered tables for section L.
python build_panels.py new KEY ...   new panels:   ../data_raw/ts/PU/KEY.npz  and ../data_raw/ts/RAW/KEY.npz
python build_panels.py raw KEY ...   study panels: ../data_raw/ts/RAW/KEY.npz, and checks that the study rule gives back the locked panel exactly"""
import sys,os,glob,json,io,zipfile,warnings;warnings.simplefilter('ignore');import numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.join(H,'..');os.chdir(ROOT)
for p in('pilot','panels'):
    if os.path.isdir(p):sys.path.insert(0,p)
if os.path.isdir('pilot'):import cacheI,cacheJ
else:import build_discovery as cacheI,build_confirmation as cacheJ
U='data_raw/ts/U/';RAW='data_raw/ts/RAW/';OUT='data_raw/ts/PU/';[os.makedirs(x,exist_ok=True) for x in(RAW,OUT)];HR=(24,168);rule=cacheI.save
def keep(nm,Y,per,src):
    Y=np.asarray(Y,float);np.savez_compressed(RAW+nm+'.npz',Y=Y,per=np.array(per),src=src);cacheI.O=OUT if NEW else 'data_raw/ts/CHECK/';os.makedirs(cacheI.O,exist_ok=True);rule(nm,Y,per,src)
piv=cacheJ.piv
def uscrn_solar():
    o={}
    for f in sorted(glob.glob(U+'crn_2022_*.txt')):
        s=f.replace('\\','/').split('crn_2022_')[1];a=[]
        for y in(2022,2023):
            d=pd.read_csv(U+f'crn_{y}_{s}',sep=r'\s+',header=None,usecols=[1,2,13],dtype={1:str,2:str});v=d[13].astype(float).where(lambda x:x>-9000);a.append(pd.Series(v.values,pd.to_datetime(d[1]+d[2],format='%Y%m%d%H%M')))
        o[s[:-4]]=pd.concat(a).groupby(level=0).first()
    keep('uscrn_solar',pd.DataFrame(o).asfreq('h').values,(24,),'ncei')
def canada_flow():
    o={}
    for f in sorted(glob.glob(U+'can_*.csv')):
        try:d=pd.read_csv(f)
        except pd.errors.EmptyDataError:continue
        if len(d)>100:o[f[-11:-4]]=pd.Series(pd.to_numeric(d.DISCHARGE,errors='coerce').values,pd.to_datetime(d.DATE)).groupby(level=0).first()
    keep('canada_flow',pd.DataFrame(o).asfreq('D').values,(7,),'eccc')
def groundwater():
    o={}
    for f in sorted(glob.glob(U+'gw_[0-9]*.json')):
        d=json.load(open(f,encoding='utf8'))['data']
        if len(d)>100:x=pd.DataFrame(d);o[f[-8:-5]]=pd.Series(pd.to_numeric(x.niveau_nappe_eau,errors='coerce').values,pd.to_datetime(x.date_mesure)).groupby(level=0).mean()
    keep('groundwater',pd.DataFrame(o).asfreq('D').values,(7,),'ades')
def dwd_humidity():
    o={}
    for f in sorted(glob.glob(U+'dwd_*.zip')):
        z=zipfile.ZipFile(f);n=[x for x in z.namelist() if x.startswith('produkt')][0];d=pd.read_csv(z.open(n),sep=';',skipinitialspace=True);d.columns=[c.strip() for c in d.columns];d=d[(d.MESS_DATUM>=2022010100)&(d.MESS_DATUM<=2023123123)]
        if len(d)>100:o[f[-9:-4]]=pd.Series(d.RF_STD.astype(float).where(lambda x:x>-900).values,pd.to_datetime(d.MESS_DATUM.astype(str),format='%Y%m%d%H')).groupby(level=0).first()
    keep('dwd_humidity',pd.DataFrame(o).asfreq('h').values,(24,),'dwd')
def taxi():
    d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(U+'taxi_*.csv'))]);d['t']=pd.to_datetime(d.d)+pd.to_timedelta(d.h.astype(int),'h');X=d.pivot_table(index='t',columns='pulocationid',values='n',aggfunc='sum').reindex(pd.date_range('2023-01-01','2023-12-31 23:00',freq='h')).fillna(0);keep('taxi',X.drop(columns=[c for c in(264,265) if c in X]).values,HR,'tlc')
def nyc311():
    d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(U+'n311_*.csv'))]);d=d[d.community_board.astype(str).str.match(r'^\d\d ')];keep('nyc311',piv(d,'d','community_board','n','D','sum',0).values,(7,),'nyc')
def npm():
    from get_panels import PK;o={}
    for p in PK:
        x=[e for y in range(2019,2023) for e in json.load(open(U+f'npm_{p}_{y}.json'))['downloads']];o[p]=pd.Series([e['downloads'] for e in x],pd.to_datetime([e['day'] for e in x])).groupby(level=0).first()
    keep('npm',pd.DataFrame(o).asfreq('D').values,(7,),'npm')
def stocks():d=pd.read_csv(U+'stocks.csv');keep('stocks',d.pivot_table(index='date',columns='Name',values='close').values,(5,),'sp500')
def ember_price():
    z=zipfile.ZipFile(U+'ember.zip');n=[x for x in z.namelist() if x.lower().endswith('.csv')];a=[x for x in n if 'all_countries' in x.lower()] or n;d=pd.concat([pd.read_csv(z.open(x)) for x in a]);t=[c for c in d if 'UTC' in c][0];p=[c for c in d if 'rice' in c][0];k=[c for c in d if 'ountry' in c][0]
    d[t]=pd.to_datetime(d[t]);keep('ember_price',d.pivot_table(index=t,columns=k,values=p).asfreq('h').values[-12000:],HR,'ember')
def ieso_gen():
    a=[]
    for f in sorted(glob.glob(U+'ieso_*.csv')):
        L=open(f,encoding='latin1').read().splitlines();i=next(j for j,l in enumerate(L) if 'Delivery Date' in l);d=pd.read_csv(io.StringIO('\n'.join(L[i:])),index_col=False);d.columns=[c.strip() for c in d];a.append(d[d.Measurement.str.strip()=='Output'])
    d=pd.concat(a);h=[c for c in d if c.startswith('Hour')];m=d.melt(['Delivery Date','Generator'],h,'h','v');m['v']=pd.to_numeric(m.v,errors='coerce');m['t']=pd.to_datetime(m['Delivery Date'])+pd.to_timedelta(m.h.str.extract(r'(\d+)')[0].astype(int)-1,'h')
    keep('ieso_gen',m.pivot_table(index='t',columns='Generator',values='v').asfreq('h').values,HR,'ieso')
def smhi_flow():
    o={}
    for f in sorted(glob.glob(U+'smhi_*.csv')):
        L=open(f,encoding='utf-8-sig').read().splitlines();i=next(j for j,l in enumerate(L) if l.startswith('Datum'));d=pd.DataFrame([l.split(';')[:2] for l in L[i+1:] if l[:4].isdigit()]);t=pd.to_datetime(d.iloc[:,0]);k=(t>='2012-01-01')&(t<='2022-12-31')
        if k.sum()>100:o[f]=pd.Series(pd.to_numeric(d.iloc[:,1],errors='coerce')[k].values,t[k]).groupby(level=0).first()
    keep('smhi_flow',pd.DataFrame(o).asfreq('D').values,(7,),'smhi')
if __name__=='__main__':
    NEW=sys.argv[1]=='new';sys.path.insert(0,H)
    for n in sys.argv[2:]:
        try:
            if NEW:globals()[n]();continue
            cacheI.save=cacheJ.save=keep
            (getattr(cacheJ,n) if hasattr(cacheJ,n) and n in('bdg_elec','bdg_chw','m5','covid','cta','crime','crypto','fx','tides','buoys','asos','bikeshare','subway','rivers') else lambda:cacheI.go(n))()
            a=np.load('data_raw/ts/CHECK/'+n+'.npz')['Y'];q=[x for x in('P','PJ') if os.path.exists(f'data_raw/ts/{x}/{n}.npz')][0];b=np.load(f'data_raw/ts/{q}/{n}.npz')['Y'];print(n,'EQUAL to the locked panel' if a.shape==b.shape and np.array_equal(a,b) else f'DIFFERENT {a.shape} {b.shape}',flush=True)
        except Exception as e:print(n,'ERROR',repr(e)[:250],flush=True)
