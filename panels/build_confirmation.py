# The 14 confirmation panels, built with the save() rules of build_discovery.py. Run from the repository root: python panels/build_confirmation.py m5 covid ...
import sys,glob,json,io,os,warnings;warnings.simplefilter('ignore');sys.path.insert(0,'panels');import build_discovery as B;from build_discovery import *
J='data_raw/ts/J/';B.O='data_raw/ts/PJ/';os.makedirs(B.O,exist_ok=True);save=B.save;H=(24,168);W=(7,)
def piv(d,t,k,v,f,agg='mean',fill=None):
    d[t]=pd.to_datetime(d[t]).dt.floor('h' if f=='h' else 'D');X=d.pivot_table(index=t,columns=k,values=v,aggfunc=agg).asfreq(f);return X if fill is None else X.fillna(fill)
def bdg_elec():save('bdg_elec',pd.read_csv(J+'bdg_elec.csv',index_col=0).values,H,'bdg')
def bdg_chw():save('bdg_chw',pd.read_csv(J+'bdg_chw.csv',index_col=0).values,H,'bdg')
def m5():
    d=pd.read_csv(zipfile.ZipFile(J+'m5.zip').open('sales_train_evaluation.csv'));c=[x for x in d.columns if x.startswith('d_')];save('m5',d.groupby(['store_id','dept_id'])[c].sum().values.T,W,'m5')
def covid():
    d=pd.read_csv(J+'covid.csv');X=piv(d,'date','state','cases','D').diff().clip(lower=0).iloc[1:];X=X[X.index>='2020-03-20'];save('covid',X.values,W,'nyt')
def cta():save('cta',piv(pd.read_csv(J+'cta.csv'),'date','station_id','rides','D','sum').values,W,'cta')
def crime():
    X=piv(pd.read_csv(J+'crime.csv').query('community_area>0'),'d','community_area','n','D','sum',0);save('crime',X.values,W,'chicago')
def crypto():
    o={}
    for c in sorted({os.path.basename(f).split('_')[1] for f in glob.glob(J+'crypto_*.zip')}):
        a=pd.concat([pd.read_csv(f,header=None) for f in sorted(glob.glob(J+f'crypto_{c}_*.zip'))]);a=a[pd.to_numeric(a[0],errors='coerce').notna()];o[c]=pd.Series(a[4].astype(float).values,pd.to_datetime(a[0].astype('int64'),unit='ms')).groupby(level=0).last()
    save('crypto',pd.DataFrame(o).asfreq('h').values,(24,168),'binance')
def fx():save('fx',pd.concat([pd.read_csv(f,index_col=0,na_values='.').iloc[:,0] for f in sorted(glob.glob(J+'fx_*.csv'))],axis=1).values,(5,),'fred')
def tides():
    o={}
    for s in sorted({os.path.basename(f).split('_')[1] for f in glob.glob(J+'tides_*_*.csv')}):
        a=[]
        for f in glob.glob(J+f'tides_{s}_*.csv'):
            d=pd.read_csv(f,skipinitialspace=True,on_bad_lines='skip');d.columns=[c.strip() for c in d.columns]
            if len(d)>100:a.append(pd.Series(pd.to_numeric(d['Water Level'],errors='coerce').values,pd.to_datetime(d['Date Time'])))
        if a:o[s]=pd.concat(a).groupby(level=0).first()
    save('tides',pd.DataFrame(o).asfreq('h').values,(24,),'coops')
def buoys():
    o={}
    for f in sorted(glob.glob(J+'buoy_*.gz')):
        d=pd.read_csv(f,sep=r'\s+',skiprows=[1],compression='gzip');v=pd.to_numeric(d['WVHT'],errors='coerce');v[v>=99]=np.nan
        s=pd.Series(v.values,pd.to_datetime(dict(year=d['#YY'],month=d.MM,day=d.DD,hour=d.hh)));o[f[-8:-3]]=s.groupby(level=0).mean()
    save('buoys',pd.DataFrame(o).asfreq('h').values,(24,),'ndbc')
def asos():
    d=pd.concat([pd.read_csv(f,na_values='M') for f in glob.glob(J+'asosall_*.csv')]);save('asos',piv(d,'valid','station','tmpf','h').values,(24,),'iem')
def bikeshare():
    z=zipfile.ZipFile(J+'bike.zip');d=pd.concat([pd.read_csv(z.open(n),usecols=['Start date','Start station number']) for n in z.namelist() if n.endswith('.csv')]);d['n']=1;X=piv(d,'Start date','Start station number','n','h','sum',0);save('bikeshare',X.values,H,'cabi')
def subway():save('subway',piv(pd.concat([pd.read_csv(f) for f in glob.glob(J+'subway_*.csv')]),'transit_timestamp','station_complex_id','n','h','sum').values,H,'mta')
def rivers():
    o={}
    for f in sorted(glob.glob(J+'river_*.csv')):
        d=pd.read_csv(f)
        if len(d)>100:o[f]=pd.Series(pd.to_numeric(d.value,errors='coerce').values,pd.to_datetime(d.date)).groupby(level=0).first()
    save('rivers',pd.DataFrame(o).asfreq('D').values,W,'ea')
if __name__=='__main__':
    for n in sys.argv[1:]:
        try:globals()[n]()
        except Exception as e:print(n,'ERROR',repr(e)[:250],flush=True)
