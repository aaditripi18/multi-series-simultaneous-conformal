import numpy as np,os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data_raw','ts')
DEV=['electricity','traffic','solar','aqs_44201','aqs_88101','usgs_co','windfarms']
DISCOVERY='nn5 usgs_or usgs_pa webtraffic METR-LA PEMS-BAY aqs_42101 aqs_42602 aqs_WIND beijing london meteo opsd_load opsd_res pedestrian'.split()
CONFIRMATION='bdg_elec bdg_chw m5 covid cta crime crypto fx tides buoys asos bikeshare subway rivers'.split()
def load(nm,origin=.5):
    "panel divided by each series' mean size before the origin; seasonal periods; number of training rows"
    if nm in('electricity','traffic','solar'):
        import pandas as pd;Y=pd.read_csv(f'{R}/'+{'solar':'solar_AL'}.get(nm,nm)+'.txt.gz',header=None,compression='gzip').values.astype(float)[-12000:];per=(144,) if nm=='solar' else (24,168)
        if Y.shape[1]>500:Y=Y[:,np.sort(np.random.default_rng(5).choice(Y.shape[1],500,replace=False))]
    else:z=np.load(f'{R}/{"PJ" if nm in CONFIRMATION else "P"}/{nm}.npz');Y=z['Y'].astype(float);per=tuple(int(p) for p in z['per'])
    tr=int(len(Y)*origin);return Y/(np.abs(Y[:tr]).mean(0)+1e-9),per,tr
