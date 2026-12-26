"""Downloads the sources of PLAN.md, section U. python get_panels.py key ... ; files go to ../data_raw/ts/U."""
import urllib.request as u,urllib.parse as q,sys,time,os,re,json,csv,io;import numpy as np
from concurrent.futures import ThreadPoolExecutor as TP
U=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data_raw','ts','U');os.makedirs(U,exist_ok=True);P=lambda n:os.path.join(U,n)
def g(n,url,tries=4):
    if os.path.exists(P(n)):return True
    for k in range(tries):
        try:
            with u.urlopen(u.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=240) as r,open(P(n)+'.t','wb') as f:
                while b:=r.read(1<<20):f.write(b)
            os.replace(P(n)+'.t',P(n));return True
        except Exception as e:err=repr(e)[:110];time.sleep(3*(k+1))
    print('FAILED',n,err,flush=True);return False
def many(L,w=4):
    with TP(w) as p:r=list(p.map(lambda a:g(*a),L))
    return f'{sum(r)}/{len(r)}'
def draw(S,n):S=sorted(S);return [S[i] for i in np.sort(np.random.default_rng(1).choice(len(S),min(n,len(S)),replace=False))]
def uscrn_solar():
    B='https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/';F={}
    for y in(2022,2023):g(f'crn_{y}.html',B+f'{y}/');F[y]=set(x.split(f'{y}-',1)[1] for x in re.findall(r'href="(CRNH0203-[^"]+\.txt)"',open(P(f'crn_{y}.html'),encoding='latin1').read()))
    return many([(f'crn_{y}_{s}',B+f'{y}/CRNH0203-{y}-{s}') for s in sorted(F[2022]&F[2023]) for y in(2022,2023)],6)
def canada_flow():
    B='https://api.weather.gc.ca/collections/';g('can_st.json',B+'hydrometric-stations/items?f=json&limit=10000&STATUS_EN=Active&skipGeometry=true');S=draw([f['properties']['STATION_NUMBER'] for f in json.load(open(P('can_st.json'),encoding='utf8'))['features']],150)
    return many([(f'can_{s}.csv',B+f'hydrometric-daily-mean/items?f=csv&limit=10000&STATION_NUMBER={s}&datetime=2012-01-01/2022-12-31') for s in S],4)
def groundwater():
    B='https://hubeau.eaufrance.fr/api/v1/niveaux_nappes/';S=[];k=1
    while g(f'gw_st{k}.json',B+f'stations?size=5000&page={k}&format=json'):
        d=json.load(open(P(f'gw_st{k}.json'),encoding='utf8'));S+=[x['code_bss'] for x in d['data'] if (x.get('date_debut_mesure') or '9')<='2012-01-01' and (x.get('date_fin_mesure') or '0')>='2022-12-31' and (x.get('nb_mesures_piezo') or 0)>=4000]
        if not d.get('next') or k>=10:break
        k+=1
    return many([(f'gw_{i:03d}.json',B+f'chroniques?code_bss={q.quote(s)}&date_debut_mesure=2012-01-01&date_fin_mesure=2022-12-31&size=20000&fields=date_mesure,niveau_nappe_eau') for i,s in enumerate(draw(S,150))],4)
def dwd_humidity():
    B='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/moisture/historical/';g('dwd.html',B);F=re.findall(r'href="(stundenwerte_TF_(\d+)_(\d{8})_(\d{8})_hist\.zip)"',open(P('dwd.html'),encoding='latin1').read())
    return many([('dwd_'+f.split('_')[2]+'.zip',B+f) for f in draw([a for a,_,b,c in F if b<='20220101' and c>='20231231'],120)],6)
def taxi():return many([(f'taxi_{m:02d}.parquet',f'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-{m:02d}.parquet') for m in range(1,13)],4)
def nyc311():return many([(f'n311_{y}.csv','https://data.cityofnewyork.us/resource/'+q.quote('erm2-nwe9.csv')+'?'+q.urlencode({'$select':'community_board,date_trunc_ymd(created_date) as d,count(*) as n','$where':f"created_date between '{y}-01-01T00:00:00' and '{y}-12-31T23:59:59'",'$group':'community_board,d','$limit':100000})) for y in range(2015,2023)],2)
PK='react lodash express axios chalk commander moment vue webpack typescript eslint jest mocha async bluebird underscore request uuid debug glob rxjs jquery redux yargs rimraf dotenv mongoose body-parser cors inquirer fs-extra semver minimist mkdirp classnames prop-types react-dom react-router react-redux styled-components prettier husky gulp grunt rollup postcss autoprefixer sass-loader css-loader style-loader html-webpack-plugin bootstrap three d3 chart.js socket.io ws mysql pg redis'.split()
def npm():assert len(PK)==60,len(PK);return many([(f'npm_{p}_{y}.json',f'https://api.npmjs.org/downloads/range/{y}-01-01:{y}-12-31/{p}') for p in PK for y in range(2019,2023)],2)
def stocks():return g('stocks.csv','https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv')
def ember_price():return g('ember.zip','https://files.ember-energy.org/public-downloads/price/outputs/european_wholesale_electricity_price_data_hourly.zip')
def ieso_gen():return many([(f'ieso_{y}{m:02d}.csv',f'https://reports-public.ieso.ca/public/GenOutputCapabilityMonth/PUB_GenOutputCapabilityMonth_{y}{m:02d}.csv') for y in(2022,2023) for m in range(1,13)],4)
if __name__=='__main__':
    for n in sys.argv[1:]:
        t=time.time()
        try:r=globals()[n]()
        except Exception as e:r=repr(e)[:200]
        print(n,r,round(time.time()-t),'s',flush=True)
