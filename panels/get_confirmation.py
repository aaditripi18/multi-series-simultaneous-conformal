# Raw files of the 14 confirmation panels. Run from the repository root, one source at a time: python panels/get_confirmation.py m5
import urllib.request as u,sys,time,os,json,urllib.parse as q,numpy as np
from concurrent.futures import ThreadPoolExecutor as TP
J='data_raw/ts/J/';os.makedirs(J,exist_ok=True)
def g(n,url,tries=3):
    if os.path.exists(J+n) and os.path.getsize(J+n)>200:return True
    for k in range(tries):
        try:
            b=u.urlopen(u.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=240).read();open(J+n,'wb').write(b);return True
        except Exception as e:err=repr(e)[:110];time.sleep(4*(k+1))
    print('FAILED',n,err,flush=True);return False
def many(L,w=4):
    with TP(w) as p:r=list(p.map(lambda a:g(*a),L))
    return f'{sum(r)}/{len(r)}'
M=[f'{y}-{m:02d}' for y in(2022,2023) for m in range(1,13)]
def bdg_elec():return g('bdg_elec.csv','https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/cleaned/electricity_cleaned.csv')
def bdg_chw():return g('bdg_chw.csv','https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/cleaned/chilledwater_cleaned.csv')
def m5():return g('m5.zip','https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip')
def covid():return g('covid.csv','https://raw.githubusercontent.com/nytimes/covid-19-data/master/us-states.csv')
def cta():return g('cta.csv','https://data.cityofchicago.org/resource/5neh-572f.csv?$limit=2000000&$select=station_id,date,rides')
def crime():return g('crime.csv','https://data.cityofchicago.org/resource/ijzp-q8t2.csv?'+q.urlencode({'$select':'community_area,date_trunc_ymd(date) as d,count(*) as n','$where':"date between '2010-01-01T00:00:00' and '2022-12-31T23:59:59'",'$group':'community_area,d','$limit':1000000}))
C='BTC ETH BNB XRP ADA DOGE SOL DOT LTC LINK TRX AVAX ATOM XLM ETC BCH FIL VET ALGO NEAR AAVE EOS XTZ SAND MANA THETA AXS GRT FTM ZEC DASH NEO IOTA CHZ ENJ BAT ZIL COMP SUSHI CRV'.split()
def crypto():return many([(f'crypto_{c}_{m}.zip',f'https://data.binance.vision/data/spot/monthly/klines/{c}USDT/1h/{c}USDT-1h-{m}.zip') for c in C for m in M],8)
FX='DEXUSEU DEXJPUS DEXUSUK DEXCAUS DEXSZUS DEXCHUS DEXKOUS DEXMXUS DEXBZUS DEXINUS DEXTAUS DEXUSAL DEXUSNZ DEXSDUS DEXNOUS DEXDNUS DEXSIUS DEXTHUS DEXSFUS DEXHKUS DEXMAUS DEXSLUS DEXVZUS'.split()
def fx():return many([(f'fx_{c}.csv',f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={c}&cosd=2005-01-01&coed=2024-12-31') for c in FX],2)
def tides():
    g('tides_st.json','https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels&units=metric');S=[s['id'] for s in json.load(open(J+'tides_st.json'))['stations']];S=sorted(np.random.default_rng(1).choice(S,60,replace=False).tolist())
    return many([(f'tides_{s}_{y}.csv',f'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&station={s}&begin_date={y}0101&end_date={y}1231&datum=MSL&units=metric&time_zone=gmt&format=csv') for s in S for y in(2022,2023)],4)
def buoys():
    import re;g('buoys.html','https://www.ndbc.noaa.gov/data/historical/stdmet/');S=sorted(set(re.findall(r'(4\d{4})h2022\.txt\.gz',open(J+'buoys.html',encoding='latin1').read())))
    return many([(f'buoy_{s}.gz',f'https://www.ndbc.noaa.gov/data/historical/stdmet/{s}h2022.txt.gz') for s in S],4)
def asos():
    g('asos_st.json','https://mesonet.agron.iastate.edu/geojson/network/IA_ASOS.geojson');S='&'.join('station='+f['id'] for f in json.load(open(J+'asos_st.json'))['features'])
    return many([(f'asosall_{y}.csv',f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{S}&data=tmpf&year1={y}&month1=1&day1=1&year2={y+1}&month2=1&day2=1&tz=UTC&format=onlycomma&missing=M&report_type=3') for y in(2022,2023)],1)
def bikeshare():return g('bike.zip','https://s3.amazonaws.com/capitalbikeshare-data/2016-capitalbikeshare-tripdata.zip')
def subway():return many([(f'subway_{m}.csv','https://data.ny.gov/resource/wujg-7c2s.csv?'+q.urlencode({'$select':'station_complex_id,transit_timestamp,sum(ridership) as n','$where':f"transit_timestamp between '2023-{m:02d}-01T00:00:00' and '2023-{m:02d}-31T23:59:59'" if m in(1,3,5,7,8,10,12) else f"transit_timestamp between '2023-{m:02d}-01T00:00:00' and '2023-{m:02d}-{28 if m==2 else 30}T23:59:59'",'$group':'station_complex_id,transit_timestamp','$limit':1000000})) for m in range(1,13)],2)
def rivers():
    g('rivers_st.json','https://environment.data.gov.uk/hydrology/id/measures.json?observedProperty=waterFlow&periodName=daily&_limit=3000');I=[m for m in json.load(open(J+'rivers_st.json'))['items'] if 'flow-m-86400' in m['@id']];I=[I[i] for i in np.sort(np.random.default_rng(1).choice(len(I),min(200,len(I)),replace=False))]
    return many([(f'river_{i}.csv',m['@id'].replace('http:','https:')+'/readings.csv?mineq-date=2012-01-01&maxeq-date=2022-12-31&_limit=100000') for i,m in enumerate(I)],4)
if __name__=='__main__':
    t=time.time()
    try:r=globals()[sys.argv[1]]()
    except Exception as e:r=repr(e)[:200]
    print(sys.argv[1],r,round(time.time()-t),'s',flush=True)
