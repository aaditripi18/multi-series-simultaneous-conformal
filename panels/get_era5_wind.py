# run from the repository root
# fixed grid of European land points; hourly 10 m wind speed June 2022 to October 2023 (ERA5 through the open archive API)
import urllib.request as u,json,numpy as np,time
P=[(la,lo) for la in(41,44,47,50,53,56) for lo in(-4,0,4,8,12,16,20,24)];out=[]
for i in range(0,len(P),8):
    q=P[i:i+8];url='https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=2022-06-01&end_date=2023-10-31&hourly=wind_speed_10m'%(','.join(str(a) for a,_ in q),','.join(str(b) for _,b in q))
    for k in range(4):
        try:out+=[d['hourly']['wind_speed_10m'] for d in json.load(u.urlopen(url,timeout=60))];break
        except Exception as e:print(i,k,repr(e)[:90]);time.sleep(15)
    time.sleep(3)
Y=np.array(out,float).T;np.save('data_raw/ts/meteo_wind.npy',Y);print(Y.shape,np.isnan(Y).sum())
