"""Turn study_runs.csv.gz back into the per-run files that study/analyse.py reads. Existing files are never overwritten.
python results/unpack_results.py      then      python study/analyse.py study
width and score are stored as the log of the median ratio to the static method, which is the form the analysis uses."""
import os,pickle,numpy as np,pandas as pd
H=os.path.dirname(os.path.abspath(__file__));O=os.path.join(H,'study');os.makedirs(O,exist_ok=True)
D=pd.read_csv(os.path.join(H,'study_runs.csv.gz'));n=0
for (p,f,h,o),g in D.groupby(['panel','forecaster','h','origin']):
    q=os.path.join(O,f'{p}__{f}__h{h}__{o}.pkl')
    if os.path.exists(q):continue
    r={x.method:dict(bad=x.bad,repeat=x.repeat,longest=x.longest,coverage=x.coverage,worst=x.worst,width=np.array([np.exp(x.log_width)]),interval=np.array([np.exp(x.log_score)])) for x in g.itertuples()}
    pickle.dump(r,open(q,'wb'));n+=1
print(n,'run files written')
