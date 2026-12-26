"""Turn review_runs.json.gz back into the per-run files that review/summary.py reads. Existing files are never overwritten.
python results/unpack_results.py      then      python results/unpack_review.py      then      python review/summary.py"""
import os,json,gzip,pickle
H=os.path.dirname(os.path.abspath(__file__));O=os.path.join(H,'review');os.makedirs(O,exist_ok=True);n=0
for f,r in json.load(gzip.open(os.path.join(H,'review_runs.json.gz'),'rt',encoding='utf-8')).items():
    q=os.path.join(O,f+'.pkl')
    if not os.path.exists(q):pickle.dump(r,open(q,'wb'));n+=1
print(n,'run files written')
