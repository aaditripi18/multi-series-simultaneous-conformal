"""MultiDimSPCI: our implementation beside the authors' public code (github.com/hamrel-cxu/MultiDimSPCI, commit 2b22e47), one step ahead, ridge forecaster, 50% origin.
Both receive the same errors. Two environments, because the authors' code needs numpy < 2 and sklearn-quantile:
  python checks/compare_multidimspci.py export PANEL FILE.npz              (study environment)
  python checks/compare_multidimspci.py run FILE.npz CODE_DIR OUT.json     (environment of the authors' code)"""
import os,sys,json;import numpy as np
LAGS=24
def export(n,f):
    for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
    R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..');sys.path[:0]=[os.path.join(R,x) for x in('study','review')];import data,forecasters as fc,runs as rv
    Y,per,tr=data.load(n,.5);E=fc.ridge(Y,per,tr,1,seed=2);F,A,Z,W=rv.prepare(E,tr);C=Z[tr//2:tr];mu=C.mean(0);l,U=np.linalg.eigh(np.cov(C.T));u=l>=1e-3;V=Z[tr:]-mu;e=((V@U[:,u])**2/l[u]).sum(1)
    np.savez(f,panel=n,train=C-mu,test=V,W=W,rank=u.sum(),e=e,q=rv.forest(e,W,per,1,.9))
def run(f,code,out):
    sys.path.insert(0,code);import io,contextlib,warnings;warnings.simplefilter('ignore');from helpers.MultiDim_SPCI_class import SPCI_and_EnbPI
    z=np.load(f);C,V,W=z['train'],z['test'],int(z['W']);n,m=len(C),len(V);d=C.shape[1];r=int(z['rank']);res=dict(panel=str(z['panel']),series=d,rank=r,W=W,steps=m-W)
    share=lambda b:dict(outside=float(b.mean()),again=float(b[1:][b[:-1]].mean()) if b[:-1].any() else 0.);ours=np.sqrt(z['q'][W:]);e=np.sqrt(z['e']);res['ours']=share(e[W:]>ours)
    for name,bins in(('authors, upper quantile only',1),('authors, default two-sided',5)):
        np.random.seed(0);o=SPCI_and_EnbPI(np.zeros((n,1)),np.zeros((m,1)),np.zeros((n,d)),np.zeros((m,d)),None);o.bins=bins;o.r=None if r==d else r;o.T1=W
        o.Ensemble_online_resid=np.vstack([C,V]);o.Ensemble_pred_interval_centers=np.zeros((m,d));o.get_test_et=False;o.train_et=o.get_et(C);o.get_test_et=True;o.test_et=o.get_et(V);o.all_et=np.r_[o.train_et,o.test_et]
        res['largest relative difference of the scores']=float(np.max(np.abs(o.test_et-e)/e))
        with contextlib.redirect_stdout(io.StringIO()):o.compute_Widths_Ensemble_online(.1,stride=1,smallT=False,past_window=LAGS,use_SPCI=True)
        w=o.Width_Ensemble.to_numpy()[W:];x=o.test_et[W:];res[name]=dict(share((x>w[:,1])|((x<w[:,0])&(bins>1))),**{'median radius relative to ours':float(np.median(w[:,1]/ours)),'rank correlation of radii':float(np.corrcoef(np.argsort(np.argsort(w[:,1])),np.argsort(np.argsort(ours)))[0,1])})
    json.dump(res,open(out,'w'),indent=1);print(json.dumps(res,indent=1))
if __name__=='__main__':{'export':export,'run':run}[sys.argv[1]](*sys.argv[2:])
