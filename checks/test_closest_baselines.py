"""Tests of the two closest baselines, JANET and MultiDimSPCI, against slow, literal versions of the published algorithms.
python checks/test_closest_baselines.py       (needs the panels and, for the last test of each class, results/study or results/review)"""
import os
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import sys,math,pickle,unittest,warnings;import numpy as np;warnings.simplefilter('ignore')
def saved(*p):
    with open(os.path.join(ROOT,'results',*p),'rb') as f:return pickle.load(f)
H=os.path.dirname(os.path.abspath(__file__));ROOT=os.path.join(H,'..');sys.path[:0]=[os.path.join(ROOT,x) for x in('study','review')]
import data,forecasters as fc;from methods import *;import runs as rv
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
NEED=unittest.skipUnless(os.path.exists(os.path.join(ROOT,'data_raw','ts','PJ','covid.npz')) and os.path.isdir(os.path.join(ROOT,'results','study')) and os.path.isdir(os.path.join(ROOT,'results','review')),'needs the COVID-19 panel and the unpacked per-run files')
def panel(T=700,d=12,seed=0):
    g=np.random.default_rng(seed);z=np.zeros(T)
    for t in range(1,T):z[t]=.9*z[t-1]+.3*g.standard_normal()
    return g.standard_normal((T,d))*np.exp(z[:,None])*(1+np.arange(d)/d)
def literal_janet(E,tr,per,h,shared,W=None,steps=None,delta=.1):
    """JANET (English et al., Algorithm 1 and Eq. 6) for one step ahead of a panel: the series are the p dimensions, K = k+1.
    1-3: scales from a regression fitted on the training part. 4: score = K-max of the scaled residuals of each calibration step.
    5: a value stays in the region while its conformal p-value is above delta. 6: region = forecast +- q * scale.
    shared: None, or the function of one row of past scaled errors that is passed to every regression."""
    m=np.abs(E[tr//2:tr]).mean(0);F=np.abs(E)/m;T,d=F.shape;n=T-tr;W=W or min(500,n//3);k=tolerance(W,d);K=k+1;lags=[h,h+1,h+2]+[l for l in(per[0],per[0]+1) if l>=h]
    G=np.where(np.isnan(F),1.,F);x=None if shared is None else np.array([shared(G[t],k) for t in range(T)])
    def row(i,t):return [G[t-l,i] if t>=l else 1. for l in lags]+([x[t-l] if t>=l else 1. for l in lags] if x is not None else [])+[1.]
    M=[Ridge(alpha=1.,fit_intercept=False,solver='svd').fit(np.array([row(i,t) for t in range(tr//2,tr)]),G[tr//2:tr,i]) for i in range(d)]
    S=np.column_stack([np.maximum(M[i].predict(np.array([row(i,t) for t in range(tr,T)])),.1) for i in range(d)]);A=F[tr:]
    score=[sorted((A[s,j]/S[s,j] for j in range(d)),reverse=True)[K-1] for s in range(n)];Q=np.full((n,d),np.nan)
    for t in (steps if steps is not None else range(W+h-1,n)):
        cal=score[t-h-W+1:t-h+1];keep=[v for v in cal if (1+sum(c>=v for c in cal))/(W+1)>delta];Q[t]=max(keep)*S[t]
    return Q,np.array(score),k
MEAN=lambda r,k:sum(r)/len(r)
class Janet(unittest.TestCase):
    def same(s,E,tr,per,h,W,shared,Q):
        L,sc,k=literal_janet(E,tr,per,h,shared,W);np.testing.assert_allclose(Q[W+h-1:],L[W+h-1:],rtol=1e-8);return sc,k,L
    def test_own_history_and_panel_mean(self):
        for h in(1,6):
            for per in((7,),(24,168)):
                E=panel(620,9,h);Q,A,i=radii(E,300,per,h=h,W=60,only=['janet','janet_own'])
                self.same(E,300,per,h,60,None,Q['janet_own']);self.same(E,300,per,h,60,MEAN,Q['janet'])
    def test_robust_panel_inputs(self):
        E=panel(620,20,3);tr,per,W=300,(7,),60;F,A,_,_=rv.prepare(E,tr);k=tolerance(W,20);srt=np.sort(F,1);c=2
        for x,f in((np.median(F,1),lambda r,k:np.median(r)),(srt[:,c:20-c].mean(1),lambda r,k:sum(sorted(r)[2:-2])/16),(srt[:,19-k],lambda r,k:sorted(r,reverse=True)[k])):
            for h in(1,6):v=rv.shared_scale(F,tr,per,h,x)[tr:];self.same(E,tr,per,h,W,f,rollq(kmax(A/v,k),W,.9,h)*v)
    def test_region_fails_exactly_when_K_or_more_coordinates_leave_it(self):
        E=panel(900,15,5);Q,sc,k=literal_janet(E,300,(7,),1,None,100);A=np.abs(E[300:])/np.abs(E[150:300]).mean(0);S=janet_scale(np.abs(E)/np.abs(E[150:300]).mean(0),300,(7,),panel=False)[300:]
        np.testing.assert_array_equal((A>Q)[100:].sum(1)>=k+1,(sc>(Q/S)[:,0]*(1+1e-12))[100:])
    def test_rate_on_exchangeable_steps(self):
        "steps are independent and identically distributed here, so the rate must be 10%; a drift slower than the window would move it for any whole-step method"
        g=np.random.default_rng(8);T,d=12000,20;Q,A,i=radii(g.standard_normal((T,d))*np.exp(np.arange(d)/d),4000,(7,),W=200,only=['janet','janet_own'])
        for m in Q:self.assertTrue(.085<score(Q[m],A,i)['bad']<.11,m)
    @NEED
    def test_whole_panel_equals_the_saved_run(self):
        n='covid';Y,per,tr=data.load(n,.5)
        for h in(1,6):
            E=fc.ridge(Y,per,tr,h);ok=np.abs(E[tr//2:tr]).mean(0)>1e-6;old=saved('study',f'{n}__ridge__h{h}__o50.pkl')
            for m,f in(('janet_own',None),('janet',MEAN)):
                Q,_,k=literal_janet(E[:,ok],tr,per,h,f);A=np.abs(E[tr:,ok])/np.abs(E[tr//2:tr,ok]).mean(0);i=old['info'];self.assertEqual(k,i['k']);x=score(Q,A,dict(start=i['W']+h-1,k=k,d=i['d']));np.testing.assert_array_equal(x['misses'],old[m]['misses']);self.assertEqual(x['bad'],old[m]['bad']);self.assertEqual(x['repeat'],old[m]['repeat'])
def literal_forest(x,W,per,h,level,ref=100,trees=50,leaf=10):
    "quantile regression forest of Meinshausen (2006), weight by weight, on the latest W pairs of (past scores, score)"
    z=[math.log(v+1e-12) for v in x];T=len(z);m=sum(z[:W])/W;lags=sorted(set(range(h,h+24))|{l for p in per for l in(p,p+1) if h<=l<W});row=lambda t:[z[t-l] if t>=l else m for l in lags];q=np.full(T,np.nan)
    for t0 in range(W+h-1,T,ref):
        I=range(t0-h+1-W,t0-h+1);X=np.array([row(s) for s in I]);y=np.array([z[s] for s in I]);f=RandomForestRegressor(trees,min_samples_leaf=leaf,max_features=1/3,random_state=0,n_jobs=1).fit(X,y);La=[e.apply(X.astype(np.float32)) for e in f.estimators_]
        for t in range(t0,min(t0+ref,T)):
            w=np.zeros(W)
            for e,a in zip(f.estimators_,La):b=a==e.apply(np.array([row(t)],np.float32))[0];w+=b/b.sum()/trees
            c=0
            for j in np.argsort(y):
                c+=w[j]
                if c>=level-1e-9:break
            q[t]=math.exp(y[j])
    return q
class MultiDim(unittest.TestCase):
    def test_forest_against_literal_weights(self):
        g=np.random.default_rng(1);x=np.exp(np.cumsum(g.standard_normal(420))/10)
        for h in(1,6):np.testing.assert_allclose(rv.forest(x,150,(7,),h,.9),literal_forest(x,150,(7,),h,.9),rtol=1e-10)
    def test_forest_ignores_the_future(self):
        g=np.random.default_rng(2);x=np.exp(g.standard_normal(500));y=x.copy();y[400:]*=9
        for h in(1,6):a,b=rv.forest(x,150,(7,),h,.9),rv.forest(y,150,(7,),h,.9);np.testing.assert_array_equal(a[149+h:400+h-1],b[149+h:400+h-1])
    def test_containing_box(self):
        "the largest value of |v_j| over the ellipsoid v'C^-1 v <= q is sqrt(q C_jj)"
        g=np.random.default_rng(3);C=np.cov(g.standard_normal((50,4)).T);q=2.7;u=g.standard_normal((200000,4));L=np.linalg.cholesky(C);v=u/np.linalg.norm(u,axis=1)[:,None]*math.sqrt(q)@L.T;b=np.sqrt(q*np.diag(C));m=np.abs(v).max(0);self.assertTrue((m<=b+1e-12).all() and (m>.99*b).all())
    @NEED
    def test_whole_panel_equals_the_saved_run(self):
        "score by explicit inversion of the covariance matrix, radius by the literal forest, for a panel of the exploratory comparison"
        n='covid';Y,per,tr=data.load(n,.5)
        for h in(1,6):
            E=fc.ridge(Y,per,tr,h,seed=2);s=np.abs(E[tr//2:tr]).mean(0);ok=s>1e-6;Z=E[:,ok]/s[ok];C=Z[tr//2:tr];mu=C.mean(0);P=np.linalg.inv(np.cov(C.T));e=np.array([(z-mu)@P@(z-mu) for z in Z[tr:]]);W=min(500,len(e)//3);q=literal_forest(e,W,per,h,.9);old=saved('review',f'{n}__ridge__h{h}__o50.pkl')['region']['mdspci'];self.assertEqual(old['dropped'],0);v=(e>q)[W+h-1:];self.assertEqual(old['out'],v.mean());self.assertEqual(old['again'],v[1:][v[:-1]].mean())
if __name__=='__main__':unittest.main(verbosity=2)
