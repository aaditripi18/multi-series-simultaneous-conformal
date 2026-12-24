import os,sys,unittest,numpy as np,warnings;warnings.simplefilter('ignore');sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from math import comb
from methods import *;import forecasters as fo,data
def panel(T=700,d=12,seed=0,shock=True):
    g=np.random.default_rng(seed);z=np.zeros(T)
    for t in range(1,T):z[t]=.9*z[t-1]+.3*g.standard_normal()
    return g.standard_normal((T,d))*np.exp(z[:,None]*shock)*(1+np.arange(d)/d)
class Basics(unittest.TestCase):
    def test_rolling_quantile_is_the_conformal_rank(self):
        A=np.abs(panel(80,3));W=19
        for h in(1,4):
            Q=rollq(A,W,.9,h)
            for t in range(W+h-1,80):
                w=np.sort(A[t-h-W+1:t-h+1],0);np.testing.assert_array_equal(Q[t],w[18-1])
            self.assertTrue(np.isnan(Q[:W+h-1]).all())
    def test_kmax_and_bad_step_identity(self):
        g=np.random.default_rng(2);B=g.random((500,9));x=g.random(500)
        for k in(0,1,4):np.testing.assert_array_equal((B>x[:,None]).sum(1)>k,kmax(B,k)>x);np.testing.assert_array_equal(kmax(B,k),np.sort(B,1)[:,::-1][:,k])
    def test_tolerance_matches_simulation(self):
        g=np.random.default_rng(3);W,d=99,40;k=tolerance(W,d);r=90;c=np.array([(g.random(d)>np.sort(g.random(W))[r-1]).sum() for _ in range(20000)]);self.assertGreaterEqual((c<=k).mean(),.893);self.assertLess((c<=k-1).mean(),.907)
    def test_score_by_hand(self):
        A=np.array([[9,9,9],[2,2,0],[0,0,0],[2,2,2.]]);Q=np.ones((4,3));s=score(Q,A,dict(start=1,k=1,d=3));self.assertAlmostEqual(s['bad'],2/3);self.assertEqual(s['longest'],1);self.assertAlmostEqual(s['repeat'],0);self.assertAlmostEqual(s['coverage'],1-5/9);np.testing.assert_allclose(s['width'],1);self.assertAlmostEqual(float(s['interval'][2]),2+20*1/3,places=4)
class Baselines(unittest.TestCase):
    def test_aci_against_literal_loop(self):
        A=np.abs(panel(400,4));W=60
        for h in(1,3):
            Q=aci(A,W,.1,.05,h)
            for i in range(4):
                al=.1;R={}
                for t in range(W+h-1,400):
                    if t-h>=W+h-1:al+=.05*(.1-(A[t-h,i]>R[t-h]))
                    w=np.sort(A[t-h-W+1:t-h+1,i]);j=int(np.ceil((W+1)*(1-al)-1e-9));R[t]=0. if j<1 else(1.5*w[-1] if j>W else w[j-1]);self.assertEqual(R[t],Q[t,i])
    def test_batch_pi_rank_is_eq13(self):
        for n,m,k in((30,8,2),(57,10,3)):
            z=m-k;p=np.array([comb(q+z-2,z-1)*comb(n+m-q-z+1,m-z)/comb(n+m,m) for q in range(1,n+2)]);self.assertAlmostEqual(p.sum(),1);qU=int(np.argmax(np.cumsum(p)>=.9-1e-12))+1;self.assertEqual(pooled_ranks(n,m,k,B=20)[0]+1,min(qU,n))
    def test_cojer_against_literal_algorithm(self):
        n,m,k,B=60,10,3,3000;g=np.random.default_rng(5)
        def draw():
            o=np.empty((B,m))
            for b in range(B):
                U=np.sort(g.random(n));o[b]=np.sort((1+np.searchsorted(U,g.random(m)))/(n+1))
            return o
        P=draw();T=np.sort(draw(),0);b=max(j for j in range(B) if (P<T[j]).any(1).mean()<=.1);lit=int(np.ceil((n+1)*(1-T[b][k-1])-1e-9));self.assertLessEqual(abs(lit-1-pooled_ranks(n,m,k,B=3000)[1]),2)
    def test_exchangeable_scores_are_covered_by_batch_pi_and_cojer(self):
        g=np.random.default_rng(6);W,d=30,20;k=tolerance(W,d);A=g.random((6000,d));rb,rc=pooled_ranks(W*d,d,k);self.assertGreaterEqual(rc,rb);O=pooled(A,W,(rb,rc));b=[((A>O[:,[j]])[W:].sum(1)>k).mean() for j in(0,1)];self.assertTrue(.08<b[0]<=.115,b);self.assertLessEqual(b[1],.1)
    def test_pooled_window(self):
        A=np.abs(panel(60,5));W=10;O=pooled(A,W,(3,44),2);t=33;np.testing.assert_array_equal(O[t],np.sort(A[t-11:t-1].ravel())[[3,44]])
    def test_janet_with_constant_scale_is_static(self):
        E=panel(900,12);Q,A,i=radii(E,400,(7,),W=100,only=['static','janet']);st=rollq(kmax(A/np.ones_like(A),i['k']),100,.9);np.testing.assert_array_equal(np.broadcast_to(st,A.shape)[100:],Q['static'][100:])
    def test_janet_scale_is_frozen_and_uses_history(self):
        F=np.abs(panel(900,5));S=janet_scale(F,400,(7,));G=F.copy();G[400:]*=3;S2=janet_scale(G,400,(7,));np.testing.assert_allclose(S[:401],S2[:401]);self.assertFalse(np.allclose(S[402:],S2[402:]))
    def test_janet_scale_learns_a_shared_level(self):
        T,d=3000,20;g=np.random.default_rng(0);z=np.exp(np.sin(np.arange(T)/30));F=np.abs(g.standard_normal((T,d)))*z[:,None];S=janet_scale(F,1500,(24,));self.assertGreater(np.corrcoef(S[1500:].mean(1),z[1500:])[0,1],.7)
    def test_wtqa_against_literal_algorithm(self):
        E=panel(160,6);A=np.abs(E);X=np.stack([A,E],2);X0=np.full((6,2),.5);X0[:,0]=np.arange(6)/6
        for peer in(False,True):
            for h in(1,3):
                Q=wtqa(A,X,X0,50,.1,.05,.6,h,peer)
                for i in range(6):
                    mu=X0.copy();n=50;al=.1;R={}
                    for t in range(h,160):
                        n+=1;mu=(1-1/n)*mu+X[t-h]/n
                        if t-h>=h:al+=.05*(.1-(A[t-h,i]>R[t-h]))
                        s=mu.std(0);w=np.array([np.exp(-(((mu[j]-mu[i])/s)**2).sum()/(2*2*.36)) if j!=i else 1. for j in range(6)]);w/=w.sum();lv=max(al,w[i]);src=A[t] if peer else A[t-h];o=[j for j in np.argsort(src) if j!=i]
                        if lv>=1:R[t]=0.
                        else:
                            c=0
                            for j in o:
                                c+=w[j];R[t]=src[j]
                                if c>=1-lv-1e-9:break
                        self.assertAlmostEqual(R[t],Q[t,i],places=12)
class Proposed(unittest.TestCase):
    def test_every_method_ignores_the_future(self):
        E=panel(1000,10);c=400+350
        for h in(1,6):
            Q,A,i=radii(E,400,(7,),h=h,W=120);Z=E.copy();Z[c:]=Z[c:]*5+2;P,_,_=radii(Z,400,(7,),h=h,W=120);e=c-400+h
            self.assertEqual(set(Q),set(METHODS))
            for m in METHODS:
                if m=='wtqa_peer':continue
                np.testing.assert_array_equal(np.nan_to_num(Q[m][:e]),np.nan_to_num(P[m][:e]),err_msg=m);self.assertFalse(np.allclose(np.nan_to_num(Q[m][e:]),np.nan_to_num(P[m][e:])),m)
    def test_peer_reference_does_see_the_current_step(self):
        E=panel(1000,10);Z=E.copy();Z[750:]*=5;f=lambda x:radii(x,400,(7,),W=120,only=['wtqa_peer'])[0]['wtqa_peer'];self.assertFalse(np.allclose(f(E)[350],f(Z)[350]))
    def test_all_radii_finite_and_nonnegative(self):
        for h in(1,6):
            Q,A,i=radii(panel(1000,10),400,(24,168),h=h,W=120)
            for m in METHODS:x=Q[m][i['start']:];self.assertTrue(np.isfinite(x).all() and (x>=0).all(),m)
    def test_whole_step_methods_hold_their_rate_under_shared_shocks(self):
        g=np.random.default_rng(7);T,d=9000,40;E=(g.standard_normal((T,1))*.9+.45*g.standard_normal((T,d)));Q,A,i=radii(E,2000,(7,),W=300,only=['static','static_season','main','pilot','janet','janet_own','static_aci','scp']);r={m:score(Q[m],A,i)['bad'] for m in Q}
        for m in r:
            if m!='scp':self.assertTrue(.08<r[m]<.12,(m,r))
        self.assertGreater(r['scp'],.13)
    def test_same_as_the_code_of_the_locked_pilot(self):
        sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','pilot'));cwd=os.getcwd();os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
        try:import coreI3 as c;Y0,p0,t0=c.load('usgs_co');Y,per,tr=data.load('usgs_co')
        finally:os.chdir(cwd)
        np.testing.assert_array_equal(Y,Y0);mp=dict(scp='marg',tod='marg_season',static='fleet',static_season='fleet_season',pilot='fleet_fc',pilot_series='marg_fc',maxall='bonf')
        for a,b in(('ridge','ridge'),('naive','naive'),('lgbm','lgb')):
            E=fo.ALL[a](Y,per,tr);E0=c.errors(Y0,p0,t0,b);np.testing.assert_allclose(E,E0,equal_nan=True);old=c.run3(E0,t0,p0);Q,A,i=radii(E,tr,per,only=list(mp))
            for m,o in mp.items():
                s=score(Q[m],A,i);self.assertAlmostEqual(s['bad'],old[o]['viol'],places=12,msg=m);self.assertAlmostEqual(float(np.mean(Q[m][i['start']:])),old[o]['width'],places=8,msg=m)
class Forecasters(unittest.TestCase):
    def test_causal_and_fitted_on_training_rows_only(self):
        g=np.random.default_rng(1);Y=np.cumsum(g.standard_normal((900,8)),0)/10+3;tr=450;c=700
        for h in(1,6):
            for n,f in fo.ALL.items():
                E=f(Y,(7,),tr,h);Z=Y.copy();Z[c:]+=50;P=Z-f(Z,(7,),tr,h);F=Y-E;np.testing.assert_allclose(np.nan_to_num(F[:c+h]),np.nan_to_num(P[:c+h]),atol=1e-8,err_msg=n);self.assertTrue(np.isfinite(E[tr:]).all());self.assertFalse(np.allclose(F[c+h:],P[c+h:]))
if __name__=='__main__':unittest.main(verbosity=2)
