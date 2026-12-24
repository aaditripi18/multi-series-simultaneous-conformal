"""Simulation check of GUARANTEE.md. Prints one line per claim."""
import numpy as np;from methods import *
g=np.random.default_rng(1);d,W,n=100,200,20000;T=W+n;k=tolerance(W,d);dl=.1;ok=[]
def say(t,v,c):ok.append(bool(c));print(('PASS ' if c else 'FAIL ')+t,v)
def run(A,gf=None):
    S=kmax(A,k);x=S if gf is None else S/gf;q=rollq(x,W,1-dl)[:,0];q=q if gf is None else q*gf;b=(A>q[:,None])[W:].sum(1)>k;say_id=np.array_equal(b,(S>q)[W:]);return b,say_id
f=g.standard_normal((T,1));A=np.abs(f*.9+.45*g.standard_normal((T,d)))
b,i=run(A);say('Lemma 1: bad step equals score above threshold, every step',i,i);say('Theorem 1: strong shared shocks, independent steps, rate in [0.095,0.100] +- 3 s.e.',round(b.mean(),4),dl-1/(W+1)-.0085<b.mean()<dl+.0085)
sc=((A>rollq(A,W,.9))[W:].sum(1)>k).mean();say('contrast: one interval per series breaks the bound on the same data',round(sc,3),sc>.13)
I=np.abs(g.standard_normal((T,d)));si=((I>rollq(I,W,.9))[W:].sum(1)>k).mean();say('tolerance is lenient to standard intervals on independent data',round(si,3),si<=.1)
# scale model: S = sigma*U with known law; conditional bad-step probability is computable
z=np.zeros(T)
for t in range(1,T):z[t]=.98*z[t-1]+.15*g.standard_normal()
sg=np.exp(z);U=np.exp(.3*g.standard_normal(T));S=sg*U
from scipy.stats import norm
L=norm.pdf(0)/.3
def cond(gf,nm,eta=.05):
    R=S/gf;q=rollq(R,W,1-dl)[:,0];p=(1-norm.cdf(np.log(q*gf/sg)/.3))[W:];xi=np.log(gf/sg);xi=xi-np.median(xi);e=np.minimum(1,L*np.abs(xi));eb=np.convolve(e,np.ones(W)/W,'valid')[:n]
    u=np.sqrt(np.log(1/eta)/(2*W));viol=(p>dl+u+eb+e[W:]).mean();return p,viol,(R>q)[W:]
from scipy.stats import norm
p,v,b=cond(sg*3.7,'oracle');say('Theorem 2: perfect forecast up to a constant factor, bound broken in at most 5% of steps',round(v,4),v<=.05);say('  mean conditional rate near 0.10',round(p.mean(),4),abs(p.mean()-.1)<.01)
b0=b
gn=sg*np.exp(.05*g.standard_normal(T));p,v,_=cond(gn,'noisy');say('Theorem 2: forecast with 5% log error, bound broken in at most 5% of steps',round(v,4),v<=.05)
p1,v,bs=cond(np.ones(T),'static');rep=lambda b:b[1:][b[:-1]].mean();say('static calibration under a drifting shared level: mean rate, sd of the conditional rate, and that sd with the forecast',(round(p1.mean(),3),round(p1.std(),3),round(p.std(),3)),p1.std()>3*p.std());say('  and bad steps repeat',(round(rep(bs),3),round(rep(b0),3)),rep(bs)>2*rep(b0))
h=6;q=rollq(S/sg,W,1-dl,h)[:,0];say('horizon 6: threshold ignores the last 5 outcomes, rate near 0.10',round((S/sg>q)[W+h-1:].mean(),4),abs((S/sg>q)[W+h-1:].mean()-.1)<.01)
c=rollq(S,W,1-dl)[:,0];adv=np.zeros(T)+1.
for t in range(W,T if T<3000 else 3000):adv[t]=np.partition(adv[t-W:t],rank(W,1-dl))[rank(W,1-dl)]+1
q=rollq(adv[:3000],W,1-dl)[:,0];say('Proposition 2: adversarial drift makes every step bad',(adv[:3000]>q)[W:].mean(),(adv[:3000]>q)[W:].all())
# Proposition 3 with infinite radii
x=np.cumsum(np.abs(g.standard_normal(5000)))+1;al=.1;m=0;gam=.01;w=W
for t in range(w,5000):
    j=int(np.ceil((w+1)*(1-al)-1e-9));q=np.inf if j>w or al<=0 else (0 if j<1 else np.partition(x[t-w:t],j-1)[j-1]);b=x[t]>q;m+=b;al+=gam*(.1-b)
N=5000-w;say('Proposition 3: ever-growing errors, long-run rate within its bound',(round(m/N,4),round((.9+gam)/(gam*N),4)),abs(m/N-.1)<=(.9+gam)/(gam*N))
print('ALL PASS' if all(ok) else 'SOME FAILED')
