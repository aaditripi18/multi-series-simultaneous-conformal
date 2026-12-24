"""Interval methods for a panel of d series forecast together.
Every method returns radii Q (T x d) for a stream of scaled absolute errors A (T x d); series i is missed at step t if A[t,i] > Q[t,i].
h is the forecast horizon: the radius for step t may use outcomes up to step t-h only. Rows before W+h-1 are warm-up (nan)."""
import numpy as np
from scipy.stats import betabinom

def tolerance(W,d,a=.1,delta=.1):
    "k = largest number of misses allowed in one step; the 1-delta quantile of the Beta-Binomial(d, W+1-r, r) law, r = ceil((W+1)(1-a))"
    r=int(np.ceil((W+1)*(1-a)-1e-9));return int(betabinom.ppf(1-delta,d,W+1-r,r))
def rank(n,level):
    "0-based position of the conformal order statistic among n scores"
    return min(int(np.ceil((n+1)*level-1e-9))-1,n-1)
def delay(Q,h):
    if h==1:return Q
    o=np.full(Q.shape,np.nan);o[h-1:]=Q[:-(h-1)];return o
def rollq(A,W,level,h=1):
    "conformal quantile of the last W available rows, one column at a time"
    from numpy.lib.stride_tricks import sliding_window_view as sw
    A=A[:,None] if A.ndim==1 else A;k=rank(W,level);o=np.full(A.shape,np.nan)
    for i in range(A.shape[1]):o[W:,i]=np.partition(sw(A[:-1,i],W),k,1)[:,k]
    return delay(o,h)
def kmax(B,k):
    "(k+1)-th largest value of each row: at most k entries of a row exceed x if and only if kmax <= x"
    d=B.shape[1];return np.partition(B,d-1-k,1)[:,d-1-k]
def aci(A,W,a=.1,gam=.01,h=1):
    "adaptive conformal inference per column; when the level asks for an infinite radius, 1.5 times the window maximum is used"
    A=A[:,None] if A.ndim==1 else A;T,d=A.shape;al=np.full(d,a);Q=np.full(A.shape,np.nan);t0=W+h-1;B=np.sort(A[:W].T,1);ii=np.arange(d)
    for t in range(t0,T):
        if t>t0:
            old,new=A[t-h-W],A[t-h];p=(B<old[:,None]).sum(1);B[ii,p]=new;B.sort(axis=1,kind='stable')
        if t-h>=t0:al+=gam*(a-(A[t-h]>Q[t-h]))
        k=np.ceil((W+1)*(1-al)-1e-9).astype(int)-1;q=B[ii,np.clip(k,0,W-1)];q=np.where(k<0,0.,q);Q[t]=np.where(k>=W,1.5*B[:,-1],q)
    return Q
def shared_forecast(x,W,per,h=1,ref=100,keep=3000):
    "forecast of the shared error level x_t from x_{t-h} and earlier: ridge on log x, refitted every ref steps on past pairs only"
    raw=x[:W].mean();z=np.log(x+1e-3*np.median(x[:W])+1e-12);T=len(z);L=[h,h+1,h+2]+[l for p in per for l in(p,p+1) if h<=l<W];m=z[:W//2].mean()
    mean=np.convolve(np.r_[np.full(23+h,m),z[:T-h]],np.ones(24)/24,'valid')[:T];F=np.column_stack([np.r_[np.full(l,m),z[:-l]] for l in L]+[mean,np.ones(T)]);g=np.full(T,m)
    for t in range(W//2,T,ref):
        e=t-h+1;s=slice(max(0,e-keep),e);a=F[s];w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@z[s]);lo,hi=np.quantile(z[s],[.01,.99]);g[t:t+ref]=np.clip(F[t:t+ref]@w,lo,hi)
    return np.exp(g)+.1*raw
def janet_scale(Afull,tr,per,h=1,lam=1.,panel=True):
    """history-dependent error scale of JANET (Eq. 6): one ridge per series, fitted once on the second half of the training part.
    Inputs: the series' own past scaled errors and, with panel=True, the panel mean of past scaled errors."""
    T,d=Afull.shape;L=[h,h+1,h+2]+[l for l in(per[0],per[0]+1) if l>=h];M=np.nan_to_num(Afull,nan=1.);pm=M.mean(1);S=np.empty((T,d));lag=lambda v,l:np.r_[np.ones(l),v[:-l]]
    P=[lag(pm,l) for l in L] if panel else [];r=slice(tr//2,tr)
    for i in range(d):
        X=np.column_stack([lag(M[:,i],l) for l in L]+P+[np.ones(T)]);a=X[r];w=np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@M[r,i]);S[:,i]=np.maximum(X@w,.1)
    return S
def pooled_ranks(n,m,k,delta=.1,B=1000,seed=0):
    """ranks (0-based, among n pooled scores) for Batch PI and CoJER when at most k of m test scores may exceed the threshold.
    Batch PI: smallest r with P(at least m-k test scores <= S_(r)) >= 1-delta (Lee et al., Eq. 13, exact law).
    CoJER: threshold family of Algorithm 3 with B draws for the template and B for calibration (Blain et al., Corollary 1)."""
    lo,hi=1,n
    while lo<hi:
        r=(lo+hi)//2
        if betabinom.cdf(k,m,n+1-r,r)>=1-delta:hi=r
        else:lo=r+1
    g=np.random.default_rng(seed)
    def draw():
        "sorted conformal p-values: positions of m test scores in a random ordering of n+m scores"
        o=np.empty((B,m))
        for b in range(B):o[b]=(1+np.sort(g.choice(n+m,m,replace=False,shuffle=False))-np.arange(m))/(n+1)
        return o
    P=draw();T=np.sort(draw(),0);l,u=-1,B-1
    while l<u:
        c=(l+u+1)//2
        if (P<T[c]).any(1).mean()<=delta:l=c
        else:u=c-1
    al=T[l][k-1] if l>=0 and k>0 else 0.
    return lo-1,rank(n,1-al)
def pooled(A,W,rk,h=1):
    "one threshold per rank for all series, from the pooled last W rows"
    T,d=A.shape;u=sorted(set(rk));O=np.full((T,len(rk)),np.nan)
    for t in range(W+h-1,T):x=np.partition(A[t-h+1-W:t-h+1].ravel(),u);O[t]=x[list(rk)]
    return O
def wtqa(A,X,X0,n0,a=.1,gam=.01,bw=.6,h=1,peer=False,every=1):
    """W-TQA (Tu and Giesecke, Algorithm 1), each series in turn as target and the others as calibration units, full feedback.
    peer=False: calibration scores are the peers' latest available ones (step t-h), so it can be used when all series are forecast together.
    peer=True : the published setting, where the peers' step-t outcomes are already known. Reference only: it sees outcomes no other method sees.
    X: T x d x p unit features observed with step t; X0: d x p mean over n0 earlier steps."""
    T,d=A.shape;mu=X0.copy();n=n0;al=np.full(d,a);Q=np.full(A.shape,np.nan);K=None
    for t in range(h,T):
        n+=1;mu+=(X[t-h]-mu)/n
        if t-h>=h:al+=gam*(a-(A[t-h]>Q[t-h]))
        if K is None or (t-h)%every==0:
            s=mu.std(0);z=mu/np.where(s>0,s,1);G=(z**2).sum(1);K=np.exp(-np.maximum(G[:,None]+G[None]-2*z@z.T,0)/(2*z.shape[1]*bw**2));np.fill_diagonal(K,0)
        s=A[t] if peer else A[t-h];o=np.argsort(s);C=np.cumsum(K[:,o],1);tot=1+C[:,-1];lv=np.maximum(al,1/tot);j=(C<((1-lv)*tot-1e-9)[:,None]).sum(1);Q[t]=np.where(lv>=1,0.,s[o][np.minimum(j,d-1)])
    return Q
METHODS=['scp','aci','tod','tow','janet','janet_own','cojer','batchpi','wtqa','static','static_season','static_aci','pilot','main','pilot_series','maxall','wtqa_peer']
def radii(E,tr,per,h=1,W=None,a=.1,delta=.1,only=None):
    "radii of every method for errors E (T x d, first tr rows are training)"
    want=lambda m:only is None or m in only
    cal=np.abs(E[tr//2:tr]);sg=cal.mean(0);ok=sg>1e-6;E=E[:,ok];cal=cal[:,ok];sg=sg[ok];F=np.abs(E)/sg;A=F[tr:];T,d=A.shape;W=W or min(500,T//3);k=tolerance(W,d,a,delta)
    def season(P):
        ph=np.arange(len(E))%P;c=ph[tr//2:tr];return (.1+np.array([cal[c==p].mean(0) for p in range(P)])/sg)[ph[tr:]]
    Q={};H=season(per[0]);R=lambda x,l:rollq(x,W,l,h);br=lambda x:np.broadcast_to(x,A.shape)
    if want('scp'):Q['scp']=R(A,1-a)
    if want('aci'):Q['aci']=aci(A,W,a,h=h)
    if want('tod'):Q['tod']=R(A/H,1-a)*H
    if want('tow'):H2=season(per[-1]) if len(per)>1 else H;Q['tow']=R(A/H2,1-a)*H2
    for m in('janet','janet_own'):
        if want(m):S=janet_scale(F,tr,per,h,panel=m=='janet')[tr:];Q[m]=R(kmax(A/S,k),1-delta)*S
    if want('cojer') or want('batchpi'):rb,rc=pooled_ranks(W*d,d,k,delta);O=pooled(A,W,(rc,rb),h);Q['cojer']=br(O[:,:1]);Q['batchpi']=br(O[:,1:])
    if want('wtqa') or want('wtqa_peer'):
        G=np.stack([F,E/sg],2);X0=G[tr//2:tr].mean(0)
        for m in('wtqa','wtqa_peer'):
            if want(m):Q[m]=wtqa(A,G[tr:],X0,tr-tr//2,a,h=h,peer=m=='wtqa_peer')
    if want('static'):Q['static']=br(R(kmax(A,k),1-delta))
    S=kmax(A/H,k)
    if want('static_season'):Q['static_season']=R(S,1-delta)*H
    if want('static_aci'):Q['static_aci']=aci(S,W,delta,h=h)*H
    if want('pilot'):g=shared_forecast(S,W,per,h)[:,None];Q['pilot']=R(S/g[:,0],1-delta)*g*H
    if want('main'):V=janet_scale(F,tr,per,h,panel=False)[tr:];s=kmax(A/V,k);g=shared_forecast(s,W,per,h)[:,None];Q['main']=R(s/g[:,0],1-delta)*g*V
    if want('pilot_series'):g=shared_forecast(np.median(A/H,1),W,per,h)[:,None];Q['pilot_series']=R(A/H/g,1-a)*H*g
    if want('maxall'):Q['maxall']=br(R(A.max(1),1-delta))
    return Q,A,dict(W=W,d=d,k=k,start=W+h-1)
def score(Q,A,info,a=.1):
    "metrics of one method; bad step = more than k series missed"
    s=info['start'];q,x=np.asarray(Q[s:]),A[s:];M=x>q;c=M.sum(1);v=c>info['k'];run=max(map(len,''.join('1' if b else '0' for b in v).split('0')))
    return dict(bad=float(v.mean()),repeat=float(v[1:][v[:-1]].mean()) if v[:-1].any() else 0.,longest=run,coverage=float(1-M.mean()),worst=float(np.quantile(c/info['d'],.99)),width=q.mean(0).astype('f4'),interval=(2*q+2/a*np.maximum(x-q,0)).mean(0).astype('f4'),misses=c.astype('u2'))
