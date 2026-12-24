"""Direct h-step point forecasters. Each returns errors (T x d), nan before the longest lag; only rows before tr are used for fitting."""
import numpy as np
def lagset(per,h):return [h,h+1,h+2]+[l for p in per for l in(p,p+1) if l>=h]
def ridge(Y,per,tr,h=1,seed=0,lam=1.):
    T,d=Y.shape;lags=lagset(per,h);L=max(lags);E=np.full((T,d),np.nan)
    for i in range(d):
        y=Y[:,i];X=np.column_stack([y[L-l:T-l] for l in lags]+[np.ones(T-L)]);z=y[L:];n=tr-L;s=X[:n].std(0)+1e-9;s[-1]=1;Z=X/s
        w=np.linalg.solve(Z[:n].T@Z[:n]+lam*np.eye(Z.shape[1]),Z[:n].T@z[:n]);E[L:,i]=z-Z@w
    return E
def naive(Y,per,tr,h=1,seed=0):
    E=np.full(Y.shape,np.nan);E[h:]=Y[h:]-Y[:-h];return E
def nlinear(Y,per,tr,h=1,seed=0,n=60000,lam=1.):
    "one global linear model on a look-back window with the last value subtracted (N-Linear), least squares with a small ridge penalty"
    T,d=Y.shape;K=min(2*per[0],96);L=h+K-1;g=np.random.default_rng(seed);t=g.integers(L,tr,n);i=g.integers(0,d,n);lags=np.arange(h,h+K);X=np.column_stack([Y[t-l,i]-Y[t-h,i] for l in lags[1:]]+[np.ones(n)]);w=np.linalg.solve(X.T@X+lam*np.eye(K),X.T@(Y[t,i]-Y[t-h,i]));E=np.full(Y.shape,np.nan);last=Y[L-h:T-h];P=last+w[-1]
    for c,l in zip(w[:-1],lags[1:]):P=P+c*(Y[L-l:T-l]-last)
    E[L:]=Y[L:]-P;return E
def lgbm(Y,per,tr,h=1,seed=0,n=60000):
    import lightgbm as lgb;T,d=Y.shape;lags=lagset(per,h);L=max(lags);r=np.random.default_rng(seed);t=r.integers(L,tr,n);i=r.integers(0,d,n);f=lambda t,i:np.column_stack([Y[t-l,i] for l in lags]+[t%per[-1]])
    b=lgb.train(dict(objective='l2',num_leaves=31,learning_rate=.05,verbose=-1,num_threads=2,seed=seed,deterministic=True),lgb.Dataset(f(t,i),Y[t,i]-Y[t-h,i]),200);E=np.full(Y.shape,np.nan);tt=np.arange(L,T)
    for j in range(d):E[L:,j]=Y[L:,j]-Y[L-h:T-h,j]-b.predict(f(tt,np.full(len(tt),j)),num_threads=2)
    return E
ALL=dict(ridge=ridge,nlinear=nlinear,lgbm=lgbm,naive=naive)
