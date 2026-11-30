"""Independent GLS implementation: symmetric whitening and eigensystem/least squares.
This module does not import decoder, noise, simulate or statistics.
"""
import numpy as np
def independent_prepare(X):
    X=np.asarray(X,float).reshape(-1,3);m=len(X)
    if not m:return dict(H=np.zeros((3,0)),V=np.zeros((3,3)),identifiable=np.zeros(3,bool),rank=0,condition=np.inf)
    J=np.ones((m,m));P=np.eye(m)-J/(m+1)
    B=np.eye(m)+(1/np.sqrt(m+1)-1)*J/m
    Z=B@X
    # LAPACK least-squares driver is used independently of production pseudoinverse construction.
    H,_,rank,s=np.linalg.lstsq(Z,B,rcond=1e-8)
    proj=np.linalg.lstsq(Z,Z,rcond=1e-8)[0]
    identifiable=np.linalg.norm(np.eye(3)-proj,axis=0)<=1e-8
    V=H@(np.eye(m)+J)@H.T
    return dict(H=H,V=V,identifiable=identifiable,rank=int(rank),condition=float(s[0]/s[-1]) if rank==3 else np.inf)
def independent_classify(b,se,ident):
    lo=b-1.959963984540054*se;hi=b+1.959963984540054*se
    out=np.empty(b.shape,np.int8)
    for j in range(3):
        if not ident[j]:out[j]=3;continue
        out[j]=np.select([lo[j]>.001,hi[j]<-.001,(lo[j]>=-.001)&(hi[j]<=.001)],[1,-1,0],default=2)
    return out
def independent_trapezoid(curve,sigmas):
    x=np.log10(sigmas);return sum((curve[...,i]+curve[...,i+1])*(x[i+1]-x[i])/2 for i in range(len(x)-1))/(x[-1]-x[0])

