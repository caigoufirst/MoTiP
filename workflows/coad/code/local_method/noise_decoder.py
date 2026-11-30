"""Blind known-covariance GLS. Receives numeric arrays and fixed thresholds only."""
import numpy as np
NEGATIVE, ZERO, POSITIVE, UNCERTAIN, NONIDENTIFIABLE = -1,0,1,2,3
def prepare(X,C,relative_cutoff=1e-8,coordinate_tolerance=1e-8):
    X=np.asarray(X,dtype=float);C=np.asarray(C,dtype=float)
    assert X.ndim==2 and X.shape[1]==3 and C.shape==(len(X),len(X))
    if len(X):
        B=np.linalg.solve(np.linalg.cholesky(C),np.eye(len(X)))
        Z=B@X;u,s,vh=np.linalg.svd(Z,full_matrices=False)
    else:B=np.empty((0,0));u=np.empty((0,0));s=np.empty(0);vh=np.empty((0,3))
    keep=s>(s[0]*relative_cutoff if len(s) else 0.)
    row=vh[keep];res=np.linalg.norm(np.eye(3)-row.T@row,axis=0)
    H=(row.T/s[keep])@u[:,keep].T@B if keep.any() else np.zeros((3,len(X)))
    V=H@C@H.T
    return dict(H=H,V=V,identifiable=res<=coordinate_tolerance,coordinate_residual=res,
                singular_values=s,rank=int(keep.sum()),
                condition=float(s[0]/s[-1]) if keep.sum()==3 else np.inf,
                retained_condition=float(s[0]/s[keep][-1]) if keep.any() else np.inf)
def classify(beta,se,identifiable,half_width=.001,z=1.959963984540054):
    beta=np.asarray(beta);se=np.asarray(se)
    lo=beta-z*se;hi=beta+z*se
    ans=np.full(beta.shape,UNCERTAIN,dtype=np.int8)
    ans[lo>half_width]=POSITIVE;ans[hi<-half_width]=NEGATIVE
    ans[(lo>=-half_width)&(hi<=half_width)]=ZERO
    ans[~np.broadcast_to(np.asarray(identifiable).reshape((3,)+(1,)*(beta.ndim-1)),beta.shape)]=NONIDENTIFIABLE
    return ans,lo,hi
def apply(prepared,y,sigma):
    """y: rows x arbitrary numeric columns; no rule, method or truth argument."""
    y=np.asarray(y,float)
    beta=prepared['H']@y
    se=sigma*np.sqrt(np.maximum(np.diag(prepared['V']),0))
    answers,lo,hi=classify(beta,se[:,None],prepared['identifiable'])
    return beta,answers,lo,hi

