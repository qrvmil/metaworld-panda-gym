"""Task-blind scoring; calibration is fitted exclusively on training demonstrations."""
import numpy as np

MODES=('cosine','centered','zscore','centroid')

def normalized_projection(hidden, projector):
    import torch
    h=hidden.float();p=projector.float()
    projected=torch.nn.functional.linear(h,p).norm(dim=-1)
    return float((projected/h.norm(dim=-1).clamp_min(1e-12)).mean().item())

def _matrix(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=5 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x 5 router scores')
    return x

def fit_calibration(x, labels):
    x=_matrix(x);labels=np.asarray(labels)
    if labels.shape!=(len(x),) or set(labels.tolist())!=set(range(5)):
        raise ValueError('Every expert needs labelled training calibration examples')
    # Equal weight for each task even if a future fit set is imbalanced.
    mean=np.mean([x[labels==j].mean(0) for j in range(5)],axis=0)
    variance=np.mean([((x[labels==j]-mean)**2).mean(0) for j in range(5)],axis=0)
    scale=np.sqrt(variance).clip(1e-8)
    z=(x-mean)/scale
    return {'mean':mean.tolist(),'scale':scale.tolist(),
            'centroids':[z[labels==j].mean(0).tolist() for j in range(5)]}

def candidate_scores(x, mode, calibration):
    x=_matrix(x)
    if mode=='cosine':return x
    c=calibration;mean=np.asarray(c['mean']);scale=np.asarray(c['scale'])
    if mode=='centered':return x-mean
    z=(x-mean)/scale
    if mode=='zscore':return z
    if mode=='centroid':return -((z[:,None,:]-np.asarray(c['centroids'])[None,:,:])**2).mean(-1)
    raise ValueError('Unknown router scoring mode')
