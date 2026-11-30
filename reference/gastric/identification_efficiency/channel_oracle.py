from common import *
def gap_labels(labels,runner,gap,h):
    out=labels.copy()
    choose=(labels==2)&((h>gap)|((h==gap)&(runner<2))) if h>0 else np.zeros(len(labels),bool)
    out[choose]=runner[choose]
    return out

def full20_labels(d2,h):
    # Separate implementation: all twenty centered distances, no runner or gap.
    centered=d2-d2.min(axis=1,keepdims=True)
    centered[:,2]+=h
    return np.argmin(centered,axis=1).astype(np.int32)

