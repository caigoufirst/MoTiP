"""Check fresh bootstrap clinical Cox optima independently of the library solver."""
import peak_experiment as e
from peak_experiment import np,ROOT
import multiprocessing as mp,os
DATA=None

def init():os.sched_setaffinity(0,{48+(mp.current_process()._identity[0]-1)%8})

def check(slot):
    s=DATA.splits[slot];root=ROOT/'folds'/e.original.folder(s)/'peaks/CT';count=0;worst=[]
    paths=list((root/'ensemble').glob('rep*/clinical.pkl'))+list((root/'tuning').glob('*/ensemble/rep*/clinical.pkl'))
    assert len(paths)==80
    for p in paths:
        c=e.undump(p)
        for label,b in [('full',c['base'])]+[(str(i),q['model']) for i,q in enumerate(c['cross'])]:
            tr=b['training_rows'];x=e.coarse.clinical_transform(DATA,b['state'],tr)
            obj=e.CoxObjective(x,DATA.y[tr],np.zeros(x.shape[1]),0.)
            grad=float(abs(obj(b['model'].coef_)[1]).max());assert np.isfinite(grad)
            worst.append(dict(gradient=grad,path=str(p),component=label,training_rows=len(tr),unique_patients=len(set(tr))))
            count+=1
    return dict(slot=slot,fits=count,worst=sorted(worst,key=lambda q:q['gradient'],reverse=True)[:3])

if __name__=='__main__':
    os.sched_setaffinity(0,{56});DATA=e.load_data()
    with mp.get_context('fork').Pool(8,initializer=init) as pool:results=pool.map(check,range(30))
    worst=sorted([q for v in results for q in v['worst']],key=lambda q:q['gradient'],reverse=True)
    maximum=worst[0]['gradient']
    e.write(ROOT/'results/bootstrap_clinical_audit.json',dict(status='passed' if maximum<=2e-5 else 'needs_review',
        UTC=e.original.now(),fits=sum(v['fits'] for v in results),maximum_event_normalized_gradient=maximum,
        threshold=2e-5,worst=worst[:10],source_sha256=e.sha(e.Path(__file__))))
    print('CLINICAL AUDIT',sum(v['fits'] for v in results),maximum,flush=True)
