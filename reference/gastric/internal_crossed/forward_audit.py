from abl_utils import *

def audited_call(category,patient,state,fn,*args):
    path=RUN/'logs'/('forwards_'+str(os.getpid())+'.jsonl');call=hashlib.sha256(f'{os.getpid()}|{time.time_ns()}|{category}|{state}'.encode()).hexdigest()[:24]
    def append(status,**kw):
        with path.open('a') as f:f.write(json.dumps(dict(at=now(),call_id=call,category=category,patient_id=patient,state_id=state,status=status,**kw))+'\n')
    append('started')
    try:result=fn(*args)
    except Exception as e:append('failed',error=repr(e));raise
    append('succeeded');return result
