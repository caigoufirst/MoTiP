"""Frozen CPU postprocessor isolated with bounded waits and owned cleanup.

Historical CUDA timeout causation remains unresolved; isolation is engineering.
"""
import socket,struct,pickle,subprocess,os,time
from .runtime import ROOT,PYTHON,LOG,THREAD_ENV

def send(sock,value):
    data=pickle.dumps(value,protocol=5);sock.sendall(struct.pack('!Q',len(data))+data)

def receive(sock):
    def exact(n):
        chunks=[]
        while n:
            block=sock.recv(min(n,8<<20))
            if not block:raise EOFError('CPU postprocessor connection ended')
            chunks.append(block);n-=len(block)
        return b''.join(chunks)
    n=struct.unpack('!Q',exact(8))[0]
    return pickle.loads(exact(n))

def serve(fd):
    import sys,numpy as np,torch,cv2
    from .cells import SOURCE
    sys.path.insert(0,str(SOURCE))
    from cellvit.models.cell_segmentation.postprocessing import DetectionCellPostProcessor
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    post=DetectionCellPostProcessor(nr_types=6,magnification=40)
    sock=socket.socket(fileno=fd)
    while True:
        request=receive(sock)
        if request is None:break
        try:
            predictions={k:torch.from_numpy(v) for k,v in request.items()}
            instance,cells=post.post_process_batch(predictions)
            send(sock,{'instance':instance.numpy(),'cells':cells})
        except BaseException:
            import traceback
            send(sock,{'error':traceback.format_exc()});raise
    sock.close()

class IsolatedPostprocessor:
    def __init__(self,slot):
        local,remote=socket.socketpair();self.socket=local
        # A stalled tile is an engineering failure, never an omitted tile.
        local.settimeout(600);self.closed=False
        cpus=[]
        for part in os.environ.get('V16_ORIGINAL_ALLOWED_CPUS','0-31').split(','):
            a=part.split('-');cpus.extend(range(int(a[0]),int(a[-1])+1))
        cpu=cpus[8+slot]
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['V16_3P_GPU_UUID']=''
        log=LOG/'postprocess'/f'slot{slot}.{time.time_ns()}.log';log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as stream:
            self.process=subprocess.Popen(['python'],executable=str(PYTHON),stdin=subprocess.PIPE,stdout=stream,
                stderr=subprocess.STDOUT,pass_fds=[remote.fileno()],env=env,cwd=ROOT)
        code=f'import os\nos.sched_setaffinity(0,[{cpu}])\nfrom contextmotifsurv_v16.v16_3p.runtime import execute\nfrom contextmotifsurv_v16.v16_3p.cpu_postprocess import serve\nexecute("CPU_postprocess_slot{slot}",lambda:serve({remote.fileno()}))\n'
        try:
            self.process.stdin.write(code.encode());self.process.stdin.close()
        except BaseException:
            self.close(abort=True)
            raise
        finally:remote.close()
    def post_process_batch(self,predictions):
        import torch
        if self.process.poll() is not None:
            raise RuntimeError(f'CPU postprocessor exited {self.process.returncode}')
        names=('nuclei_binary_map','nuclei_type_map','hv_map')
        send(self.socket,{k:predictions[k].detach().cpu().numpy() for k in names})
        try: result=receive(self.socket)
        except (TimeoutError, OSError, EOFError) as exc:
            self.close(abort=True)
            raise RuntimeError('CPU postprocessor failed or exceeded 600s; tile uncommitted') from exc
        if 'error' in result:raise RuntimeError(result['error'])
        return torch.from_numpy(result['instance']),result['cells']
    def close(self,abort=False):
        if self.closed:return
        self.closed=True
        if not abort:
            try:send(self.socket,None)
            except (BrokenPipeError,OSError):pass
        self.socket.close()
        if abort and self.process.poll() is None:self.process.terminate()
        try:self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill();self.process.wait(timeout=10)
            if not abort:raise RuntimeError('CPU postprocessor did not stop; owned child killed')
        if not abort:assert self.process.returncode==0,'CPU postprocessor failed'
