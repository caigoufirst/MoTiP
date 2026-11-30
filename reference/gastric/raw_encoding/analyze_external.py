from runlib import *
import subprocess

def main():
    ext=RUN/'external_runtime';code='import sys\nsys.path.insert(0,'+repr(str(ext/'code'))+')\nfrom external_analysis import main\nmain()\n'
    with (RUN/'logs/external_analysis.log').open('a') as out:p=subprocess.run(['bash',str(LAUNCHER)],input=code,env=dict(os.environ,V16_CPU_AFFINITY='18'),stdout=out,stderr=subprocess.STDOUT,text=True)
    assert p.returncode==0,'Analysis failed; preserve state checkpoints and inspect log'
    result=read(ext/'results/ANALYSIS_COMPLETE.json');js(RUN/'results/X4_COMPLETE.json',result)
    stage=read(RUN/'STAGE_GATE_STATUS.json');stage['at']=now();stage['stages']['X4']=dict(status='all_estimable_admitted_analyses_complete',CT='pending',OS='pending');stage['stages']['X5']=dict(status='ready_independent_acceptance_and_delivery');js(RUN/'STAGE_GATE_STATUS.json',stage);js(RUN/'checkpoints/X4_CHECKPOINT.json',result)
if __name__=='__main__':main()
