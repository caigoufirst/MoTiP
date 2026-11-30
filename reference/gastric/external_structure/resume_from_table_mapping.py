"""Continue EXT5 table-convention checkpoints without source-confirmation fiction."""
from common4 import *
import argparse,subprocess
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if args.verify_only:
        from check_delivery import main as check
        check();return
    if not (RUN/'ANALYSIS_LOCK.json').exists():
        from admit_table import main as admit
        admit()
    else:
        lock=read(RUN/'ANALYSIS_LOCK.json');assert lock['mapping_lock_sha256']==sha(RUN/'MAPPING_LOCK.json');assert lock['source_semantics_confirmed'] is False
    if not (RUN/'CLINICAL_OFFSET_INVARIANCE.json').exists():
        from validate_ct_invariance import main as probes
        probes()
    if not (RUN/'results/CT_SHARED_INPUTS_COMPLETE.json').exists():
        from run_ct_saved import main as ct
        ct()
    if not (RUN/'results/S_STRUCTURES_COMPLETE.json').exists():
        from analyze_sb import main as sb
        sb()
    if not (RUN/'results/OS_ALL_SCENARIOS_COMPLETE.json').exists():
        from os_scenarios import main as outcome
        outcome()
    if not (RUN/'results/INDEPENDENT_FORWARD_ACCEPTANCE.json').exists():
        from independent_check import main as independent
        independent()
    if not (RUN/'results/INDEPENDENT_STATISTICS_ACCEPTANCE.json').exists():
        from verify_statistics import main as statistics
        statistics()
    if not (RUN/'VALIDATION_COMPLETE.json').exists():
        from deliver_ext5 import main as deliver
        deliver()
    if not (RUN/'results/FINDINGS_MAINTENANCE_RECEIPT.json').exists():
        subprocess.run(['python3',str(RUN/'code/maintain_ext5_findings.py')],check=True)
    from seal_ext5 import main as seal
    seal()
if __name__=='__main__':main()
