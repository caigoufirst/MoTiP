from runtime import *
pin(113);protect()
import traceback
try:
    from measure import measure
    results=[]
    for patient in ['TCGA-BR-7703','TCGA-3M-AB47','TCGA-CD-8524']:
        print('MEASURE',patient,flush=True)
        receipt=measure(patient,verify=True);results.append(receipt)
        print('PASSED',patient,receipt['windows'],receipt['seconds'],receipt['peak_rss_GiB'],flush=True)
        write(ROOT/'results/PT0_measurement_progress.json',dict(status='running',patients=results))
    write(ROOT/'results/PT0_measurement_verification.json',dict(status='passed',patients=results))
except BaseException:
    write(ROOT/'logs/pt0_measure_failure.json',dict(error=traceback.format_exc()))
    raise
