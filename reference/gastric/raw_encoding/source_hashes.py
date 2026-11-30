"""Two I/O workers; per-file atomic checkpoints, safe resume, no source writes."""
from runlib import *
import concurrent.futures as cf, time, resource

def one(r):
    p=Path(r['wsi_path']);dest=RUN/'source_hashes'/(r['patient_id']+'.json');s=p.stat()
    assert (s.st_size,s.st_mtime_ns)==(int(r['size_bytes']),int(r['mtime_ns'])),str(p)
    if dest.exists():
        d=read(dest);assert d['path']==str(p) and d['size_bytes']==s.st_size and d['mtime_ns']==s.st_mtime_ns
        return d,True
    start=time.monotonic();digest=sha(p);s2=p.stat()
    assert (s.st_size,s.st_mtime_ns)==(s2.st_size,s2.st_mtime_ns),'source changed while hashing'
    d=dict(patient_id=r['patient_id'],patient_rank=int(r['patient_rank']),path=str(p),size_bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=digest,seconds=time.monotonic()-start,at=now(),meaning='current received file identity; no sender checksum available')
    js(dest,d);return d,False

def main():
    cohort=rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv');assert sha(PLAN/'SELECTED_300_PATIENTS_WSI.tsv')==read(PLAN/'COHORT_SELECTION_LOCK.json')['manifest_sha256']
    start=time.monotonic();done=[];resumed=0;errors=[]
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        fut={ex.submit(one,r):r for r in cohort}
        for f in cf.as_completed(fut):
            try:d,reused=f.result();done.append(d);resumed+=reused
            except Exception as e:errors.append(dict(patient_id=fut[f]['patient_id'],error=repr(e)))
            js(RUN/'checkpoints/SOURCE_HASH_PROGRESS.json',dict(at=now(),done=len(done),total=300,resumed=resumed,errors=errors,bytes=sum(d['size_bytes'] for d in done),elapsed_seconds=time.monotonic()-start,workers=2))
            if (len(done)+len(errors))%10==0:log('SOURCE_HASH_PROGRESS',done=len(done),errors=len(errors))
    done.sort(key=lambda d:d['patient_rank']);tsv(RUN/'results/SOURCE_WSI_SHA256.tsv',done)
    js(RUN/'results/SOURCE_HASH_ACCEPTANCE.json',dict(at=now(),passed=len(done)==300 and not errors,count=len(done),bytes=sum(d['size_bytes'] for d in done),manifest_sha256=sha(RUN/'results/SOURCE_WSI_SHA256.tsv'),elapsed_seconds=time.monotonic()-start,workers=2,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,errors=errors,sender_checksums_available=False,full_tile_decode_claim=False))
if __name__=='__main__':main()
