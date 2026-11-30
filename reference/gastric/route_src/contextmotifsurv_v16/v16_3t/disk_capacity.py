"""Original instance-worker forecast, with only physical disk/memory limits."""
import os
import numpy as np
import psutil
from .budget import METADATA_MARGIN, StorageBudgetBlock
from .instances_parallel import _identity, _instance_write_plan, LOG_BYTES, RESOURCE_BYTES, SHARD_JSON_BYTES
from .disk_available_budget import POLICY


def capacity(ctx, points, oracle_patches, ip, pending, maximum):
    if not pending:
        return 0, {}
    largest=max(sum(int(d)*(int(d)-1)//2 for d in np.diff(ip[start:end+1])) for start,end in pending)
    root=ctx.budget.root_for(ctx.result_dir)
    fs=os.statvfs(root);block=max(4096,fs.f_frsize,fs.f_bsize)
    name,_=_identity('capacity_forecast',*pending[0])
    plan=_instance_write_plan(ctx,name,largest,oracle_patches)
    batch_charged=0
    for path,(_,maximum_bytes) in plan.items():
        missing=sum(not parent.exists() for parent in path.parents if parent.is_relative_to(root))
        rounded=((maximum_bytes+block-1)//block)*block
        batch_charged+=rounded+max(8192,block)*(missing+1)
    per_worker=2*batch_charged+LOG_BYTES+RESOURCE_BYTES+3_000_000
    ledger=ctx.budget.snapshot();usage=ledger['usage']
    if usage.get('measurement')!=POLICY:
        raise ValueError('instance forecast requires actual-capacity allocator')
    device=str(root.stat().st_dev)
    local_reserved=sum(r['maximum_bytes'] for r in ledger['reservations'].values() if str(r['filesystem_device'])==device)
    local=usage['filesystem_available_by_device'][device]['available_bytes']-local_reserved-METADATA_MARGIN
    if root==ctx.data_root:
        from .multiroot_budget import PRIMARY_FLOOR
        local-=PRIMARY_FLOOR
    disk_workers=max(0,local//max(1,per_worker))
    primary_device=str(ctx.data_root.stat().st_dev)
    control_reserved=sum(r['maximum_bytes'] for r in ledger['reservations'].values() if str(r['filesystem_device'])==primary_device)
    control_free=usage['filesystem_available_by_device'][primary_device]['available_bytes']-control_reserved-METADATA_MARGIN
    disk_workers=min(disk_workers,max(0,control_free//(LOG_BYTES+RESOURCE_BYTES+2_000_000)))
    memory_per_worker=384_000_000+len(points)*24+oracle_patches*1024
    available_memory=max(0,psutil.virtual_memory().available-points.nbytes)
    memory_workers=available_memory//memory_per_worker
    count=min(maximum,int(disk_workers),int(memory_workers))
    if count<1:raise StorageBudgetBlock('insufficient actual disk/memory for one unchanged instance shard')
    return count,dict(largest_wedge_bound=largest,estimated_worker_disk_bytes=per_worker,
        estimated_four_file_batch_charged_bytes=batch_charged,four_file_batch_json_bound_bytes=SHARD_JSON_BYTES,
        estimated_private_memory_per_worker=memory_per_worker,available_memory=available_memory,
        forecast_workers_by_disk=int(disk_workers),forecast_workers_by_memory=int(memory_workers),
        forecast_is_guaranteed_upper_bound=False,project_quota_enforced=False)
