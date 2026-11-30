"""Atomic finite multi-category reservations under the existing real ledger.

One real active-inventory scan per acquire/release transaction. Every category,
device, path scope, owner and full cumulative byte bound remains independent.
This helper neither caches active files nor changes the adopted ledger schema.
"""
import os
import uuid
from itertools import islice
import psutil

from .budget import METADATA_MARGIN, now
from .multiroot_budget import MultiRootStorageBudget, POLICY_KEY


def acquire_many(parent, requests):
    requests = list(islice(requests, 9))
    if not isinstance(parent, MultiRootStorageBudget) or not 1 <= len(requests) <= 8:
        raise ValueError('finite nonempty MultiRoot reservation transaction required')
    for label, maximum, category in requests:
        if type(maximum) is not int or maximum <= 0 or category not in ('permanent', 'scratch'):
            raise ValueError('invalid reservation category/byte bound')
    pid, created = os.getpid(), psutil.Process().create_time()
    keys = []
    with parent.locked():
        ledger = parent._read()
        if POLICY_KEY not in ledger:
            raise ValueError('MultiRoot policy must already be adopted')
        usage = parent._usage(ledger)
        for label, maximum, category in requests:
            scope = parent._admit_label(ledger, label, category)
            row = {'label':str(label),'maximum_bytes':maximum,'category':category,
                   'pid':pid,'process_create_time':created,'UTC':now(),**scope}
            parent._preflight(usage, ledger['reservations'], row, metadata_bytes=METADATA_MARGIN)
            key = uuid.uuid4().hex
            keys.append(key)
            ledger['reservations'][key] = row
            ledger['history'].append({'UTC':now(),'event':'reserve','id':key,**row})
        ledger['usage'] = usage
        parent._save(ledger, usage)
    return keys


def release_many(parent, keys, status='complete'):
    keys = list(islice(keys, 9))
    if not keys:
        return
    if (not isinstance(parent, MultiRootStorageBudget) or len(keys) > 8 or len(set(keys)) != len(keys)
            or status not in ('complete', 'failed_retained')):
        raise ValueError('invalid finite release transaction')
    pid, created = os.getpid(), psutil.Process().create_time()
    with parent.locked():
        ledger = parent._read()
        if POLICY_KEY not in ledger:
            raise ValueError('MultiRoot policy must already be adopted')
        # Validate every row before mutating even the in-memory ledger.
        for key in keys:
            row = ledger['reservations'][key]
            if row['pid'] != pid or row['process_create_time'] != created:
                raise ValueError('reservation transaction belongs to another process')
        usage = parent._usage(ledger)
        for key in keys:
            row = ledger['reservations'].pop(key)
            ledger['history'].append({'UTC':now(),'event':'release','id':key,
                'status':status,'reservation':row,'usage':usage})
        ledger['usage'] = usage
        ledger['peak_total_bytes'] = max(ledger.get('peak_total_bytes',0),usage['total_bytes'])
        parent._save(ledger, usage)
