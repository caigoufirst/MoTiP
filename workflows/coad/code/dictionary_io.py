"""Reuse a committed scope dictionary without loading all K50 arrays per worker.

New dictionaries still call the unmodified original fitter with the same inputs.
One shared proof verifies every K50 artifact and source receipt; reuse requires
unchanged complete file identities, using the same source-attestation contract.
"""
import fcntl
import numpy as np
from local_method.runtime import *
from shared_source_attestation import stamp, unchanged

_installed=False


def descriptor_proof(rows):
    identity=dict(producer=artifact(__file__),rows=[(r['patient_id'],r['file_id']) for r in rows])
    root=WORK/'audit/dictionary_source_attestation_v1'/object_sha(identity)
    root.mkdir(parents=True,exist_ok=True)
    rp=root/'COMPLETE.json'
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if rp.exists():
            r=read(rp)
            if not r.get('passed') or r['input']!=clean(identity) or not unchanged(r['source_stamps']):
                raise ValueError('Shared K50 descriptor source changed')
            return r
        stamps=[];receipts=[]
        for row in rows:
            dr=WORK/'datasets/local_dictionary'/row['file_id']/'COMPLETE.json'
            fr=WORK/'datasets/features'/row['file_id']/'COMPLETE.json'
            r=read(dr)
            before=[stamp(dr),stamp(fr),*[stamp(a['path']) for a in r['artifacts']]]
            if r['input']['feature_receipt_sha256']!=sha(fr) or r['input']['code_sha256']!=sha(WORK/'code/local_method/dictionary.py'):
                raise ValueError('K50 feature/code provenance changed')
            if not reusable(dr,r['input']) or not unchanged(before):raise ValueError('Invalid/unstable K50 source')
            stamps.extend(before);receipts.append(artifact(dr))
        if not unchanged(stamps):raise ValueError('K50 sources changed while attesting')
        record=dict(passed=True,input=identity,at=now(),source_stamps=stamps,descriptor_receipts=receipts)
        atomic_json(rp,record);return clean(record)


def get_dictionary(provider,tr,original):
    scope,ids=provider.scope(tr)
    if scope in provider.dictionary_cache:return provider.dictionary_cache[scope]
    proof=descriptor_proof(provider.rows)
    identity=dict(scope_id=scope,training_patient_ids=list(ids),descriptor_receipts=proof['descriptor_receipts'],
                  code_sha256=sha(WORK/'code/local_method/dictionary.py'))
    did=object_sha(identity);root=WORK/'models/dictionaries'/did;rp=root/'COMPLETE.json'
    if not rp.exists():return original(provider,tr)
    with (root/'run.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if not reusable(rp,identity):raise ValueError('Invalid committed scope dictionary')
        with np.load(root/'dictionary.npz',allow_pickle=False) as z:values={k:z[k] for k in z.files}
    if not unchanged(proof['source_stamps']):raise ValueError('Dictionary source changed during reuse')
    result=dict(id=did,directory=root,values=values,scope_id=scope,training_patient_ids=ids)
    provider.dictionary_cache[scope]=result
    return result


def install():
    global _installed
    if _installed:return
    from local_method.feature_provider import FeatureProvider
    original=FeatureProvider.dictionary
    def dictionary(self,tr):return get_dictionary(self,tr,original)
    FeatureProvider.dictionary=dictionary;_installed=True


def activate(policy_path):
    p=read(policy_path)
    a=next(a for a in p['adapter_files'] if a['path']==str(Path(__file__)))
    if not p['frozen'] or artifact(__file__)!=a:raise ValueError('Frozen dictionary I/O adapter required')
    gate=WORK/'audit/DICTIONARY_IO_VALIDATION.json'
    if artifact(gate) not in p['validations'] or not read(gate).get('passed'):raise ValueError('Dictionary cache equivalence gate required')
    install()
