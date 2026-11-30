"""Stable prediction identity while retaining the verified physical state code."""
from .runtime import *
single_threads()
import fcntl
import pickle
from .state_store import StateStore as PhysicalStateStore
from .complete_model import bound_single,forward
from .model_procedure import dump_pickle
from .model_identity import fingerprint


class StateStore(PhysicalStateStore):
    def predict(self,model,state):
        if self.row['patient_id'] in model['training_patient_ids']:raise ValueError('Formal perturbation cannot evaluate a fitted patient')
        self.verify_measured_state(state['root'])
        identity=dict(model_id=model['model_id'],model_parameters_sha256=fingerprint(model),state_receipt=state['receipt'],
                      patient_id=self.row['patient_id'],dictionary_id=self.base['dictionary_id'],original_physical_id=self.baseline_id,
                      forward_code=artifact(Path(__file__).with_name('complete_model.py')))
        out=WORK/'results/forwards'/model['model_id']/self.row['patient_id']/state['state_id'];out.mkdir(parents=True,exist_ok=True);rp=out/'COMPLETE.json'
        with (out/'run.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX)
            compatible=reusable(rp,identity)
            # Only old, explicitly accepted synthetic engineering fixtures may
            # carry a pickle-memo hash. Never infer a formal model equivalence.
            if not compatible and rp.exists() and model['model_id'].startswith('SYNTHETIC_'):
                old=read(rp);migration=WORK/'audit/MODEL_IDENTITY_MIGRATION_V1.json'
                if migration.exists():
                    entries=read(migration)['models'].get(model['model_id'],{})
                    old_input=old['input'];adjusted=dict(old_input,model_parameters_sha256=identity['model_parameters_sha256'])
                    compatible=(entries.get('stable_fingerprint')==identity['model_parameters_sha256'] and
                                old_input.get('model_parameters_sha256') in entries.get('accepted_legacy_pickle_hashes',[]) and
                                adjusted==clean(identity) and reusable(rp,old_input) and
                                entries.get('frozen_model_artifact',{}).get('sha256')==sha(entries['frozen_model_artifact']['path']))
            if compatible:
                with (out/'forward.pkl').open('rb') as f:return pickle.load(f)
            if rp.exists():raise ValueError('Committed forward identity/checksum changed')
            attempt=out/'attempts'/(now().replace(':','-')+'.json');atomic_json(attempt,dict(at=now(),input=identity,status='started',logical_state_charge=state['state_id']))
            data=bound_single(self.template,self.index,state['summary'],state['receipt']['sha256'])
            prediction=forward(model,data,[state['summary']],[0]);prediction.update(patient_id=self.row['patient_id'],state_id=state['state_id'],model_id=model['model_id'],dictionary_id=self.base['dictionary_id'],baseline_physical_id=self.baseline_id,
                risk730_supported=model['risk730_supported'],state_receipt=state['receipt'])
            dump_pickle(out/'forward.pkl',prediction)
            atomic_json(out/'prediction.json',dict(patient_id=self.row['patient_id'],state_id=state['state_id'],model_id=model['model_id'],eta=float(prediction['eta'][0]),risk730=float(prediction['risk730'][0]),risk730_supported=model['risk730_supported'],
                        complete_eta_accounting=prediction['complete_eta_accounting'],baseline_physical_id=self.baseline_id,input=identity,at=now()))
            atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/'forward.pkl'),artifact(out/'prediction.json')],model_identity_scheme='semantic_parameters_v1',at=now()))
            atomic_json(attempt,dict(at=now(),input=identity,status='completed',logical_state_charge=state['state_id'],receipt=artifact(rp)))
            return prediction
