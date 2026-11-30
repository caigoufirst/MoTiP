"""Shared configurable entry. Each implemented stage must pass its own gates."""
import argparse
from common import config,log

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--stage',required=True,choices=['environment','intake','fixtures','graph-fixtures','model-fixtures','target-selection-fixtures','perturbation-fixtures','nested-fixtures','integration-fixtures','svd-fixtures','union-fixtures','pilot','pilot-graph','cohort-qc','cache-equivalence',
        'build-release','verify-release','cohort-encode','geometry','local','analysis-lock','dictionaries','measurements','train','perturb','statistics','accept','report','execute'])
    a=p.parse_args();c=config(a.config)
    if a.stage=='environment':
        from runtime import environment_lock
        result=environment_lock(c);log('ENVIRONMENT',ready=result['ready'],failures=result['import_failures'])
        return 0 if result['ready'] else 2
    if a.stage=='intake':
        from intake import run
        run(c)
    elif a.stage=='fixtures':
        from fixtures import run
        run(c)
    elif a.stage=='pilot':
        from frontend import pilot
        pilot(c)
    elif a.stage=='graph-fixtures':
        from graph_fixtures import run
        run(c)
    elif a.stage=='model-fixtures':
        from model_fixtures import run
        run(c)
    elif a.stage=='target-selection-fixtures':
        from target_selection_fixtures import run
        run(c)
    elif a.stage=='pilot-graph':
        from pilot_graph import run
        run(c)
    elif a.stage=='perturbation-fixtures':
        from perturbation_fixtures import run
        run(c)
    elif a.stage=='nested-fixtures':
        from nested_fixtures import run
        run(c)
    elif a.stage=='cohort-qc':
        from cohort import complete_qc
        complete_qc(c)
    elif a.stage=='cache-equivalence':
        from cache_equivalence import run
        run(c)
    elif a.stage=='integration-fixtures':
        from integration_fixtures import run
        run(c)
    elif a.stage=='union-fixtures':
        from union_fixtures import run
        run(c)
    elif a.stage=='svd-fixtures':
        from svd_fixtures import run
        run(c)
    elif a.stage=='build-release':
        from release import build
        build(c)
    elif a.stage=='verify-release':
        from release import verify_release
        result=verify_release(c);log('RELEASE_VERIFIED',code_identity=result['code_identity'],sha256=result['release_sha256'])
    elif a.stage=='cohort-encode':
        from cohort import complete_encoding
        complete_encoding(c)
    elif a.stage in ['geometry','local','analysis-lock','dictionaries','measurements','train','perturb']:
        import pipeline
        getattr(pipeline,{'local':'complete_local','analysis-lock':'analysis_lock'}.get(a.stage,a.stage))(c)
    elif a.stage=='statistics':
        from inference import run
        run(c)
    elif a.stage=='accept':
        from acceptance import run
        run(c)
    elif a.stage=='report':
        from report import run
        run(c)
    elif a.stage=='execute':
        from cohort import complete_encoding
        from pipeline import geometry,complete_local,analysis_lock,dictionaries,measurements,train,perturb
        from inference import run as statistics
        from acceptance import run as acceptance
        from report import run as report
        for function in [complete_encoding,geometry,complete_local,analysis_lock,dictionaries,measurements,train,perturb,statistics,acceptance,report]:
            log('STAGE_BEGIN',stage=function.__module__+'.'+function.__name__);function(c)
    return 0

if __name__=='__main__':raise SystemExit(main())
