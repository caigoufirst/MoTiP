"""Bound CPU orchestration to 32 logical cores without touching GPU sessions."""
import functools
import os


def activate(policy_path):
    from local_method import runtime, formal_pipeline
    policy = runtime.read(policy_path)
    options = policy['options']
    if not policy.get('frozen') or options['CPU_affinity_union_limit'] != 32:
        raise ValueError('Validated 32-CPU execution policy required')
    allowed = set(c for cores in options['fold_cpu_affinity'].values() for c in cores)
    if len(allowed) != 30 or allowed != set(range(30)):
        raise ValueError('Unexpected five-fold CPU layout')
    original_run = formal_pipeline.run
    original_fold = formal_pipeline.fold_worker

    @functools.wraps(original_run)
    def run():
        os.sched_setaffinity(0, {31})
        return original_run()

    @functools.wraps(original_fold)
    def fold(number):
        # A child initially inherits the controller's single CPU. Restore the
        # declared worker pool before the original fold setup selects its slots.
        os.sched_setaffinity(0, allowed)
        return original_fold(number)

    formal_pipeline.run, formal_pipeline.fold_worker = run, fold
