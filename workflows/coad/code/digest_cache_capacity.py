"""Increase only the bounded digest metadata capacity after original validation.

No array/image bytes are retained. The already-validated V1 hasher and its
metadata-on-every-use checks are unchanged. This prevents short-lived graph
chunk identities from evicting shared base-asset digests after a few scopes.
"""
def activate(policy_path):
    from local_method import runtime
    import verified_digest_cache
    policy = runtime.read(policy_path)
    capacity = policy['options']['digest_cache_max_entries_per_process']
    if not policy['frozen'] or policy['scientific_changes'] is not False or capacity != 400000:
        raise ValueError('Reviewed digest metadata capacity required')
    cache = verified_digest_cache._active
    if cache is None or not isinstance(cache, verified_digest_cache.VerifiedDigestCache):
        raise ValueError('Original verified digest cache must already be active')
    cache.max_entries = int(capacity)
    runtime.atomic_json(runtime.WORK/'audit/measurement_execution/digest_capacity'/(str(runtime.os.getpid())+'.json'),
                        dict(passed=True, at=runtime.now(), policy=runtime.artifact(policy_path),
                             original_algorithm_unchanged=True, max_entries=capacity,
                             caches_file_digests_and_identity_metadata_only=True, image_arrays_cached=False))
