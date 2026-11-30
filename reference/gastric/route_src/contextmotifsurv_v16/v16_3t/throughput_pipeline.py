"""One bounded, ordered inference window shared by the two storage routes."""
from .throughput_compute import MAX_IN_FLIGHT


def compute_verified_window(ctx, oracle, window, engine, verifier, queue, binding):
    """Overlap owned CPU children without moving the commit or recovery boundary.

    The caller retains every complete output in queue until its own scientific
    receipt commits. The engine retains incomplete predictions on failure.
    This function never writes a receipt, starts a process, or changes slots.
    """
    if (not 1 <= len(window) <= MAX_IN_FLIGHT or queue.items or engine.pending
            or verifier.pending is not None):
        raise ValueError('new window requires empty queues and one or two tiles')
    ordinals = [int(tile['tile_ordinal']) for tile in window]
    if ordinals[0] == 0 or any(b != a + 4 for a, b in zip(ordinals, ordinals[1:])):
        raise ValueError('preserve consecutive original slot order and first-tile gate')
    for tile in window:
        engine.fill(tile, outstanding_elsewhere=len(queue.items))
    verified = []
    for _ in window:
        item = engine.finish_head(ctx, oracle)
        queue.append(item)
        engine.start_head()
        if verifier.pending is not None:
            with engine.timings.measure('verifier_receive_wait'):
                verified.append(verifier.receive())
        with engine.timings.measure('verifier_send'):
            verifier.submit(item['tile'], item['table'], item['arrays'], binding)
    with engine.timings.measure('verifier_receive_wait'):
        verified.append(verifier.receive())
    return list(queue.items), verified
