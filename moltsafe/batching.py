"""Bounded submission groups for independent host-side inference tasks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
import sys
import time


def batched_map(function, items, batch_size=1):
    """Yield (item, result) as each finishes; only the caller publishes shared outputs.

    At most batch_size tasks are submitted together. vLLM's max_num_seqs sets
    engine concurrency separately. Size one preserves the original serial path.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if batch_size == 1:
        for item in items:
            yield item, function(item)
        return
    pending = iter(items)
    pool = ThreadPoolExecutor(max_workers=batch_size)
    try:
        while batch := list(islice(pending, batch_size)):
            started = time.monotonic()
            print(f"Submitting batch of {len(batch)} tasks (limit {batch_size})", file=sys.stderr, flush=True)
            futures = {pool.submit(function, item): item for item in batch}
            for future in as_completed(futures):
                yield futures[future], future.result()
            print(f"Batch completed in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
    finally:
        # Do not leave requests running when a stage returns or raises.
        pool.shutdown(wait=True, cancel_futures=True)
