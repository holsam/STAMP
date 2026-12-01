'''
STAMP: shared per-item multiprocessing helper
'''

# Import external dependencies
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Thread
from threadpoolctl import threadpool_limits
from typing import TypeVar

# Import internal STAMP objects
from stamp.utils.log import get_worker_log_config, init_worker_logging, log

# T: item type for worker helpers
T = TypeVar('T')
# R: worker result type for worker helpers
R = TypeVar('R')

# _init_worker: worker logging plus one BLAS/OpenMP thread per worker, since the pool itself supplies the parallelism
def _init_worker(level_name: str, log_path: Path | None) -> None:
    threadpool_limits(limits=1)
    init_worker_logging(level_name, log_path)

# _new_pool: process pool with worker logging and single-threaded BLAS
def _new_pool(max_workers: int) -> ProcessPoolExecutor:
    level_name, log_path = get_worker_log_config()
    return ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(level_name, log_path))

# worker_pool: pooled executor when max_workers > 1, else no-op context
def worker_pool(max_workers: int) -> ProcessPoolExecutor | nullcontext:
    return _new_pool(max_workers) if max_workers > 1 else nullcontext()

# run_parallel: run worker_fn(item) for each item, sequentially in-process if max_workers <= 1, else pooled
def run_parallel[T, R](
    items: list[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int = 1,
    label: str,
    on_success: Callable[[T, R], None] | None = None,
    on_error: Callable[[T, Exception], None] | None = None,
    pool: ProcessPoolExecutor | None = None,
    progress_total: int | None = None,
    progress_offset: int = 0,
) -> list[R]:
    total = len(items)
    if total == 0:
        return []
    # progress_total lets callers define an overall total to report against (eg if using batches)
    report_total = progress_total if progress_total is not None else total
    report_every = max(1, report_total // 10)
    results: list[R] = []

    # _handle: per-item bookkeeping
    def _handle(item: T, index: int, get_result: Callable[[], R]) -> None:
        try:
            result = get_result()
        except Exception as exc:
            if on_error is None:
                raise
            on_error(item, exc)
        else:
            if on_success is not None:
                on_success(item, result)
            results.append(result)
        reported_index = progress_offset + index
        if reported_index % report_every == 0 or reported_index == report_total:
            log.progress(f'{label}: {reported_index}/{report_total} complete')

    if max_workers <= 1 or total == 1:
        for index, item in enumerate(items, start=1):
            _handle(item, index, lambda item=item: worker_fn(item))
        return results

    # use the provided pool when given
    if pool is not None:
        future_to_item = {pool.submit(worker_fn, item): item for item in items}
        for index, future in enumerate(as_completed(future_to_item), start=1):
            item = future_to_item[future]
            _handle(item, index, future.result)
        return results

    with _new_pool(max_workers) as owned_pool:
        future_to_item = {owned_pool.submit(worker_fn, item): item for item in items}
        for index, future in enumerate(as_completed(future_to_item), start=1):
            item = future_to_item[future]
            _handle(item, index, future.result)
    return results

# _call_indexed: wrapper pairing a worker's result with its original index
def _call_indexed(worker_fn: Callable[[T], R], indexed: tuple[int, T]) -> tuple[int, R]:
    index, item = indexed
    return index, worker_fn(item)

# run_parallel_ordered: call run_parallel but return results in input order (for order-sensitive call sites, e.g. feature matrices)
def run_parallel_ordered(
    items: list[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int = 1,
    label: str,
    pool: ProcessPoolExecutor | None = None,
    progress_total: int | None = None,
    progress_offset: int = 0,
) -> list[R]:
    indexed_results = run_parallel(
        list(enumerate(items)),
        partial(_call_indexed, worker_fn),
        max_workers=max_workers,
        label=label,
        pool=pool,
        progress_total=progress_total,
        progress_offset=progress_offset,
    )
    return [result for _, result in sorted(indexed_results, key=lambda pair: pair[0])]

# thread_map: apply Callable over each item in order, chunked across a thread pool when threads > 1
def thread_map[T, R](fn: Callable[[T], R], items: Sequence[T], threads: int = 1) -> list[R]:
    if threads <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    step = max(1, -(-len(items) // (threads * 4)))     # a few chunks per thread so a slow chunk does not idle the rest
    chunks = [items[start:start + step] for start in range(0, len(items), step)]
    with ThreadPoolExecutor(threads) as pool:
        return [result for part in pool.map(lambda chunk: [fn(item) for item in chunk], chunks) for result in part]

# _Failure: an exception raised while producing items, carried through to consumer
@dataclass(frozen=True)
class _Failure:
    error: BaseException

# _END: marker for end of a prefetched stream
_END = object()

# prefetch: iterate items while a background thread produces up to depth ahead, so disk reads overlap compute (errors re-raised in the consumer)
def prefetch[T](items: Iterable[T], *, depth: int = 2) -> Iterator[T]:
    queue: Queue = Queue(maxsize=depth)

    # _fill: produce every item, then end marker
    def _fill() -> None:
        try:
            for item in items:
                queue.put(item)
        except BaseException as error:
            queue.put(_Failure(error))
            return
        queue.put(_END)

    Thread(target=_fill, daemon=True).start()
    while (item := queue.get()) is not _END:
        if isinstance(item, _Failure):
            raise item.error
        yield item
