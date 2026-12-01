'''
STAMP: references for class polishing, scoring particles against them and rebuilding them from members
'''

# Import external dependencies
import hashlib
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

# Import internal STAMP objects
from stamp.classify.average import WeightedAverage, aligned_terms
from stamp.classify.match import Alignment, align_filtered, filter_spectra, reference_bank
from stamp.classify.search import SearchSpace
from stamp.classify.store import ParticleStore
from stamp.utils.backend import device_count, device_map, on_gpu, xp
from stamp.utils.checkpoint import atomic_save_npz
from stamp.utils.log import log
from stamp.utils.parallel import prefetch, run_parallel_ordered

# Scores: every particle aligned to every reference, first axis is the reference
@dataclass(frozen=True)
class Scores:
    cc: np.ndarray              # (n_refs, n)
    rotation_index: np.ndarray  # (n_refs, n)
    shift: np.ndarray           # (n_refs, n, 3)

# Assignment: each particle's best reference and its pose against that reference
@dataclass(frozen=True)
class Assignment:
    labels: np.ndarray      # (n,), reference index
    cc: np.ndarray          # (n,), correlation with the assigned reference
    margin: np.ndarray      # (n,), best minus second-best correlation across references (the correlation itself with one reference)
    rotations: np.ndarray   # (n, 3, 3)
    shifts: np.ndarray      # (n, 3), working voxels

# _load_partial_alignment: arrays and done mask saved for this exact reference and store size, else None
def _load_partial_alignment(path: Path | None, digest: str, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if path is None:
        return None
    try:
        with np.load(path) as saved:
            if str(saved['digest']) != digest or len(saved['done']) != n:
                return None
            return saved['rotation_index'], saved['shift'], saved['cc'], saved['done']
    except (OSError, ValueError, KeyError):
        return None

# _save_partial_alignment: checkpoint the arrays and done mask so a restart skips the finished batches
def _save_partial_alignment(path: Path | None, digest: str, rotation_index: np.ndarray, shift: np.ndarray, cc: np.ndarray, done: np.ndarray) -> None:
    if path is not None:
        atomic_save_npz(path, digest=np.array(digest), rotation_index=rotation_index, shift=shift, cc=cc, done=done)

# _Progress: one reference's alignment of every particle so far, with checkpoint it resumes from and saves to
@dataclass
class _Progress:
    digest: str
    checkpoint: Path | None
    rotation_index: np.ndarray
    shift: np.ndarray
    cc: np.ndarray
    done: np.ndarray

# _start_progress: resume one reference's alignment from its checkpoint, or start empty
def _start_progress(reference: np.ndarray, n: int, checkpoint: Path | None, label: str) -> _Progress:
    digest = hashlib.sha1(np.ascontiguousarray(reference).tobytes()).hexdigest()
    resumed = _load_partial_alignment(checkpoint, digest, n)
    if resumed is None:
        return _Progress(digest, checkpoint, np.empty(n, dtype=np.int64), np.zeros((n, 3), dtype=np.int64), np.empty(n, dtype=np.float32), np.zeros(n, dtype=bool))
    if resumed[3].any():
        log.info(f'Resuming {label}: {int(resumed[3].sum())}/{n} particles already aligned')
    return _Progress(digest, checkpoint, *resumed)

# align_store_many: align every particle of a store to several references in one pass (each batch is read, wedged and filtered once), batches spread across GPUs when GPU backend is active, each reference checkpointed to its own file
def align_store_many(
    store: ParticleStore,
    references: list[np.ndarray],
    space: SearchSpace,
    *,
    threads: int = 1,
    batch_size: int = 256,
    checkpoints: list[Path | None] | None = None,
    label: str = 'alignment',
) -> list[Alignment]:
    n = len(store)
    checkpoints = [None] * len(references) if checkpoints is None else checkpoints
    progress = [_start_progress(reference, n, checkpoint, f'{label} reference {k + 1}/{len(references)}') for k, (reference, checkpoint) in enumerate(zip(references, checkpoints))]
    pending = [chunk for chunk in store.volumes.batch_indices(batch_size) if not all(p.done[chunk].all() for p in progress)]
    if pending:
        lock = Lock()   # device threads share the progress arrays and checkpoint files
        report_every = max(1, len(pending) // 10)
        finished = [0]

        # _work: some batches against every reference that still needs them, on one device with its own store view (mmap cache is not thread-safe)
        def _work(chunks: list[list[int]]) -> None:
            own = store.take(range(n))
            banks = {k: reference_bank(references[k], space.rotations, threads=threads) for k, p in enumerate(progress) if not all(p.done[chunk].all() for chunk in chunks)}
            for chunk, (volumes, wedges) in zip(chunks, prefetch(own.load(chunk) for chunk in chunks)):
                filtered, spectra = filter_spectra(volumes, wedges, threads=threads)
                device_wedges = xp.asarray(wedges)
                results = {k: align_filtered(filtered, spectra, device_wedges, bank, space) for k, bank in banks.items() if not progress[k].done[chunk].all()}
                with lock:
                    for k, result in results.items():
                        p = progress[k]
                        p.rotation_index[chunk], p.shift[chunk], p.cc[chunk] = result.rotation_index, result.shift, result.cc
                        p.done[chunk] = True
                    finished[0] += 1
                    if finished[0] % report_every == 0 or finished[0] == len(pending):
                        log.progress(f'{label}: {int(min(p.done.sum() for p in progress))}/{n} complete')
                        for p in progress:
                            _save_partial_alignment(p.checkpoint, p.digest, p.rotation_index, p.shift, p.cc, p.done)

        groups = [pending[device::device_count()] for device in range(min(device_count(), len(pending)))]
        device_map(_work, groups)
    return [Alignment(p.rotation_index, p.shift, p.cc) for p in progress]

# align_store: align every particle of a store to one reference, streaming in batches
def align_store(store: ParticleStore, reference: np.ndarray, space: SearchSpace, *, threads: int = 1, batch_size: int = 256, checkpoint: Path | None = None, label: str = 'alignment') -> Alignment:
    return align_store_many(store, [reference], space, threads=threads, batch_size=batch_size, checkpoints=[checkpoint], label=label)[0]

# score_against_refs: alignment of every particle to every reference, in one pass over the store
def score_against_refs(store: ParticleStore, references: list[np.ndarray], space: SearchSpace, *, threads: int = 1, checkpoint_dir: Path | None = None, label: str = 'scoring') -> Scores:
    checkpoints = [None if checkpoint_dir is None else checkpoint_dir / f'ref{k:02d}.npz' for k in range(len(references))]
    results = align_store_many(store, references, space, threads=threads, checkpoints=checkpoints, label=label)
    return Scores(np.stack([r.cc for r in results]), np.stack([r.rotation_index for r in results]), np.stack([r.shift for r in results]))

# hard_assign: best reference per particle, with its pose
def hard_assign(scores: Scores, space: SearchSpace) -> Assignment:
    labels = scores.cc.argmax(axis=0)
    columns = np.arange(scores.cc.shape[1])
    ordered = np.sort(scores.cc, axis=0)
    margin = ordered[-1] - ordered[-2] if len(ordered) > 1 else ordered[-1]
    return Assignment(labels, scores.cc[labels, columns], margin, space.rotations[scores.rotation_index[labels, columns]], scores.shift[labels, columns, :])

# _AveragePart: some tomograms' particles to average in a worker process, with a store view that carries no open mmaps
@dataclass(frozen=True)
class _AveragePart:
    store: ParticleStore
    labels: np.ndarray
    rotations: np.ndarray
    shifts: np.ndarray
    n_refs: int

# _average_part: per-label Fourier sums of one part, (total, coverage, count) per label
def _average_part(part: _AveragePart) -> list[tuple[np.ndarray, np.ndarray, int]]:
    sums = [WeightedAverage(part.store.volumes.box_voxels) for _ in range(part.n_refs)]
    for indices, volumes, wedges in prefetch(part.store.batches()):
        indices = np.array(indices)
        keep = part.labels[indices] >= 0
        if not keep.any():
            continue
        rows = indices[keep]
        spectra, coverage = aligned_terms(volumes[keep], wedges[keep], part.rotations[rows], part.shifts[rows])
        for k, accumulator in enumerate(sums):
            chosen = part.labels[rows] == k
            if chosen.any():
                accumulator.add_terms(spectra[chosen], coverage[chosen])
    return [(s.total, s.coverage, s.count) for s in sums]

# _rebuild_in_processes: rebuild_references with tomograms split across worker processes, each reading its own files, then additive Fourier sums reduced
def _rebuild_in_processes(store: ParticleStore, labels: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, n_refs: int, accumulators: dict[int, WeightedAverage], processes: int) -> None:
    wanted = np.where(np.isin(labels, list(accumulators)), labels, -1)
    tomograms = list(store.volumes.indices_by_tomogram().values())
    groups = [[i for indices in tomograms[start::processes] for i in indices] for start in range(min(processes, len(tomograms)))]
    parts = [_AveragePart(store.take(group), wanted[group], rotations[group], shifts[group], n_refs) for group in groups]
    for result in run_parallel_ordered(parts, _average_part, max_workers=processes, label='class-averages'):
        for k, accumulator in accumulators.items():
            total, coverage, count = result[k]
            accumulator.total += total
            accumulator.coverage += coverage
            accumulator.count += count

# rebuild_references: coverage-corrected average of each label's members at their poses, aligning each batch once and splitting the sums by label (processes > 1 splits tomograms across worker processes on CPU)
def rebuild_references(store: ParticleStore, labels: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, n_refs: int, *, min_members: int = 3, batch_size: int = 256, threads: int = 1, processes: int = 1) -> list[np.ndarray | None]:
    accumulators = {k: WeightedAverage(store.volumes.box_voxels) for k in range(n_refs) if (labels == k).sum() >= min_members}
    wanted = np.isin(labels, list(accumulators))
    if not wanted.any():
        return [None] * n_refs
    if processes > 1 and not on_gpu():
        _rebuild_in_processes(store, labels, rotations, shifts, n_refs, accumulators, processes)
        return [accumulators[k].result() if k in accumulators else None for k in range(n_refs)]
    for indices, volumes, wedges in prefetch(store.batches(batch_size)):
        indices = np.array(indices)
        keep = wanted[indices]
        if not keep.any():
            continue
        rows = indices[keep]
        spectra, coverage = aligned_terms(volumes[keep], wedges[keep], rotations[rows], shifts[rows], threads=threads)
        for k, accumulator in accumulators.items():
            chosen = labels[rows] == k
            if chosen.any():
                accumulator.add_terms(spectra[chosen], coverage[chosen])
    return [accumulators[k].result() if k in accumulators else None for k in range(n_refs)]

# refine_reference: grow a reference from a single seed particle by iterated alignment of the members and re-averaging
def refine_reference(members: ParticleStore, seed: np.ndarray, space: SearchSpace, *, n_iter: int = 3, threads: int = 1) -> np.ndarray:
    reference = seed
    for iteration in range(n_iter):
        alignment = align_store(members, reference, space, threads=threads, label=f'seed refinement {iteration + 1}/{n_iter}')
        reference = rebuild_references(members, np.zeros(len(members), dtype=int), space.rotations[alignment.rotation_index], alignment.shift, 1, min_members=1, threads=threads)[0]
    return reference

# seed_reference: reference for a seed cluster, started from the member closest to the cluster's mean in feature space
def seed_reference(store: ParticleStore, embedding: np.ndarray, members: np.ndarray, space: SearchSpace, *, threads: int = 1) -> np.ndarray:
    medoid = int(members[np.argmin(np.linalg.norm(embedding[members] - embedding[members].mean(axis=0), axis=1))])
    group = store.take(members.tolist())
    return refine_reference(group, store.load([medoid])[0][0], space, threads=threads)
