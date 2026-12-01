'''
STAMP: class averages from subvolumes
'''

# Import external dependencies
import numpy as np
from pathlib import Path

# Import internal STAMP objects
from stamp.classify.frames import rotate_density
from stamp.utils.backend import asdevice, asnumpy, fftn, on_gpu, xp
from stamp.utils.mrc import write_class_average_mrc
from stamp.utils.log import log
from stamp.utils.parallel import thread_map

# write_class_averages: write each class average as an MRC with its voxel size set
def write_class_averages(
    averages: dict[str, tuple[np.ndarray, int]],
    output_dir: Path,
    voxel_size_angstrom: float,
    half_set_label: str | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for cluster_id, (average, count) in averages.items():
        suffix = f'_half{half_set_label}' if half_set_label else ''
        path = output_dir / f'{cluster_id}{suffix}_n{count}.mrc'
        log.debug(f'Writing class average {cluster_id} (half-set: {half_set_label})')
        write_class_average_mrc(path, average, voxel_size=voxel_size_angstrom)
        written.append(path)
    return written

# aligned_terms: each particle with its shift and rotation undone, as its centred spectrum and its rotated centred wedge, computed once per batch and shared by every accumulator
def aligned_terms(particles: np.ndarray, wedges: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, *, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    box_voxels = particles.shape[1]
    if not len(particles):
        return xp.zeros((0, *(box_voxels,) * 3), dtype=xp.complex64), xp.zeros((0, *(box_voxels,) * 3), dtype=xp.float32)
    particles, wedges = asdevice(particles), asdevice(wedges)
    rolls = -np.round(shifts).astype(int)

    # _one: aligned spectrum and coverage of one particle
    def _one(i: int) -> tuple[np.ndarray, np.ndarray]:
        aligned = rotate_density(xp.roll(particles[i], tuple(int(r) for r in rolls[i]), axis=(0, 1, 2)), rotations[i].T)
        coverage = rotate_density(xp.fft.fftshift(wedges[i]), rotations[i].T)    # fftshift puts Fourier origin on voxel the rotation turns about
        return xp.fft.fftshift(fftn(aligned, axes=(0, 1, 2))), coverage

    pairs = thread_map(_one, range(len(particles)), 1 if on_gpu() else threads)
    return xp.stack([p[0] for p in pairs]), xp.stack([p[1] for p in pairs])

# WeightedAverage: running Fourier-space sum of aligned particles and of their rotated wedge coverage, so averages can be built from batches
class WeightedAverage:
    def __init__(self, box_voxels: int) -> None:
        self.total = np.zeros((box_voxels,) * 3, dtype=np.complex128)
        self.coverage = np.zeros((box_voxels,) * 3)
        self.count = 0

    # add: undo each particle's shift and rotation, then accumulate its spectrum and rotated wedge
    def add(self, particles: np.ndarray, wedges: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, *, threads: int = 1) -> None:
        self.add_terms(*aligned_terms(particles, wedges, rotations, shifts, threads=threads))

    # add_terms: accumulate spectra and coverage already produced by aligned_terms
    def add_terms(self, spectra: np.ndarray, coverage: np.ndarray) -> None:
        for spectrum, covered in zip(asnumpy(spectra), asnumpy(coverage)):     # in order, so sum does not depend on array alignment
            self.total += spectrum
            self.coverage += covered
        self.count += len(spectra)

    # result: coverage-corrected average, unobserved directions are filled by particles
    def result(self, *, eps: float = 0.05) -> np.ndarray:
        average = np.fft.ifftn(np.fft.ifftshift(self.total / (self.coverage + eps * max(self.count, 1)))).real
        return average.astype(np.float32)

# weighted_average: coverage-corrected average of aligned particles in one call
def weighted_average(particles: np.ndarray, wedges: np.ndarray, rotations: np.ndarray, shifts: np.ndarray, *, eps: float = 0.05, threads: int = 1) -> np.ndarray:
    accumulator = WeightedAverage(particles.shape[1])
    accumulator.add(particles, wedges, rotations, shifts, threads=threads)
    return accumulator.result(eps=eps)
