'''
STAMP: wedge-aware alignment of particles to a reference over a search space
'''

# Import external dependencies
import numpy as np
import scipy.fft as sfft
from dataclasses import dataclass

# Import internal STAMP objects
from stamp.classify.search import SearchSpace, rotated_bank
from stamp.utils.parallel import thread_map

# Alignment: best candidate per particle against one reference
@dataclass(frozen=True)
class Alignment:
    rotation_index: np.ndarray  # (n,), index into SearchSpace.rotations
    shift: np.ndarray           # (n, 3), integer working voxels, particle = shift(rotate(reference))
    cc: np.ndarray              # (n,), normalised correlation over the particle's observed Fourier components

# ReferenceBank: reference moved by each candidate rotation, with half spectra and power required for scoring
@dataclass(frozen=True)
class ReferenceBank:
    cubes: np.ndarray           # (n, voxels) float32, rotated references in real space
    spectra: np.ndarray         # (n, b, b, b // 2 + 1) complex64, rfftn of each rotated reference
    power: np.ndarray           # (n, b * b * (b // 2 + 1)) float32, |spectrum|^2 * hermitian weights

    def __len__(self) -> int:
        return len(self.cubes)

# wedge_filter: particles limited to their own observed Fourier components, so correlation against an unmasked reference equals correlation against a masked one
def wedge_filter(particles: np.ndarray, wedges: np.ndarray) -> np.ndarray:
    return np.fft.ifftn(np.fft.fftn(particles, axes=(1, 2, 3)) * wedges, axes=(1, 2, 3)).real.astype(np.float32)

# EXHAUSTIVE_BELOW: search spaces up to this size get shift search for every rotation, because shift-free score cannot rank rotations when shift window is large (axis prior)
EXHAUSTIVE_BELOW = 128

# half_length: length of the last axis of the real FFT of a box
def half_length(box_voxels: int) -> int:
    return box_voxels // 2 + 1

# hermitian_weights: how many full-spectrum planes each half-spectrum plane along the last axis stands for, so half-spectrum sums equal full ones
def hermitian_weights(box_voxels: int) -> np.ndarray:
    weights = np.full(half_length(box_voxels), 2.0, dtype=np.float32)
    weights[0] = 1.0
    if box_voxels % 2 == 0:
        weights[-1] = 1.0   # the nyquist plane is its own mirror
    return weights

# half_wedges: wedges (unshifted full grid) cut to rfftn half-spectrum grid (valid as a wedge is symmetric under k -> -k)
def half_wedges(wedges: np.ndarray) -> np.ndarray:
    return wedges[..., :half_length(wedges.shape[-1])]

# reference_bank: rotate a reference by every candidate and precompute its half spectra and power
def reference_bank(reference: np.ndarray, rotations: np.ndarray, *, threads: int = 1, chunk: int = 256) -> ReferenceBank:
    box_voxels = reference.shape[0]
    cubes = rotated_bank(reference, rotations, threads=threads)
    spectra = np.empty((len(cubes), box_voxels, box_voxels, half_length(box_voxels)), dtype=np.complex64)
    for start in range(0, len(cubes), chunk):
        spectra[start:start + chunk] = sfft.rfftn(cubes[start:start + chunk].reshape(-1, *(box_voxels,) * 3), axes=(1, 2, 3), workers=threads)
    power = (np.abs(spectra) ** 2 * hermitian_weights(box_voxels)).reshape(len(cubes), -1).astype(np.float32)
    return ReferenceBank(cubes, spectra, power)

# filter_spectra: particles limited to their own observed Fourier components, in real space and as half spectra
def filter_spectra(particles: np.ndarray, wedges: np.ndarray, *, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    box_voxels = particles.shape[1]
    spectra = (sfft.rfftn(np.asarray(particles, dtype=np.float32), axes=(1, 2, 3), workers=threads) * half_wedges(wedges)).astype(np.complex64)
    filtered = sfft.irfftn(spectra, s=(box_voxels,) * 3, axes=(1, 2, 3), workers=threads).astype(np.float32)
    return filtered, spectra

# wedge_filter: particles limited to their own observed Fourier components, so correlation against an unmasked reference equals correlation against a masked one
def wedge_filter(particles: np.ndarray, wedges: np.ndarray, *, threads: int = 1) -> np.ndarray:
    return filter_spectra(particles, wedges, threads=threads)[0]

# rank_rotations: normalised correlation and masked reference norm, both (n_particles, n_rotations), without shifts (masked norm of a rotated reference is its wedge-weighted Fourier power)
def rank_rotations(filtered: np.ndarray, wedges: np.ndarray, bank: np.ndarray, box_voxels: int, *, chunk: int = 250) -> tuple[np.ndarray, np.ndarray]:
    box_voxels = filtered.shape[1]
    flat = filtered.reshape(len(filtered), -1)
    particle_norms = np.linalg.norm(flat, axis=1)[:, None] + 1e-8
    masked_norms = np.sqrt(half_wedges(wedges).reshape(len(wedges), -1) @ bank.power.T / box_voxels ** 3) + 1e-8
    return (flat @ bank.cubes.T) / (particle_norms * masked_norms), masked_norms

# _window: wrapped FFT indices of the shifts -m..m
def _window(max_shift: int, box_voxels: int) -> np.ndarray:
    return np.arange(-max_shift, max_shift + 1) % box_voxels

# refine_shift: best shift inside window for one particle against a few candidate rotations, from half spectra
def refine_shift(
    particle_ft: np.ndarray,
    filtered_norm: float,
    candidates_ft: np.ndarray,
    masked_norms: np.ndarray,
    max_shift: tuple[int, int, int],
) -> tuple[int, np.ndarray, float]:
    box_voxels = particle_ft.shape[0]
    correlation = sfft.irfftn(particle_ft[None] * np.conj(candidates_ft), s=(box_voxels,) * 3, axes=(1, 2, 3))
    windows = [_window(m, box_voxels) for m in max_shift]
    local = correlation[:, windows[0][:, None, None], windows[1][None, :, None], windows[2][None, None, :]]
    flat = local.reshape(len(local), -1)
    peaks = flat.argmax(axis=1)
    scores = flat[np.arange(len(flat)), peaks] / (filtered_norm * masked_norms)
    best = int(scores.argmax())
    offsets = np.unravel_index(peaks[best], local.shape[1:])
    return best, np.array([o - m for o, m in zip(offsets, max_shift)]), float(scores[best])

# align_to_reference: best rotation and shift of every particle against one reference (stage one ranks rotations without shifts, stage two searches shifts for the `top` best)
def align_to_reference(
    particles: np.ndarray,
    wedges: np.ndarray,
    reference: np.ndarray,
    space: SearchSpace,
    *,
    top: int | None = None,
    threads: int = 1,
    bank: ReferenceBank | None = None,
) -> Alignment:
    bank = reference_bank(reference, space.rotations, threads=threads) if bank is None else bank
    filtered, spectra = filter_spectra(particles, wedges, threads=threads)
    scores, norms = rank_rotations(filtered, wedges, bank)
    top = (len(bank) if len(bank) <= EXHAUSTIVE_BELOW else 5) if top is None else min(top, len(bank))
    shortlist = np.tile(np.arange(top), (len(particles), 1)) if top == len(bank) else np.argsort(-scores, axis=1)[:, :top]
    filtered_norms = np.linalg.norm(filtered.reshape(len(filtered), -1), axis=1) + 1e-8

    # _refine_one: shift search for one particle against its shortlisted rotations
    def _refine_one(i: int) -> tuple[int, np.ndarray, float]:
        best, particle_shift, particle_cc = refine_shift(spectra[i], float(filtered_norms[i]), bank.spectra[shortlist[i]], norms[i, shortlist[i]], space.max_shift)
        return int(shortlist[i, best]), particle_shift, particle_cc

    results = thread_map(_refine_one, range(len(particles)), threads)
    rotation_index = np.array([r[0] for r in results], dtype=np.int64)
    shift = np.array([r[1] for r in results], dtype=np.int64).reshape(len(particles), 3)
    cc = np.array([r[2] for r in results], dtype=np.float32)
    return Alignment(rotation_index, shift, cc)
