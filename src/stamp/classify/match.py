'''
STAMP: wedge-aware alignment of particles to a reference over a search space
'''

# Import external dependencies
import numpy as np
from dataclasses import dataclass
from functools import cache

# Import internal STAMP objects
from stamp.classify.search import SearchSpace, rotated_bank
from stamp.utils.backend import asdevice, asnumpy, irfftn, rfftn, xp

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

# EXHAUSTIVE_BELOW: search spaces up to this size get shift search for every rotation, because shift-free score cannot rank rotations when shift window is large (axis prior)
EXHAUSTIVE_BELOW = 128

# SHIFT_CHUNK_BYTES: cap on complex cross-spectrum held at once by shift search
SHIFT_CHUNK_BYTES = 1 << 26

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
    spectra = xp.empty((len(cubes), box_voxels, box_voxels, half_length(box_voxels)), dtype=xp.complex64)
    for start in range(0, len(cubes), chunk):
        spectra[start:start + chunk] = rfftn(cubes[start:start + chunk].reshape(-1, *(box_voxels,) * 3), axes=(1, 2, 3), workers=threads)
    power = (xp.abs(spectra) ** 2 * asdevice(hermitian_weights(box_voxels))).reshape(len(cubes), -1).astype(xp.float32)
    return ReferenceBank(cubes, spectra, power)

# filter_spectra: particles limited to their own observed Fourier components, in real space and as half spectra
def filter_spectra(particles: np.ndarray, wedges: np.ndarray, *, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    box_voxels = particles.shape[1]
    spectra = (rfftn(xp.asarray(particles, dtype=xp.float32), axes=(1, 2, 3), workers=threads) * half_wedges(xp.asarray(wedges))).astype(xp.complex64)
    filtered = irfftn(spectra, (box_voxels,) * 3, axes=(1, 2, 3), workers=threads).astype(xp.float32)
    return filtered, spectra

# wedge_filter: particles limited to their own observed Fourier components, so correlation against an unmasked reference equals correlation against a masked one (host array)
def wedge_filter(particles: np.ndarray, wedges: np.ndarray, *, threads: int = 1) -> np.ndarray:
    return asnumpy(filter_spectra(particles, wedges, threads=threads)[0])

# rank_rotations: normalised correlation and masked reference norm, both (n_particles, n_rotations), without shifts (masked norm of a rotated reference is its wedge-weighted Fourier power)
def rank_rotations(filtered: np.ndarray, wedges: np.ndarray, bank: ReferenceBank) -> tuple[np.ndarray, np.ndarray]:
    filtered, wedges = xp.asarray(filtered), xp.asarray(wedges)
    box_voxels = filtered.shape[1]
    flat = filtered.reshape(len(filtered), -1)
    particle_norms = xp.linalg.norm(flat, axis=1)[:, None] + 1e-8
    masked_norms = xp.sqrt(half_wedges(wedges).reshape(len(wedges), -1) @ bank.power.T / box_voxels ** 3) + 1e-8
    return (flat @ bank.cubes.T) / (particle_norms * masked_norms), masked_norms

# _axis_phases: inverse DFT factors exp(2 pi i k s / b) for shifts -m..m along one axis, over first n_frequencies frequency indices
def _axis_phases(box_voxels: int, max_shift: int, n_frequencies: int) -> np.ndarray:
    k = np.arange(n_frequencies)[:, None]
    s = np.arange(-max_shift, max_shift + 1)[None, :]
    return np.exp(2j * np.pi * k * s / box_voxels).astype(np.complex64)

@cache
# shift_phases: separable factors that turn a half cross-spectrum into real correlation over shift window (x and y over full axis, z over half axis carrying hermitian weights and 1/N)
def shift_phases(box_voxels: int, max_shift: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ex = _axis_phases(box_voxels, max_shift[0], box_voxels)
    ey = _axis_phases(box_voxels, max_shift[1], box_voxels)
    ez = (_axis_phases(box_voxels, max_shift[2], half_length(box_voxels)) * (hermitian_weights(box_voxels)[:, None] / box_voxels ** 3)).astype(np.complex64)
    for factor in (ex, ey, ez):
        factor.flags.writeable = False     # shared by every call through the cache
    return ex, ey, ez

# windowed_correlation: real correlation of each cross-spectrum (g, b, b, b // 2 + 1) at every shift of the window, (g, wx, wy, wz), as three matrix products instead of one inverse FFT each
def windowed_correlation(cross: np.ndarray, phases: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    ex, ey, ez = (asdevice(factor) for factor in phases)
    g, bx, by, hz = cross.shape
    wx, wy, wz = ex.shape[1], ey.shape[1], ez.shape[1]
    step = cross.reshape(-1, hz) @ ez                                                     # (g, bx, by, wz)
    step = step.reshape(g, bx, by, wz).transpose(0, 1, 3, 2).reshape(-1, by) @ ey         # (g, bx, wz, wy)
    step = step.reshape(g, bx, wz, wy).transpose(0, 2, 3, 1).reshape(-1, bx) @ ex         # (g, wz, wy, wx)
    return step.real.reshape(g, wz, wy, wx).transpose(0, 3, 2, 1)

# shift_search: best shortlisted candidate, integer shift and normalised correlation per particle, in chunks so cross-spectrum stays under SHIFT_CHUNK_BYTES
def shift_search(
    spectra: np.ndarray,
    filtered_norms: np.ndarray,
    bank_spectra: np.ndarray,
    shortlist: np.ndarray,
    masked_norms: np.ndarray,
    max_shift: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, top = shortlist.shape
    phases = shift_phases(spectra.shape[1], tuple(int(m) for m in max_shift))
    window = tuple(2 * int(m) + 1 for m in max_shift)
    chunk = max(1, SHIFT_CHUNK_BYTES // (top * spectra[0].nbytes))
    best = xp.empty(n, dtype=xp.int64)
    shift = xp.empty((n, 3), dtype=xp.int64)
    cc = xp.empty(n, dtype=xp.float32)
    offset = xp.asarray(np.array(max_shift))
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        cross = spectra[rows, None] * xp.conj(bank_spectra[shortlist[rows]])     # (c, top, b, b, h)
        local = windowed_correlation(cross.reshape(-1, *cross.shape[2:]), phases).reshape(len(cross), top, -1)
        peaks = local.argmax(axis=2)
        values = xp.take_along_axis(local, peaks[..., None], axis=2)[..., 0]
        scores = values / (filtered_norms[rows, None] * masked_norms[rows])
        choice = scores.argmax(axis=1)
        picked = xp.arange(len(choice))
        best[rows] = choice
        cc[rows] = scores[picked, choice]
        shift[rows] = xp.stack(xp.unravel_index(peaks[picked, choice], window), axis=1) - offset
    return best, shift, cc

# align_filtered: best rotation and shift of particles already passed through filter_spectra
def align_filtered(filtered: np.ndarray, spectra: np.ndarray, wedges: np.ndarray, bank: ReferenceBank, space: SearchSpace, *, top: int | None = None) -> Alignment:
    scores, norms = rank_rotations(filtered, wedges, bank)
    top = (len(bank) if len(bank) <= EXHAUSTIVE_BELOW else 5) if top is None else min(top, len(bank))
    shortlist = xp.tile(xp.arange(top), (len(filtered), 1)) if top == len(bank) else xp.argsort(-scores, axis=1)[:, :top]
    masked_norms = xp.take_along_axis(norms, shortlist, axis=1)
    filtered_norms = xp.linalg.norm(filtered.reshape(len(filtered), -1), axis=1) + 1e-8
    best, shift, cc = shift_search(spectra, filtered_norms, bank.spectra, shortlist, masked_norms, space.max_shift)
    rotation_index = shortlist[xp.arange(len(best)), best]
    return Alignment(asnumpy(rotation_index).astype(np.int64), asnumpy(shift), asnumpy(cc))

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
    return align_filtered(filtered, spectra, xp.asarray(wedges), bank, space, top=top)
