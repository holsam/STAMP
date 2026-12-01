'''
STAMP: per-particle missing wedge in the box frame
'''

# Import external dependencies
import numpy as np
from functools import cache

# Import internal STAMP objects
from stamp.utils.rotation import quaternion_to_matrix

# _tilt_normal: in-plane tomogram direction perpendicular to the tilt axis
def _tilt_normal(tilt_axis_degrees: float) -> np.ndarray:
    axis = np.radians(tilt_axis_degrees)
    return np.array([np.sin(axis), -np.cos(axis), 0.0])

# observed_directions: whether Fourier vectors (n, 3) given in the box frame survive the wedge; margin_degrees shrinks the tilt limit to stay clear of the soft edge
def observed_directions(
    vectors_xyz: np.ndarray,
    orientation: tuple[float, float, float, float] | None,
    tilt_max_degrees: float | None,
    tilt_axis_degrees: float,
    *,
    margin_degrees: float = 0.0,
) -> np.ndarray:
    if tilt_max_degrees is None:
        return np.ones(len(vectors_xyz), dtype=bool)
    tomogram_frame = vectors_xyz if orientation is None else vectors_xyz @ quaternion_to_matrix(orientation).T
    limit = np.tan(np.radians(max(tilt_max_degrees - margin_degrees, 1.0)))
    return np.abs(tomogram_frame[:, 2]) <= np.abs(tomogram_frame @ _tilt_normal(tilt_axis_degrees)) * limit

@cache
# _frequency_grid: Fourier vectors of a box's FFT grid (unshifted order, axes x, y, z), (voxels, 3)
def _frequency_grid(box_voxels: int) -> np.ndarray:
    freq = np.fft.fftfreq(box_voxels)
    grid = np.stack(np.meshgrid(freq, freq, freq, indexing='ij'), axis=-1).reshape(-1, 3)
    grid.flags.writeable = False
    return grid

# box_wedges: float32 0/1 masks over FFT grid of a box for many particles at once, (n, b, b, b), 1 where each particle's Fourier components were measured
def box_wedges(
    box_voxels: int,
    orientations: list[tuple[float, float, float, float] | None],
    tilt_max_degrees: float | None,
    tilt_axis_degrees: float,
) -> np.ndarray:
    if tilt_max_degrees is None:
        return np.ones((len(orientations), *(box_voxels,) * 3), dtype=np.float32)
    grid = _frequency_grid(box_voxels)
    matrices = np.stack([np.eye(3) if o is None else quaternion_to_matrix(o) for o in orientations])
    depth = grid @ matrices[:, 2, :].T     # (voxels, n), tomogram-frame z of every vector
    across = grid @ (matrices.transpose(0, 2, 1) @ _tilt_normal(tilt_axis_degrees)).T     # (voxels, n), component along the tilt normal
    limit = np.tan(np.radians(max(tilt_max_degrees, 1.0)))
    observed = (np.abs(depth) <= np.abs(across) * limit).T
    return observed.reshape(len(orientations), *(box_voxels,) * 3).astype(np.float32)

# box_wedge: float32 0/1 mask over the FFT grid of a box (unshifted order, axes x, y, z), 1 where the particle's Fourier components were measured
def box_wedge(
    box_voxels: int,
    orientation: tuple[float, float, float, float] | None,
    tilt_max_degrees: float | None,
    tilt_axis_degrees: float,
) -> np.ndarray:
    return box_wedges(box_voxels, [orientation], tilt_max_degrees, tilt_axis_degrees)[0]

# apply_wedge: remove the unobserved Fourier components of a box
def apply_wedge(volume: np.ndarray, wedge: np.ndarray) -> np.ndarray:
    return np.fft.ifftn(np.fft.fftn(volume) * wedge).real.astype(np.float32)
