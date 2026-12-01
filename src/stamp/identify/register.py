'''
STAMP: rigid registration of a simulated map to an aligned class average over an orientation prior's search space
'''

# Import external dependencies
import numpy as np
from scipy.spatial.transform import Rotation

# Import internal STAMP objects
from stamp.classify.match import Alignment, align_to_reference
from stamp.classify.prepare import soft_mask
from stamp.classify.search import SearchSpace, search_space
from stamp.schemas.particles import OrientationPrior

# _prepare: soft-masked, mean-removed copy of a map so correlation is not driven by background or edges
def _prepare(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    inside = volume[mask > 0.5]
    return ((volume - inside.mean()) * mask).astype(np.float32)

# _local_rotations: n small random rotations up to max_degrees composed onto base
def _local_rotations(base: np.ndarray, n: int, max_degrees: float, rng: np.random.Generator) -> np.ndarray:
    vectors = rng.normal(size=(n, 3))
    vectors *= (np.radians(max_degrees) * rng.random((n, 1)) ** (1 / 3)) / np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.einsum('nij,jk->nik', Rotation.from_rotvec(vectors).as_matrix(), base)

# _best_pose: best alignment of average against reference over one search space
def _best_pose(average: np.ndarray, reference: np.ndarray, space: SearchSpace) -> tuple[Alignment, np.ndarray]:
    result = align_to_reference(average[None], np.ones_like(average)[None], reference, space)
    return result, space.rotations[result.rotation_index[0]]

# _coarse_prior: prior of coarse bank for a class prior (membrane candidates are slab-oriented, so for normal classes only azimuth and leaflet flip are open)
def _coarse_prior(prior: OrientationPrior) -> OrientationPrior:
    return OrientationPrior.AXIS if prior is OrientationPrior.NORMAL else OrientationPrior.NONE

# _refine: two rounds of local refinement around a coarse pose, returning the best correlation
def _refine(target: np.ndarray, reference: np.ndarray, prior: OrientationPrior, rotation: np.ndarray, score: float, max_shift: tuple[int, int, int], n_local: int, rng: np.random.Generator) -> float:
    max_degrees = 12.0
    for _ in range(2):
        local = _local_rotations(rotation, n_local, max_degrees, rng)
        result, rotation_local = _best_pose(target, reference, SearchSpace(prior, local, np.ones(len(local), dtype=np.int8), max_shift))
        if result.cc[0] > score:
            score, rotation = float(result.cc[0]), rotation_local
        max_degrees /= 2
    return score

# register_scores: best normalised correlation of simulated map with each class average over every orientation, one coarse bank per sign and coarse prior shared by every class, then two rounds of local refinement per class
def register_scores(
    averages: list[np.ndarray],
    simulated: np.ndarray,
    priors: list[OrientationPrior],
    *,
    max_shift_voxels: int = 3,
    n_rotations: int = 1500,
    n_local: int = 200,
    seed: int = 0,
    match_contrast: bool = True,
) -> list[float]:
    box_voxels = simulated.shape[0]
    mask = soft_mask(box_voxels, 0.45 * box_voxels)
    targets = np.stack([_prepare(average, mask) for average in averages])
    references = [sign * _prepare(simulated, mask) for sign in ((1.0, -1.0) if match_contrast else (1.0,))]
    coarse: dict[tuple[int, int], tuple[float, np.ndarray, tuple[int, int, int]]] = {}     # (class, sign) -> coarse cc, rotation, shift window
    for coarse_prior in {_coarse_prior(prior) for prior in priors}:
        rows = [index for index, prior in enumerate(priors) if _coarse_prior(prior) is coarse_prior]
        space = search_space(coarse_prior, box_voxels, n_rotations=n_rotations, shift_range_voxels=max_shift_voxels, seed=seed)
        for sign_index, reference in enumerate(references):
            result = align_to_reference(targets[rows], np.ones_like(targets[rows]), reference, space)
            for row, rotation_index, cc in zip(rows, result.rotation_index, result.cc):
                coarse[row, sign_index] = (float(cc), space.rotations[rotation_index], space.max_shift)
    scores = []
    for row, prior in enumerate(priors):
        rng = np.random.default_rng(seed)     # per class, in old draw order, so scores do not depend on which classes share a job
        best = -np.inf
        for sign_index, reference in enumerate(references):
            score, rotation, max_shift = coarse[row, sign_index]
            best = max(best, _refine(targets[row], reference, prior, rotation, score, max_shift, n_local, rng))
        scores.append(best)
    return scores

# register_score: register_scores for a single class average
def register_score(average: np.ndarray, simulated: np.ndarray, prior: OrientationPrior, **options) -> float:
    return register_scores([average], simulated, [prior], **options)[0]
