'''
STAMP: array backend, numpy on the CPU or cupy on every assigned GPU
'''

# Import external dependencies
import numpy as np, threading
import scipy.fft as sfft
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as ndi_cpu

# _Namespace: forwards attribute access to a module that can be swapped, so names imported once follow active backend
class _Namespace:
    # __init__: start on the given module
    def __init__(self, module) -> None:
        self._module = module

    # __getattr__: only called for names not on forwarder itself
    def __getattr__(self, name: str):
        return getattr(self._module, name)

    # use: point forwarder at another module
    def use(self, module) -> None:
        self._module = module

# xp: array namespace for volume-sized work (numpy, or cupy after use_gpu)
xp = _Namespace(np)

# ndi: ndimage namespace (scipy.ndimage, or cupyx.scipy.ndimage after use_gpu)
ndi = _Namespace(ndi_cpu)

# _cupy: the cupy module while the GPU backend is active, otherwise None
_cupy = None

# use_gpu: switch xp, ndi and the FFTs to cupy
def use_gpu() -> None:
    global _cupy
    import cupy, cupyx.scipy.ndimage as cupy_ndi    # imported here so the CPU path never needs cupy
    xp.use(cupy)
    ndi.use(cupy_ndi)
    _cupy = cupy

# use_cpu: switch back to numpy and scipy
def use_cpu() -> None:
    global _cupy
    xp.use(np)
    ndi.use(ndi_cpu)
    _cupy = None

# on_gpu: whether the backend is active
def on_gpu() -> bool:
    return _cupy is not None

# asdevice: move a host array to current device (no-op on CPU)
def asdevice(a: np.ndarray) -> np.ndarray:
    return a if _cupy is None else _cupy.asarray(a)

# asnumpy: move a backend array to host, for checkpoints, stores and results
def asnumpy(a: np.ndarray) -> np.ndarray:
    return a if _cupy is None else _cupy.asnumpy(a)

# fftn: complex FFT over axes, threaded on CPU
def fftn(a: np.ndarray, *, axes: tuple[int, ...], workers: int = 1) -> np.ndarray:
    return sfft.fftn(a, axes=axes, workers=workers) if _cupy is None else _cupy.fft.fftn(a, axes=axes)

# rfftn: real FFT over axes, threaded on CPU
def rfftn(a: np.ndarray, *, axes: tuple[int, ...], workers: int = 1) -> np.ndarray:
    return sfft.rfftn(a, axes=axes, workers=workers) if _cupy is None else _cupy.fft.rfftn(a, axes=axes)

# irfftn: inverse real FFT to shape s over axes, threaded on CPU
def irfftn(a: np.ndarray, s: tuple[int, ...], *, axes: tuple[int, ...], workers: int = 1) -> np.ndarray:
    return sfft.irfftn(a, s=s, axes=axes, workers=workers) if _cupy is None else _cupy.fft.irfftn(a, s=s, axes=axes)

# _bound: per-thread flag set while a thread is pinned to one device by device_map
_bound = threading.local()

# device_count: GPUs work can be spread over from this thread (1 on CPU or inside a device_map thread)
def device_count() -> int:
    if _cupy is None or getattr(_bound, 'active', False):
        return 1
    return _cupy.cuda.runtime.getDeviceCount()

# device_map: fn over items in item order (on GPU items go round-robin to every visible device with one host thread each, run in turn on CPU or when already pinned to a device)
def device_map[T, R](fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
    n_devices = min(device_count(), len(items))
    if n_devices <= 1:
        return [fn(item) for item in items]

    # _run: every item assigned to one device, on that device
    def _run(device: int) -> list[tuple[int, R]]:
        _bound.active = True
        try:
            with _cupy.cuda.Device(device):
                return [(i, fn(items[i])) for i in range(device, len(items), n_devices)]
        finally:
            _bound.active = False

    with ThreadPoolExecutor(n_devices) as pool:
        done = [pair for part in pool.map(_run, range(n_devices)) for pair in part]
    return [result for _, result in sorted(done, key=lambda pair: pair[0])]
