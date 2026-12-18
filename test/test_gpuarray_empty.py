from __future__ import annotations

import importlib
import os
import sys
import types

import numpy as np


def _load_gpuarray_empty_stub(monkeypatch):
    class Error(Exception):
        pass

    class LogicError(Error):
        pass

    class ArgumentError(TypeError):
        pass

    class FakeDeviceAllocation:
        def __init__(self, nbytes):
            self.buf = bytearray(nbytes)

        def __int__(self):
            return id(self.buf)

    allocations = {}

    def mem_alloc(nbytes):
        alloc = FakeDeviceAllocation(nbytes)
        allocations[int(alloc)] = alloc.buf
        return alloc

    def memcpy_htod(dst, src):
        if dst is None:
            raise ArgumentError("dst cannot be None")
        raw = np.ascontiguousarray(src).view(np.uint8).tobytes()
        allocations[int(dst)][: len(raw)] = raw

    def memcpy_dtoh(dst, src):
        if src is None:
            raise ArgumentError("src cannot be None")
        raw = bytes(allocations[int(src)][: dst.nbytes])
        dst[...] = np.frombuffer(raw, dtype=dst.dtype).reshape(dst.shape)

    def memcpy_dtod(dst, src, size):
        if dst is None or src is None:
            raise ArgumentError(
                "memcpy_dtod(NoneType, NoneType, int) did not match C++ signature"
            )
        allocations[int(dst)][:size] = allocations[int(src)][:size]

    stub_drv = types.ModuleType("pycuda._driver")
    stub_drv.get_version = lambda: (12, 0, 0)
    stub_drv.Error = Error
    stub_drv.LogicError = LogicError
    stub_drv.Device = type("Device", (), {})
    stub_drv.Function = type("Function", (), {})
    stub_drv.Context = type(
        "Context",
        (),
        {
            "get_device": staticmethod(
                lambda: types.SimpleNamespace(
                    compute_capability=lambda: (8, 0),
                    get_attribute=lambda attr: 80,
                )
            )
        },
    )
    stub_drv.ManagedAllocation = type("ManagedAllocation", (), {})
    stub_drv.DeviceAllocation = FakeDeviceAllocation
    stub_drv.PooledDeviceAllocation = FakeDeviceAllocation
    stub_drv.device_attribute = types.SimpleNamespace(MULTIPROCESSOR_COUNT=16)
    stub_drv.mem_alloc = mem_alloc
    stub_drv.memcpy_htod = memcpy_htod
    stub_drv.memcpy_dtoh = memcpy_dtoh
    stub_drv.memcpy_dtod = memcpy_dtod
    stub_drv.bitlog2 = lambda n: int(n).bit_length() - 1
    stub_drv.DeviceMemoryPool = type("DeviceMemoryPool", (), {})
    stub_drv.PageLockedMemoryPool = type("PageLockedMemoryPool", (), {})
    stub_drv.PageLockedAllocator = type("PageLockedAllocator", (), {})

    stub_compyte = types.ModuleType("pycuda.compyte")
    stub_compyte_array = types.ModuleType("pycuda.compyte.array")
    stub_compyte_dtypes = types.ModuleType("pycuda.compyte.dtypes")

    class ArrayFlags:
        def __init__(self, ary):
            self.c_contiguous = True
            self.f_contiguous = ary.ndim <= 1
            self.forc = True

    def c_contiguous_strides(itemsize, shape):
        strides = []
        stride = itemsize
        for dim in reversed(shape):
            strides.append(stride)
            stride *= dim
        return tuple(reversed(strides))

    def f_contiguous_strides(itemsize, shape):
        strides = []
        stride = itemsize
        for dim in shape:
            strides.append(stride)
            stride *= dim
        return tuple(strides)

    def get_common_dtype(obj1, obj2, allow_double):
        dt1 = obj1.dtype if hasattr(obj1, "dtype") else obj1
        dt2 = obj2.dtype if hasattr(obj2, "dtype") else obj2
        return np.result_type(dt1, dt2)

    stub_compyte_array.ArrayFlags = ArrayFlags
    stub_compyte_array.as_strided = np.lib.stride_tricks.as_strided
    stub_compyte_array.c_contiguous_strides = c_contiguous_strides
    stub_compyte_array.f_contiguous_strides = f_contiguous_strides
    stub_compyte_array.get_common_dtype = get_common_dtype
    stub_compyte_dtypes._fill_dtype_registry = lambda respect_windows=True: None
    stub_compyte_dtypes.dtype_to_ctype = lambda dt, with_fp_tex_hack=False: str(dt)
    stub_compyte_dtypes.get_or_register_dtype = lambda name, dt: None
    stub_compyte_dtypes.register_dtype = lambda dt, ctype: None
    stub_compyte_dtypes.parse_c_arg_backend = lambda *args, **kwargs: None

    stub_char = types.ModuleType("pycuda.characterize")
    stub_char.has_double_support = lambda: True
    stub_char.platform_bits = lambda: 64

    class StrictKernel:
        def prepared_async_call(self, grid, block, stream, *args):
            # Mimic pycuda._pvt_struct.pack failing when None is passed for a pointer arg.
            if any(arg is None for arg in args):
                raise RuntimeError("required argument is not an integer")

    stub_elwise = types.ModuleType("pycuda.elementwise")
    for kernel_getter in (
        "get_axpbyz_kernel",
        "get_axpbz_kernel",
        "get_binary_op_kernel",
        "get_scalar_op_kernel",
        "get_rdivide_elwise_kernel",
        "get_fill_kernel",
        "get_unary_func_kernel",
        "get_pow_array_kernel",
        "get_reverse_kernel",
        "get_copy_kernel",
        "get_real_kernel",
        "get_imag_kernel",
        "get_conj_kernel",
        "get_if_positive_kernel",
        "get_where_kernel",
        "get_binary_minmax_kernel",
        "get_logical_not_kernel",
    ):
        setattr(stub_elwise, kernel_getter, lambda *args, **kwargs: StrictKernel())

    try:
        import pytools  # ruff:ignore[unused-import]
    except ImportError:
        stub_pytools = types.ModuleType("pytools")
        stub_pytools.memoize = lambda func: func
        stub_pytools.memoize_method = lambda func: func
        stub_pytools.Record = type("Record", (), {})
        stub_pytools.match_precision = lambda dtype, match: dtype
        stub_pytools.argmin2 = lambda seq: min(seq, key=lambda pair: pair[1])[0]
        stub_pytools.single_valued = lambda it: next(iter(it))
        monkeypatch.setitem(sys.modules, "pytools", stub_pytools)

    monkeypatch.setattr(os, "add_dll_directory", lambda path: None, raising=False)
    monkeypatch.setitem(sys.modules, "pycuda._driver", stub_drv)
    monkeypatch.setitem(sys.modules, "pycuda.compyte", stub_compyte)
    monkeypatch.setitem(sys.modules, "pycuda.compyte.array", stub_compyte_array)
    monkeypatch.setitem(sys.modules, "pycuda.compyte.dtypes", stub_compyte_dtypes)
    monkeypatch.setitem(sys.modules, "pycuda.characterize", stub_char)
    monkeypatch.setitem(sys.modules, "pycuda.elementwise", stub_elwise)

    for mod_name in ("pycuda.driver", "pycuda.tools", "pycuda.gpuarray"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    ga = importlib.import_module("pycuda.gpuarray")
    monkeypatch.setattr(ga, "splay", lambda n, dev=None: ((1, 1), (32, 1, 1)))
    return ga


def test_zero_sized_gpuarray_arithmetic_and_copy(monkeypatch):
    ga = _load_gpuarray_empty_stub(monkeypatch)
    empty_np = np.array([], dtype=np.float64)
    empty_gpu = ga.to_gpu(empty_np)
    empty_gpu_other = ga.to_gpu(empty_np)

    for res in (
        empty_gpu + empty_gpu_other,
        empty_gpu - empty_gpu,
        empty_gpu * empty_gpu,
        empty_gpu / empty_gpu,
        empty_gpu + 0,
        empty_gpu + 1,
        empty_gpu - 0,
        empty_gpu - 1,
        1 - empty_gpu,
        -empty_gpu,
        2 * empty_gpu,
        empty_gpu / 1,
        empty_gpu / 2,
        2 / empty_gpu,
        abs(empty_gpu),
        empty_gpu ** 2,
        2 ** empty_gpu,
        empty_gpu.copy(),
        empty_gpu.reverse(),
        empty_gpu.astype(np.float32),
        empty_gpu == empty_gpu_other,
        empty_gpu == 0,
    ):
        assert res.shape == (0,)
        assert res.size == 0
        assert res.get().size == 0


def test_zero_sized_gpuarray_creation_and_helpers(monkeypatch):
    ga = _load_gpuarray_empty_stub(monkeypatch)
    empty_gpu = ga.zeros((0,), dtype=np.float64)
    assert empty_gpu.shape == (0,)
    assert ga.ones((0,), dtype=np.float64).shape == (0,)
    assert ga.zeros_like(empty_gpu).shape == (0,)
    assert ga.ones_like(empty_gpu).shape == (0,)
    assert empty_gpu.fill(3.0).shape == (0,)
    assert empty_gpu.reshape((0, 2)).shape == (0, 2)
    assert empty_gpu.view().shape == (0,)
    assert empty_gpu.reshape((0, 1)).squeeze().shape == (0,)
    assert empty_gpu[:].shape == (0,)
    empty_gpu[:] = 0.0
    assert ga.concatenate([empty_gpu, empty_gpu]).shape == (0,)
    assert empty_gpu.ptr == 0

    empty_bool = ga.to_gpu(np.array([], dtype=bool))
    assert ga.minimum(empty_gpu, empty_gpu).shape == (0,)
    assert ga.maximum(empty_gpu, empty_gpu).shape == (0,)
    assert ga.if_positive(empty_gpu, empty_gpu, empty_gpu).shape == (0,)
    assert ga.where(empty_bool, empty_gpu, empty_gpu).shape == (0,)
    assert ga.logical_and(empty_bool, empty_bool).shape == (0,)
    assert ga.logical_or(empty_bool, empty_bool).shape == (0,)
    assert ga.logical_not(empty_bool).shape == (0,)
