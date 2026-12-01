"""cuDSS 0.4 sparse LU on the current Torch CUDA stream (CUDA 12)."""
from __future__ import annotations

import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import os

import torch


_ANALYSIS, _FACTORIZATION, _SOLVE = 1, 2, 8
_INFO, _LU_NNZ, _MEMORY_ESTIMATES = 0, 1, 12
_GENERAL, _FULL, _ZERO_BASED, _COLUMN_MAJOR = 0, 0, 0, 0
_CUDA_I32 = 10
_CUDA_COMPLEX = {torch.complex64: 4, torch.complex128: 5}


class _Library:
    """Bind the stable set of calls used by the pinned cuDSS 0.4 ABI."""

    def __init__(self, path):
        self.path = str(path)
        if os.name == "nt":
            directories = [Path(path).parent, Path(torch.__file__).parent / "lib"]
            added = [os.add_dll_directory(str(folder.resolve())) for folder in directories if folder.is_dir()]
            try:
                self.dll = ct.WinDLL(self.path)
            finally:
                for item in added:
                    item.close()
        else:
            self.dll = ct.CDLL(self.path)
        integer, wide, ptr = ct.c_int, ct.c_int64, ct.c_void_p
        out = ct.POINTER(ptr)
        self._bind("GetProperty", integer, ct.POINTER(integer))
        version = []
        for property_id in range(3):
            number = integer()
            self.call("GetProperty", property_id, ct.byref(number))
            version.append(number.value)
        if tuple(version[:2]) != (0, 4):
            raise RuntimeError(f"Expected cuDSS 0.4 ABI, loaded {'.'.join(map(str, version))}")
        self.version = ".".join(map(str, version))
        self._bind("Create", out)
        self._bind("Destroy", ptr)
        self._bind("ConfigCreate", out)
        self._bind("ConfigDestroy", ptr)
        self._bind("DataCreate", ptr, out)
        self._bind("DataDestroy", ptr, ptr)
        self._bind("DataGet", ptr, ptr, integer, ptr, ct.c_size_t, ct.POINTER(ct.c_size_t))
        self._bind("SetStream", ptr, ptr)
        self._bind("MatrixCreateCsr", out, wide, wide, wide, ptr, ptr, ptr, ptr,
                   integer, integer, integer, integer, integer)
        self._bind("MatrixCreateDn", out, wide, wide, wide, ptr, integer, integer)
        self._bind("MatrixDestroy", ptr)
        self._bind("Execute", ptr, integer, ptr, ptr, ptr, ptr, ptr)

    def _bind(self, name, *arguments):
        function = getattr(self.dll, "cudss" + name)
        function.argtypes, function.restype = arguments, ct.c_int

    def call(self, name, *arguments):
        status = getattr(self.dll, "cudss" + name)(*arguments)
        if status:
            raise RuntimeError(f"cudss{name} returned status {status}")


@lru_cache(maxsize=1)
def _library():
    root = Path(__file__).resolve().parent
    name = "cudss64_0.dll" if os.name == "nt" else "libcudss.so.0"
    package_subdir = Path("nvidia/cu12") / ("bin" if os.name == "nt" else "lib")
    override = os.environ.get("TRACK_A_CUDSS")
    directories = [root / "deps" / package_subdir, root / package_subdir]
    paths = [path / name for path in directories if (path / name).is_file()]
    if override:
        path = Path(override)
        paths.insert(0, path / name if path.is_dir() else path)
    discovered = find_library("cudss")
    if discovered:
        paths.append(discovered)
    paths.append(name)
    errors = []
    for candidate in paths:
        try:
            return _Library(candidate)
        except (AttributeError, OSError, RuntimeError) as exc:
            errors.append(f"{candidate}: {exc}")
    raise RuntimeError("cuDSS 0.4 unavailable. " + " | ".join(errors))


class CudaHelmholtz:
    """Use one numeric factor of the complex-symmetric auxiliary operator."""

    def __init__(self, background, operator, device, dtype, counts, setup):
        self.device, self.dtype, self.counts = device, dtype, counts
        self.library = _library()
        self.handle, self.config, self.data, self.matrix = (ct.c_void_p() for _ in range(4))
        self.buffers = {}
        self.n = operator.shape[0]
        self.stream = torch.cuda.current_stream(device)
        call = self.library.call
        setup.update(cudss_version=self.library.version, cudss_library=self.library.path,
                     analysis_reordering_location="host", factor_location="cuda",
                     preconditioner_location="cuda")
        try:
            with torch.cuda.device(device):
                free_before = torch.cuda.mem_get_info(device)[0]
                start = perf_counter()
                rows, columns, values = self._csr(operator)
                self.operator_storage = rows, columns, values
                back_rows, back_columns, back_values = self._csr(background)
                self.background = torch.sparse_csr_tensor(
                    back_rows, back_columns, back_values, size=operator.shape, device=device)
                call("Create", ct.byref(self.handle))
                call("SetStream", self.handle, self.stream.cuda_stream)
                call("ConfigCreate", ct.byref(self.config))
                call("DataCreate", self.handle, ct.byref(self.data))
                call("MatrixCreateCsr", ct.byref(self.matrix), self.n, self.n, operator.nnz,
                     rows.data_ptr(), None, columns.data_ptr(), values.data_ptr(),
                     _CUDA_I32, _CUDA_COMPLEX[dtype], _GENERAL, _FULL, _ZERO_BASED)
                _, _, b, x = self._dense_buffers(1)
                self.stream.synchronize()
                setup["cudss_storage_setup_wall_seconds"] = perf_counter() - start
                self._stage("symbolic_analysis", _ANALYSIS, x, b, setup)
                estimates = self._data(_MEMORY_ESTIMATES, ct.c_int64 * 16, optional=True)
                if estimates is not None:
                    setup["cudss_memory_estimates_bytes"] = {
                        "permanent_device": estimates[0], "peak_device": estimates[1],
                        "permanent_host": estimates[2], "peak_host": estimates[3],
                    }
                    if estimates[1] > torch.cuda.mem_get_info(device)[0]:
                        raise RuntimeError("cuDSS estimated GPU peak exceeds available memory")
                counts["sparse_LU_attempts"] += 1
                self._stage("numerical_factor", _FACTORIZATION, x, b, setup)
                info = self._data(_INFO, ct.c_int)
                if info:
                    raise RuntimeError(f"cuDSS numerical factorization reported info={info}")
                setup["factor_nonzeros"] = self._data(_LU_NNZ, ct.c_int64, optional=True)
                setup["cudss_system_free_bytes_before"] = free_before
                setup["cudss_system_free_bytes_after_factor"] = torch.cuda.mem_get_info(device)[0]
                counts["LU"] += 1
                counts["sparse_LU"] += 1
        except BaseException:
            self.close()
            raise

    def _csr(self, matrix):
        csr = matrix.tocsr()
        csr.sort_indices()
        arrays = (torch.tensor(csr.indptr, device=self.device, dtype=torch.int32),
                  torch.tensor(csr.indices, device=self.device, dtype=torch.int32),
                  torch.tensor(csr.data, device=self.device, dtype=self.dtype))
        self.counts["setup_sparse_H2D_bytes"] += sum(x.numel() * x.element_size() for x in arrays)
        return arrays

    def _data(self, parameter, ctype, *, optional=False):
        result, size = ctype(), ct.c_size_t()
        try:
            self.library.call("DataGet", self.handle, self.data, parameter,
                              ct.byref(result), ct.sizeof(result), ct.byref(size))
        except RuntimeError:
            if optional:
                return None
            raise
        return result.value if hasattr(result, "value") else list(result)

    def _stage(self, name, phase, x, b, setup):
        first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = perf_counter()
        first.record(self.stream)
        self._execute(phase, x, b)
        last.record(self.stream)
        last.synchronize()
        setup[f"{name}_wall_seconds"] = perf_counter() - start
        setup[f"{name}_cuda_stream_seconds"] = first.elapsed_time(last) / 1000

    def _execute(self, phase, x, b):
        self.library.call("Execute", self.handle, phase, self.config, self.data, self.matrix, x, b)

    def _dense_buffers(self, width):
        if width in self.buffers:
            return self.buffers[width]
        target = torch.zeros((width, self.n), device=self.device, dtype=self.dtype)
        output = torch.empty_like(target)
        b, x = ct.c_void_p(), ct.c_void_p()
        call = self.library.call
        try:
            for desc, matrix in ((b, target), (x, output)):
                call("MatrixCreateDn", ct.byref(desc), self.n, width, self.n,
                     matrix.data_ptr(), _CUDA_COMPLEX[self.dtype], _COLUMN_MAJOR)
        except BaseException:
            if b:
                call("MatrixDestroy", b)
            raise
        self.buffers[width] = target, output, b, x
        return self.buffers[width]

    def apply(self, value, *, adjoint):
        # L_m and L_0 are both complex symmetric.  Conjugating the operation
        # moves the adjoint through the same LU without refactorization.
        start = perf_counter()
        self.counts["sparse_LU_adjoint_RHS" if adjoint else "sparse_LU_forward_RHS"] += value.shape[1]
        with torch.cuda.stream(self.stream):
            target, output, b, x = self._dense_buffers(value.shape[1])
            rhs = torch.sparse.mm(self.background, value.conj().resolve_conj()) if adjoint else value
            target.copy_(rhs.T)
            self._execute(_SOLVE, x, b)
            solved = output.T
            result = solved.conj().resolve_conj() if adjoint else torch.sparse.mm(self.background, solved)
        self.counts["cudss_preconditioner_dispatch_wall_seconds"] += perf_counter() - start
        return result

    def close(self):
        if not self.handle:
            return
        call = self.library.call
        with torch.cuda.device(self.device):
            self.stream.synchronize()
            for _, _, b, x in self.buffers.values():
                call("MatrixDestroy", b)
                call("MatrixDestroy", x)
            self.buffers.clear()
            if self.matrix:
                call("MatrixDestroy", self.matrix)
            if self.data:
                call("DataDestroy", self.handle, self.data)
            if self.config:
                call("ConfigDestroy", self.config)
            call("Destroy", self.handle)
            self.handle = ct.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
