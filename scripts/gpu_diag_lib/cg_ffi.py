"""Host-side ctypes bindings exposing `cg_linear_exec_host` and `cg_cpu_active_isa_name`."""
from __future__ import annotations

import ctypes
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

from .codegen_abi_gen import render_cg_codec_ffi_py

_CACHED_ABI_MOD: Any | None = None


def load_codec_abi_module() -> Any:
    """Load the generated stdlib ctypes ABI module from `config/abi_schema.toml`."""
    global _CACHED_ABI_MOD
    if _CACHED_ABI_MOD is not None:
        return _CACHED_ABI_MOD
    with tempfile.TemporaryDirectory(prefix="cg_codec_abi_py_") as td:
        mod_path = Path(td) / "cg_codec_ffi_gen.py"
        mod_path.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
        spec = importlib.util.spec_from_file_location("cg_codec_ffi_gen", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Failed to create module spec for generated cg_codec_ffi_gen.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CACHED_ABI_MOD = mod
        return mod


class CgHostRuntimeLib:
    """Thin ctypes wrapper over `libcg_runtime.so` for Pure-C11 host CPU SIMD execution."""

    def __init__(self, lib_path: str | Path) -> None:
        self.abi = load_codec_abi_module()
        self.lib_path = Path(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))

        self._lib.cg_cpu_active_isa_name.argtypes = []
        self._lib.cg_cpu_active_isa_name.restype = ctypes.c_char_p

        self._lib.cg_last_error_str.argtypes = [ctypes.c_void_p]
        self._lib.cg_last_error_str.restype = ctypes.c_char_p

        self._lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
        self._lib.cg_codec_from_name.restype = ctypes.c_uint32

        self._lib.cg_linear_exec_host.argtypes = [
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.POINTER(self.abi.CgWeightDesc),
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.POINTER(self.abi.CgLinearOpts),
        ]
        self._lib.cg_linear_exec_host.restype = ctypes.c_int32

    def active_isa_name(self) -> str:
        raw = self._lib.cg_cpu_active_isa_name()
        return raw.decode("utf-8", errors="replace") if raw else "invalid"

    def last_error(self) -> str:
        raw = self._lib.cg_last_error_str(None)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def codec_from_name(self, name: str) -> int:
        return int(self._lib.cg_codec_from_name(name.encode("utf-8")))

    def linear_exec_host(
        self,
        x_host: Any,
        w_host: Any,
        y_host: Any,
        res_opt_host: Any | None = None,
        opts: Any | None = None,
    ) -> int:
        res_ptr = ctypes.byref(res_opt_host) if res_opt_host is not None else None
        opts_ptr = ctypes.byref(opts) if opts is not None else None
        return int(
            self._lib.cg_linear_exec_host(
                ctypes.byref(x_host),
                ctypes.byref(w_host),
                res_ptr,
                ctypes.byref(y_host),
                opts_ptr,
            )
        )


def cg_linear_exec_host(
    lib_path: str | Path,
    x_host: Any,
    w_host: Any,
    y_host: Any,
    res_opt_host: Any | None = None,
    opts: Any | None = None,
) -> int:
    """Convenience entry point calling `cg_linear_exec_host` in `libcg_runtime.so`."""
    return CgHostRuntimeLib(lib_path).linear_exec_host(
        x_host,
        w_host,
        y_host,
        res_opt_host=res_opt_host,
        opts=opts,
    )
