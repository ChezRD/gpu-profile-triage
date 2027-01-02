"""Thin loader for optional isolated stdlib `ctypes` Python bindings (`--emit-py-demo`)."""
from __future__ import annotations

from pathlib import Path

from .codegen_core import resolve_template_dir

_TMPL_DIR = resolve_template_dir("common_bindings") / "python"


def render_cg_ffi_py() -> str:
    """Return static stdlib `ctypes` bindings from `templates/bindings/python/cg_ffi.py`."""
    return (_TMPL_DIR / "cg_ffi.py").read_text(encoding="utf-8")


def render_demo_layer_cycle_py() -> str:
    """Return static end-to-end demo script from `templates/bindings/python/demo_layer_cycle.py`."""
    return (_TMPL_DIR / "demo_layer_cycle.py").read_text(encoding="utf-8")


def render_cg_codec_ffi_py() -> str:
    """Render codec ABI stdlib `ctypes` bindings + `CgActDesc.from_dlpack`."""
    from .codegen_abi_gen import render_cg_codec_ffi_py as _render

    return _render()


def emit_py_demo(bundle_dir: Path) -> list[Path]:
    """Copy isolated stdlib `ctypes` bindings + demo script into `<bundle_dir>/bindings/python/`."""
    out_dir = Path(bundle_dir) / "bindings" / "python"
    out_dir.mkdir(parents=True, exist_ok=True)
    ffi_p = out_dir / "cg_ffi.py"
    codec_ffi_p = out_dir / "cg_codec_ffi.py"
    demo_p = out_dir / "demo_layer_cycle.py"
    ffi_p.write_text(render_cg_ffi_py(), encoding="utf-8")
    codec_ffi_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
    demo_p.write_text(render_demo_layer_cycle_py(), encoding="utf-8")
    return [ffi_p, codec_ffi_p, demo_p]
