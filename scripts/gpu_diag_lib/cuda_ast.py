"""C++/CUDA AST & lexical-mask client backed by official `tree-sitter` + `tree-sitter-cuda`.

Execution chain (strict `python -> host -> docker` parity, zero host `PATH` mutation):
  1. Optional in-process Python `tree-sitter` + `tree-sitter-cuda` packages (fastest, no subprocess,
     bypassed when `GPU_TRIAGE_TREE_SITTER_NO_PY=1` or explicit `GPU_TRIAGE_TREE_SITTER_BIN` is set).
  2. Existing host `tree-sitter` binary (when `GPU_TRIAGE_TREE_SITTER_BIN` or `PATH` provides
     `tree-sitter` configured with a `tree-sitter-cuda` grammar, e.g. `GPU_TRIAGE_TREE_SITTER_CONFIG`).
  3. Warm `gpu-triage-faial:2024.08` Docker container (`/usr/local/bin/tree-sitter` +
     `/opt/tree-sitter/lib/cuda.so` + `/opt/tree-sitter/config.json`) via `docker_tool.py`.

Zero hand-rolled C++/CUDA parser in Python; only a small CST-to-AST walker and conservative
integer interval evaluator (`eval_int_bounds_tokens`) for `constexpr` SMEM array bounds.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import uuid
import zlib
from pathlib import Path
from typing import Any

from .common import get_work_tmp_root, run_cmd
from .cuda_ast_parts.bounds import (
    _find_matching,
    _find_matching_angle,
    _parse_type_head,
    eval_int_bounds_tokens,
    tokens_to_compact_str,
    union_bounds,
)
from .cuda_ast_parts.tu_builder import (
    _apply_char_masks,
    _child_by_field,
    _children_by_field,
    _collect_decl_quals,
    _decl_child,
    _et_to_parsed_tu,
    _extract_asm_template,
    _extract_func_name,
    _extract_type_name,
    _has_func_declarator,
    _is_zero_preproc_cond,
    _lex_anon_text,
    _node_byte_span,
    _node_lines,
    _node_tokens,
    _normalize_cuda_attrs_same_len,
    _parse_with_python_tree_sitter,
    _pos_tables,
    _raw_slice,
    _trim_ts_xml_doc,
    _ts_node_to_et,
    _unpack_type_descriptor,
    _unwrap_declarator,
    _xml_to_parsed_tu,
)
from .cuda_ast_parts.types import (
    _DOCKER_TS_BIN,
    _DOCKER_TS_CFG,
    _HELPER_EXCLUDED,
    _INT_BASE_TYPES,
    _PP_TOK_RE,
    _SIZEOF_TYPES,
    _XML_CTRL_RE,
    _ZERO_COND_SET,
    AssignExpr,
    CallExpr,
    CastExpr,
    ConstDecl,
    DefineDecl,
    EnumDecl,
    EnumItem,
    IntBounds,
    ParsedCudaTU,
    ScopeBlock,
    Tok,
    TypeAliasDecl,
    VarDecl,
)
from .docker_tool import acquire_docker_session, docker_daemon_ready, run_in_docker_session

# Process-local SHA-256 AST cache (avoids duplicate `tree-sitter` invocations across audit/hygiene)
_AST_CACHE: dict[str, ParsedCudaTU] = {}
_HOST_TS_PROBE: tuple[str, list[str]] | bool | None = False  # False = unprobed, None = unavailable
_PY_TS_LOCK = threading.Lock()
_PY_TS_LOCAL = threading.local()
_PY_TS_LANG: Any | bool | None = False  # False = unprobed, None = unavailable
_PY_TS_MOD: Any | None = None


def _resolve_python_ts_parser() -> Any | None:
    """Return a thread-local in-process `tree_sitter.Parser` for CUDA when Python packages are installed.

    Bypassed cleanly when `GPU_TRIAGE_TREE_SITTER_NO_PY=1` or an explicit `GPU_TRIAGE_TREE_SITTER_BIN`
    override is configured in the environment.
    """
    global _PY_TS_LANG, _PY_TS_MOD
    if os.environ.get("GPU_TRIAGE_TREE_SITTER_NO_PY", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    if os.environ.get("GPU_TRIAGE_TREE_SITTER_BIN", "").strip():
        return None
    if _PY_TS_LANG is False:
        with _PY_TS_LOCK:
            if _PY_TS_LANG is False:
                try:
                    import tree_sitter  # type: ignore[import-not-found]
                    import tree_sitter_cuda  # type: ignore[import-not-found]

                    lang = tree_sitter.Language(tree_sitter_cuda.language())
                    probe_parser = tree_sitter.Parser(lang)
                    probe = probe_parser.parse(b"__global__ void _ts_probe() {}\n")
                    if probe is not None and probe.root_node.type == "translation_unit":
                        _PY_TS_MOD = tree_sitter
                        _PY_TS_LANG = lang
                    else:
                        _PY_TS_LANG = None
                except Exception:
                    _PY_TS_LANG = None
    if _PY_TS_LANG is None or _PY_TS_LANG is False or _PY_TS_MOD is None:
        return None
    parser = getattr(_PY_TS_LOCAL, "parser", None)
    if parser is None:
        parser = _PY_TS_MOD.Parser(_PY_TS_LANG)
        _PY_TS_LOCAL.parser = parser
    return parser


def active_tree_sitter_backend() -> str:
    """Return the active CUDA AST backend (`python`, `host`, or `docker`)."""
    if _resolve_python_ts_parser() is not None:
        return "python"
    return resolve_tree_sitter_backend()[0]


def resolve_tree_sitter_backend() -> tuple[str, str | None, list[str]]:
    """Resolve `host -> docker` backend for the official `tree-sitter` CLI + `tree-sitter-cuda` grammar."""
    global _HOST_TS_PROBE
    if _HOST_TS_PROBE is False:
        cand = os.environ.get("GPU_TRIAGE_TREE_SITTER_BIN", "").strip() or shutil.which("tree-sitter")
        if cand:
            cfg = os.environ.get("GPU_TRIAGE_TREE_SITTER_CONFIG", "").strip()
            extra: list[str] = ["--config-path", cfg] if cfg else []
            # Probe once that host tree-sitter actually has a CUDA grammar registered for `.cu`
            try:
                with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False, encoding="utf-8") as tf:
                    tf.write("__global__ void _ts_probe() {}\n")
                    tpath = tf.name
                try:
                    r = run_cmd([cand, "parse", *extra, "--xml", tpath], timeout=10)
                    if r.returncode == 0 and "<translation_unit" in (r.stdout or ""):
                        _HOST_TS_PROBE = (cand, extra)
                    else:
                        _HOST_TS_PROBE = None
                finally:
                    Path(tpath).unlink(missing_ok=True)
            except Exception:
                _HOST_TS_PROBE = None
        else:
            _HOST_TS_PROBE = None
    if isinstance(_HOST_TS_PROBE, tuple):
        return ("host", _HOST_TS_PROBE[0], _HOST_TS_PROBE[1])
    return ("docker", _DOCKER_TS_BIN, ["--config-path", _DOCKER_TS_CFG, "--scope", "source.cpp"])


def _run_tree_sitter_xml_batch(sources: list[str]) -> list[str]:
    """Parse one or more CUDA sources in a single `tree-sitter parse --xml` invocation (`host -> docker`)."""
    if not sources:
        return []
    backend, bin_path, extra_args = resolve_tree_sitter_backend()
    work_root = get_work_tmp_root()
    with tempfile.TemporaryDirectory(prefix="ts_ast_", dir=str(work_root)) as td:
        td_path = Path(td)
        paths: list[str] = []
        for idx, src in enumerate(sources):
            fp = td_path / f"f{idx}.cu"
            fp.write_bytes(_normalize_cuda_attrs_same_len(src))
            paths.append(str(fp))

        cli_args = ["parse", *extra_args, "--xml", *paths]
        timeout_s = max(120, 30 * len(sources))
        last_err = ""
        for _attempt in range(2):
            if backend == "host" and bin_path:
                res = run_cmd([bin_path, *cli_args], timeout=timeout_s)
            else:
                ok, err = docker_daemon_ready()
                if not ok:
                    raise RuntimeError(
                        f"CUDA AST parsing requires `tree-sitter` (with CUDA grammar) on host or Docker (`gpu-triage-faial:2024.08`), "
                        f"but Docker is unavailable: {err or 'daemon not reachable'}"
                    )
                with acquire_docker_session("faial", required_paths=[work_root], ro_paths=[work_root]) as sess:
                    res = run_in_docker_session(sess, _DOCKER_TS_BIN, cli_args, timeout=timeout_s)

            stdout = res.stdout or ""
            xml_idx = stdout.find('<?xml version="1.0"?>')
            if xml_idx != -1:
                raw_chunks = stdout[xml_idx:].split('<?xml version="1.0"?>')
            else:
                raw_chunks = stdout.split('<?xml version="1.0"?>')
            parts = [_trim_ts_xml_doc(p) for p in raw_chunks if p.strip()]
            valid = (
                len(parts) == len(sources)
                and all(p.startswith("<") and "</translation_unit>" in p for p in parts)
            )
            if valid:
                return parts
            stderr_snip = (res.stderr or "").strip()[:300]
            stdout_snip = stdout.strip()[:200]
            last_err = (
                f"tree-sitter parse --xml returned {len(parts)} valid AST(s) for {len(sources)} source(s) "
                f"(rc={res.returncode}): stderr={stderr_snip!r} stdout={stdout_snip!r}"
            )
        raise RuntimeError(last_err)



_DISK_CACHE_VERSION = "ts_xml_v1"


def _disk_cache_dir() -> Path | None:
    if os.environ.get("GPU_TRIAGE_AST_CACHE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        d = get_work_tmp_root() / f"gd_ts_ast_cache_{os.getuid()}"
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        return None


def _disk_cache_key(src: str) -> str:
    h = hashlib.sha256()
    h.update(_DISK_CACHE_VERSION.encode("ascii"))
    h.update(b"\0")
    h.update(src.encode("utf-8", errors="replace"))
    return h.hexdigest()


def _disk_cache_read(cache_dir: Path, disk_key: str) -> str | None:
    fp = cache_dir / f"{disk_key}.zxml"
    try:
        if not fp.is_file():
            return None
        return zlib.decompress(fp.read_bytes()).decode("utf-8")
    except (OSError, zlib.error, UnicodeDecodeError):
        return None


def _disk_cache_write(cache_dir: Path, disk_key: str, xml_doc: str) -> None:
    fp = cache_dir / f"{disk_key}.zxml"
    if fp.is_file():
        return
    tmp = cache_dir / f".{disk_key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(zlib.compress(xml_doc.encode("utf-8"), level=1))
        os.replace(tmp, fp)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def prefetch_cuda_asts(sources: list[str]) -> None:
    """Batch-parse all uncached CUDA sources (`native python tree_sitter -> disk cache -> host CLI -> docker`)."""
    py_parser = _resolve_python_ts_parser()
    if py_parser is not None:
        for src in sources:
            key = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
            if key in _AST_CACHE:
                continue
            _AST_CACHE[key] = _parse_with_python_tree_sitter(src, py_parser)
        return
    cache_dir = _disk_cache_dir()
    missing_keys: list[str] = []
    missing_dkeys: list[str] = []
    missing_srcs: list[str] = []
    seen_batch: set[str] = set()
    for src in sources:
        key = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
        if key in _AST_CACHE or key in seen_batch:
            continue
        seen_batch.add(key)
        dkey = _disk_cache_key(src) if cache_dir is not None else ""
        if cache_dir is not None:
            cached_xml = _disk_cache_read(cache_dir, dkey)
            if cached_xml is not None:
                try:
                    _AST_CACHE[key] = _xml_to_parsed_tu(src, cached_xml)
                    continue
                except Exception:
                    pass
        missing_keys.append(key)
        missing_dkeys.append(dkey)
        missing_srcs.append(src)
    if not missing_srcs:
        return
    xml_docs = _run_tree_sitter_xml_batch(missing_srcs)
    for key, dkey, src, xdoc in zip(missing_keys, missing_dkeys, missing_srcs, xml_docs, strict=True):
        _AST_CACHE[key] = _xml_to_parsed_tu(src, xdoc)
        if cache_dir is not None:
            _disk_cache_write(cache_dir, dkey, xdoc)


def parse_cuda_source(src: str) -> ParsedCudaTU:
    """Return cached `ParsedCudaTU` parsed by `tree-sitter` (`python -> host -> docker`)."""
    key = hashlib.sha256(src.encode("utf-8", errors="replace")).hexdigest()
    hit = _AST_CACHE.get(key)
    if hit is not None:
        return hit
    prefetch_cuda_asts([src])
    return _AST_CACHE[key]


def parse_cpp_tu(src: str) -> ScopeBlock:
    return parse_cuda_source(src).tu


def mask_cpp(src: str, *, mask_strings: bool = True) -> str:
    """Mask C++/CUDA comments (and optionally strings/raw-strings/chars) using `tree-sitter-cuda`."""
    parsed = parse_cuda_source(src)
    return parsed.masked_no_str if mask_strings else parsed.masked_comments_only

__all__ = [
    "_AST_CACHE",
    "_DISK_CACHE_VERSION",
    "_DOCKER_TS_BIN",
    "_DOCKER_TS_CFG",
    "_HELPER_EXCLUDED",
    "_HOST_TS_PROBE",
    "_INT_BASE_TYPES",
    "_PP_TOK_RE",
    "_PY_TS_LANG",
    "_PY_TS_LOCAL",
    "_PY_TS_LOCK",
    "_PY_TS_MOD",
    "_SIZEOF_TYPES",
    "_XML_CTRL_RE",
    "_ZERO_COND_SET",
    "AssignExpr",
    "CallExpr",
    "CastExpr",
    "ConstDecl",
    "DefineDecl",
    "EnumDecl",
    "EnumItem",
    "IntBounds",
    "ParsedCudaTU",
    "ScopeBlock",
    "Tok",
    "TypeAliasDecl",
    "VarDecl",
    "_apply_char_masks",
    "_child_by_field",
    "_children_by_field",
    "_collect_decl_quals",
    "_decl_child",
    "_disk_cache_dir",
    "_disk_cache_key",
    "_disk_cache_read",
    "_disk_cache_write",
    "_et_to_parsed_tu",
    "_extract_asm_template",
    "_extract_func_name",
    "_extract_type_name",
    "_find_matching",
    "_find_matching_angle",
    "_has_func_declarator",
    "_is_zero_preproc_cond",
    "_lex_anon_text",
    "_node_byte_span",
    "_node_lines",
    "_node_tokens",
    "_normalize_cuda_attrs_same_len",
    "_parse_type_head",
    "_parse_with_python_tree_sitter",
    "_pos_tables",
    "_raw_slice",
    "_resolve_python_ts_parser",
    "_run_tree_sitter_xml_batch",
    "_trim_ts_xml_doc",
    "_ts_node_to_et",
    "_unpack_type_descriptor",
    "_unwrap_declarator",
    "_xml_to_parsed_tu",
    "active_tree_sitter_backend",
    "eval_int_bounds_tokens",
    "mask_cpp",
    "parse_cpp_tu",
    "parse_cuda_source",
    "prefetch_cuda_asts",
    "resolve_tree_sitter_backend",
    "tokens_to_compact_str",
    "union_bounds",
]
