from __future__ import annotations

import functools
import re

from ..codegen_core import resolve_template_dir

_BENCH_TMPL_DIR = resolve_template_dir("bench", "cuda")
_TOK_RE = re.compile(r"@@([A-Za-z0-9_]+)@@")
_SEC_RE = re.compile(r"^//\s*@tmpl:begin\s+([A-Za-z0-9_]+)\n(.*?)\n//\s*@tmpl:end\s+\1$", re.MULTILINE | re.DOTALL)


@functools.cache
def _load_sections(name: str) -> dict[str, str]:
    txt = (_BENCH_TMPL_DIR / name).read_text(encoding="utf-8")
    return {m.group(1): m.group(2) + "\n" for m in _SEC_RE.finditer(txt)}


def load_bench_tmpl(name: str, section: str | None = None, **subs: object) -> str:
    """Load a CUDA bench harness template (or `@tmpl` section) from `templates/bench/` and substitute `@@KEY@@`."""
    if section is not None:
        secs = _load_sections(name)
        if section not in secs:
            raise KeyError(f"Missing `@tmpl` section `{section}` in `templates/bench/{name}`.")
        txt = secs[section]
    else:
        txt = (_BENCH_TMPL_DIR / name).read_text(encoding="utf-8")
    if not subs:
        return txt
    return _TOK_RE.sub(lambda m: str(subs[m.group(1)]) if m.group(1) in subs else m.group(0), txt)


_COMMON_HEADER = load_bench_tmpl("bench_common_harness.cu.tmpl")
