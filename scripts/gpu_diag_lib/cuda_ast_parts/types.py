"""AST dataclasses and shared lexical/type constants for `cuda_ast`."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..file_routing import docker_paths_cfg

IntBounds = tuple[int, int]

_DPATHS = docker_paths_cfg()
_DOCKER_TS_BIN = str(_DPATHS["tree_sitter_bin"])
_DOCKER_TS_CFG = str(_DPATHS["tree_sitter_cfg"])

_SIZEOF_TYPES: dict[str, int] = {
    "bool": 1, "char": 1, "int8_t": 1, "uint8_t": 1,
    "short": 2, "int16_t": 2, "uint16_t": 2,
    "half": 2, "__half": 2, "__nv_bfloat16": 2, "nv_bfloat16": 2,
    "int": 4, "unsigned": 4, "unsigned int": 4, "int32_t": 4, "uint32_t": 4,
    "float": 4, "half2": 4, "__half2": 4, "__nv_bfloat162": 4,
    "long": 8, "int64_t": 8, "uint64_t": 8, "size_t": 8, "double": 8,
    "float2": 8, "int2": 8, "uint2": 8,
    "float4": 16, "int4": 16, "uint4": 16, "double2": 16,
}

_INT_BASE_TYPES = frozenset({
    "bool", "char", "short", "int", "long", "signed", "unsigned", "unsigned int",
    "size_t", "ptrdiff_t", "intptr_t", "uintptr_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "auto",
})

_HELPER_EXCLUDED = frozenset({
    "main", "if", "else", "for", "while", "do", "switch", "case", "return",
    "sizeof", "alignof", "decltype", "static_assert",
})

_PP_TOK_RE = re.compile(
    r"0[xXbB][0-9a-fA-F']+[uUlL]*|\d[0-9']*[uUlL]*|[A-Za-z_][A-Za-z0-9_]*|"
    r"<<=|>>=|->\*|\.\.\.|::|->|<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^]=|\+\+|--|\S"
)
_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ZERO_COND_SET = frozenset({"0", "0u", "0U", "0l", "0L", "false"})


@dataclass(frozen=True)
class Tok:
    kind: str  # ID, NUM, OP, STR
    text: str
    line: int


@dataclass
class DefineDecl:
    name: str
    expr_tokens: list[Tok]
    line: int


@dataclass
class TypeAliasDecl:
    name: str
    target_type: str
    is_const: bool
    ptr_depth: int
    line: int


@dataclass
class ConstDecl:
    name: str
    expr_tokens: list[Tok]
    line: int


@dataclass
class EnumItem:
    name: str
    expr_tokens: list[Tok] | None
    line: int


@dataclass
class EnumDecl:
    name: str | None
    items: list[EnumItem]
    line: int


@dataclass
class VarDecl:
    storage_quals: tuple[str, ...]
    is_pointee_const: bool
    base_type: str
    ptr_depth: int
    is_restrict: bool
    name: str
    array_dims: list[list[Tok]]
    init_tokens: list[Tok]
    line: int
    end_line: int
    is_param: bool = False


@dataclass
class CallExpr:
    callee: str
    args: list[list[Tok]]
    line: int


@dataclass
class CastExpr:
    cast_kind: str
    target_type: str
    target_ptr_depth: int
    target_is_const: bool
    arg_tokens: list[Tok]
    line: int


@dataclass
class AssignExpr:
    lhs_tokens: list[Tok]
    rhs_tokens: list[Tok]
    line: int


@dataclass
class ScopeBlock:
    kind: str  # tu, namespace, record, function, block
    name: str | None = None
    template_params: tuple[str, ...] = ()
    params: list[VarDecl] = field(default_factory=list)
    items: list[Any] = field(default_factory=list)
    line: int = 1


@dataclass
class ParsedCudaTU:
    tu: ScopeBlock
    masked_no_str: str
    masked_comments_only: str
    helpers: list[dict[str, Any]]
    globals: list[dict[str, Any]]
    asms: list[dict[str, Any]]
    launches: list[dict[str, Any]]


