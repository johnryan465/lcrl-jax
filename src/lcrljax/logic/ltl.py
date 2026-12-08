"""Linear Temporal Logic (LTL) AST and parser (cleaned up from 2022 lcrl-jax).

Fixes 2022 bugs:
  - BoolMonOp now uses `.operand` consistently (previously `.arg` vs `.operand` mismatch).
  - Multi-character atomic proposition names (e.g. `sun_safe`, `on_target`), not just 1 char.
  - Supports full standard LTL operators: `!`, `X`, `F`, `G`, `U`, `&`, `|`, `->`, `True`, `False`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from pyparsing import Keyword, ParserElement, Word, alphanums, alphas, infix_notation, opAssoc

ParserElement.enable_packrat()


@dataclass(frozen=True)
class TrueOp:
    def __str__(self) -> str:
        return "True"


@dataclass(frozen=True)
class FalseOp:
    def __str__(self) -> str:
        return "False"


@dataclass(frozen=True)
class Var:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class LNot:
    operand: LTLNode

    def __str__(self) -> str:
        return f"!{self.operand}"


@dataclass(frozen=True)
class Next:
    operand: LTLNode

    def __str__(self) -> str:
        return f"X({self.operand})"


@dataclass(frozen=True)
class Eventually:
    operand: LTLNode

    def __str__(self) -> str:
        return f"F({self.operand})"


@dataclass(frozen=True)
class Always:
    operand: LTLNode

    def __str__(self) -> str:
        return f"G({self.operand})"


@dataclass(frozen=True)
class LAnd:
    left: LTLNode
    right: LTLNode

    def __str__(self) -> str:
        return f"({self.left} & {self.right})"


@dataclass(frozen=True)
class LOr:
    left: LTLNode
    right: LTLNode

    def __str__(self) -> str:
        return f"({self.left} | {self.right})"


@dataclass(frozen=True)
class Implies:
    left: LTLNode
    right: LTLNode

    def __str__(self) -> str:
        return f"({self.left} -> {self.right})"


@dataclass(frozen=True)
class Until:
    left: LTLNode
    right: LTLNode

    def __str__(self) -> str:
        return f"({self.left} U {self.right})"


LTLNode = Union[TrueOp, FalseOp, Var, LNot, Next, Eventually, Always, LAnd, LOr, Implies, Until]


def _make_unary(cls):
    return lambda toks: cls(toks[0][1])


def _make_binary_left(cls):
    def action(toks):
        items = toks[0][0::2]
        node = items[0]
        for nxt in items[1:]:
            node = cls(node, nxt)
        return node

    return action


def _make_binary_right(cls):
    def action(toks):
        items = toks[0][0::2]
        node = items[-1]
        for prev in reversed(items[:-1]):
            node = cls(prev, node)
        return node

    return action


_TRUE = Keyword("True").set_parse_action(lambda _: TrueOp())
_FALSE = Keyword("False").set_parse_action(lambda _: FalseOp())
_VAR = Word(alphas + "_", alphanums + "_").set_parse_action(lambda t: Var(t[0]))
_ATOM = _TRUE | _FALSE | _VAR

_EXPR = infix_notation(
    _ATOM,
    [
        ("!", 1, opAssoc.RIGHT, _make_unary(LNot)),
        (Keyword("X"), 1, opAssoc.RIGHT, _make_unary(Next)),
        (Keyword("F"), 1, opAssoc.RIGHT, _make_unary(Eventually)),
        (Keyword("G"), 1, opAssoc.RIGHT, _make_unary(Always)),
        (Keyword("U"), 2, opAssoc.RIGHT, _make_binary_right(Until)),
        ("&", 2, opAssoc.LEFT, _make_binary_left(LAnd)),
        ("|", 2, opAssoc.LEFT, _make_binary_left(LOr)),
        ("->", 2, opAssoc.RIGHT, _make_binary_right(Implies)),
    ],
)


class LinearTemporalLogic:
    """Parsed LTL formula wrapper with atomic proposition introspection."""

    def __init__(self, formula: LTLNode) -> None:
        self.formula = formula

    @classmethod
    def from_string(cls, text: str) -> LinearTemporalLogic:
        parsed = _EXPR.parse_string(text, parse_all=True)[0]
        return cls(parsed)

    @classmethod
    def from_file(cls, filename: str) -> LinearTemporalLogic:
        with open(filename, "r", encoding="utf-8") as f:
            return cls.from_string(f.read().strip())

    def atoms(self) -> set[str]:
        out: set[str] = set()

        def walk(node: LTLNode) -> None:
            if isinstance(node, Var):
                out.add(node.name)
            elif isinstance(node, (LNot, Next, Eventually, Always)):
                walk(node.operand)
            elif isinstance(node, (LAnd, LOr, Implies, Until)):
                walk(node.left)
                walk(node.right)

        walk(self.formula)
        return out

    def __str__(self) -> str:
        return str(self.formula)
