"""Reading BIF files (SEMANTICS.md §7) and the .bn text format (§12)."""
from __future__ import annotations

import itertools
import re
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from ._helpers import State, _not_a_state, _state_index


# BIF

_BIF_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/|[{}()\[\];,|]|[^\s{}()\[\];,|"]+', re.S)


def _parse_bif(text: str) -> Dict[str, Dict[str, Any]]:
    """BIF text -> a BayesNet spec (SEMANTICS.md §7)."""
    tokens = [t for t in _BIF_TOKEN.findall(text) if not t.startswith(("//", "/*"))]
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def take(expected: str | None = None) -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"BIF: unexpected end of file (expected {expected or 'more'})")
        tok = tokens[pos]
        if expected is not None and tok != expected:
            raise ValueError(f"BIF: expected {expected!r} but found {tok!r} (token {pos})")
        pos += 1
        return tok

    def skip_statement() -> None:
        while take() != ";":
            pass

    def number() -> float:
        tok = take()
        try:
            return float(tok)
        except ValueError:
            raise ValueError(f"BIF: expected a number, got {tok!r}") from None

    def numbers() -> List[float]:
        out = [number()]
        while peek() == ",":
            take(",")
            out.append(number())
        take(";")
        return out

    def names_until(end: str) -> List[str]:
        out = [take()]
        while peek() == ",":
            take(",")
            out.append(take())
        take(end)
        return out

    states: Dict[str, List[str]] = {}
    spec: Dict[str, Dict[str, Any]] = {}
    while peek() is not None:
        keyword = take()
        if keyword == "network":
            take()
            take("{")
            while peek() != "}":
                skip_statement()
            take("}")
        elif keyword == "variable":
            name = take()
            take("{")
            while peek() != "}":
                if peek() == "type":
                    take("type")
                    take("discrete")
                    take("[")
                    k = int(number())
                    take("]")
                    take("{")
                    listed = names_until("}")
                    take(";")
                    if len(listed) != k:
                        raise ValueError(f"BIF: variable {name!r} declares {k} states but lists {len(listed)}")
                    states[name] = listed
                else:
                    skip_statement()
            take("}")
        elif keyword == "probability":
            take("(")
            name = take()
            parents = []
            if peek() == "|":
                take("|")
                parents = names_until(")")
            else:
                take(")")
            if name not in states:
                raise ValueError(f"BIF: probability for undeclared variable {name!r}")
            take("{")
            cpt: Any = {} if parents else None
            while peek() != "}":
                head = peek()
                if head == "table":
                    take("table")
                    if parents:
                        raise ValueError(f"BIF: 'table' for {name!r}, which has parents, is not supported")
                    cpt = numbers()
                elif head == "(":
                    take("(")
                    combo = tuple(names_until(")"))
                    if not parents:
                        raise ValueError(f"BIF: parent states given for {name!r}, which has no parents")
                    if combo in cpt:
                        raise ValueError(f"BIF: parent states {combo} for {name!r} are given twice")
                    cpt[combo] = numbers()
                elif head == "default":
                    raise ValueError(f"BIF: 'default' entries (in {name!r}) are not supported")
                else:
                    skip_statement()
            take("}")
            if cpt is None:
                raise ValueError(f"BIF: no table for {name!r}")
            spec[name] = {"parents": parents, "states": states[name], "cpt": cpt}
        else:
            raise ValueError(f"BIF: unexpected {keyword!r} (token {pos - 1})")
    missing = [v for v in states if v not in spec]
    if missing:
        raise ValueError(f"BIF: no probability block for {missing}")
    return spec

# The .bn text format

_BN_TOKEN = re.compile(r'"[^"\n]*"|#.*|[=,|():]|[^\s=,|():#"]+|"')
_BN_BARE = re.compile(r'[^\s=,|():#"]+')
_BN_INT = re.compile(r"-?[0-9]+")
_BN_DECIMAL = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_BN_NUMBER = re.compile(rf"({_BN_DECIMAL})(?:/({_BN_DECIMAL}))?")


def _bn_token(value: State, state: bool = False) -> str:
    """A name or state as a .bn token, quoted when it has to be."""
    if not isinstance(value, str):
        return str(value)
    if '"' in value or "\n" in value:
        raise ValueError(f'cannot write {value!r} in .bn: it contains a double quote (") or a line break')
    bare = _BN_BARE.fullmatch(value) and not (state and _BN_INT.fullmatch(value))
    return value if bare else f'"{value}"'


class _BnLine:
    """The tokens of one .bn line, read left to right."""

    def __init__(self, number: int, text: str):
        self.lineno = number
        self.tokens = [t for t in _BN_TOKEN.findall(text) if not t.startswith("#")]
        if '"' in self.tokens:
            raise self.error('unterminated "')
        self.pos = 0

    def error(self, message: str) -> ValueError:
        return ValueError(f"line {self.lineno}: {message}")

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise self.error(f"expected {expected or 'more'!r} but found {tok or 'the end of the line'!r}")
        self.pos += 1
        return tok

    def word(self, state: bool = False) -> State:
        tok = self.take()
        if tok.startswith('"'):
            return tok[1:-1]
        if not _BN_BARE.fullmatch(tok):
            raise self.error(f"expected a name or state but found {tok!r}")
        return int(tok) if state and _BN_INT.fullmatch(tok) else tok

    def number(self) -> float:
        tok = self.take()
        m = _BN_NUMBER.fullmatch(tok)
        if not m:
            raise self.error(f"expected a number, got {tok!r}")
        value = float(m.group(1))
        if m.group(2) is not None:
            if float(m.group(2)) == 0:
                raise self.error(f"division by zero in {tok!r}")
            value /= float(m.group(2))
        if value < 0:
            raise self.error(f"probabilities must be >= 0, got {tok!r}")
        return value

    def count(self) -> float:
        """A case count after `from` (SEMANTICS.md §17)."""
        tok = self.take()
        if not re.fullmatch(_BN_DECIMAL, tok):
            raise self.error(f"expected a number of cases after 'from', got {tok!r}")
        value = float(tok)
        if value < 0:
            raise self.error(f"a number of cases must be >= 0, got {tok!r}")
        return value

    def end(self) -> None:
        if self.peek() is not None:
            raise self.error(f"unexpected {self.peek()!r}")


def _lines_text(numbers: Iterable[int]) -> str:
    numbers = sorted(set(numbers))
    return f"line {numbers[0]}" if len(numbers) == 1 else f"lines {', '.join(map(str, numbers))}"


def _parse_bn(text: str) -> Dict[str, Dict[str, Any]]:
    """.bn text -> a BayesNet spec (SEMANTICS.md §12)."""
    declared: Dict[str, Tuple[List[State], int]] = {}
    statements = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _BnLine(number, raw)
        if line.peek() is None:
            continue
        if line.peek() == "P" and len(line.tokens) > 1 and line.tokens[1] == "(":
            statements.append(line)
            continue
        name = line.word()
        line.take(":")
        states = [line.word(state=True)]
        while line.peek() == ",":
            line.take(",")
            states.append(line.word(state=True))
        line.end()
        if name in declared:
            raise line.error(f"{name!r} is declared twice (first on line {declared[name][1]})")
        if len({str(s) for s in states}) != len(states):
            raise line.error(f"a state of {name!r} is given twice: {states}")
        declared[name] = (states, number)

    def resolve_state(line: _BnLine, name: str, state: State) -> int:
        i = _state_index(declared[name][0], state)
        if i is None:
            raise line.error(_not_a_state(name, state, declared[name][0]))
        return i

    def resolve_name(line: _BnLine, name: str) -> None:
        if name not in declared:
            raise line.error(f"unknown variable {name!r}; declare it first, like {name}: no, yes")

    parents: Dict[str, Tuple[List[str], int]] = {}
    # columns[var][parent state indices] = {"entries": {state index: (p, line)}, "whole": (probs, line)}
    columns: Dict[str, Dict[Tuple[int, ...], Dict[str, Any]]] = {}
    for line in statements:
        line.take("P")
        line.take("(")
        var = line.word()
        resolve_name(line, var)
        target = None
        if line.peek() == "=":
            line.take("=")
            target = resolve_state(line, var, line.word(state=True))
        condition: Dict[str, int] = {}
        if line.peek() == "|":
            line.take("|")
            while True:
                name = line.word()
                resolve_name(line, name)
                line.take("=")
                index = resolve_state(line, name, line.word(state=True))
                if name in condition:
                    raise line.error(f"{name!r} is conditioned on twice")
                condition[name] = index
                if line.peek() != ",":
                    break
                line.take(",")
        line.take(")")
        line.take("=")
        numbers = [line.number()]
        while line.peek() == ",":
            line.take(",")
            numbers.append(line.number())
        cases = None
        if line.peek() == "from":
            line.take("from")
            cases = line.count()
        line.end()

        if var not in parents:
            parents[var] = (list(condition), line.lineno)
        elif set(condition) != set(parents[var][0]):
            first = parents[var]
            raise line.error(f"{var!r} has parents {sorted(condition)} here but {first[0]} on line {first[1]}")
        key = tuple(condition[p] for p in parents[var][0])
        column = columns.setdefault(var, {}).setdefault(key, {"entries": {}, "whole": None, "cases": []})
        if cases is not None:
            column["cases"].append((cases, line.lineno))
        states = declared[var][0]
        if target is None:
            if len(numbers) != len(states):
                raise line.error(f"needs one probability per state {states}; got {len(numbers)}")
            if column["whole"] is not None:
                raise line.error(f"this column is given twice (first on line {column['whole'][1]})")
            column["whole"] = (numbers, line.lineno)
        else:
            if len(numbers) != 1:
                raise line.error(f"P({var}={states[target]} ...) takes one probability; got {len(numbers)}")
            if target in column["entries"]:
                raise line.error(f"this entry is given twice (first on line {column['entries'][target][1]})")
            column["entries"][target] = (numbers[0], line.lineno)

    spec: Dict[str, Dict[str, Any]] = {}
    for var, (states, decl_line) in declared.items():
        if var not in columns:
            raise ValueError(f"line {decl_line}: no probabilities for {var!r}")
        order, first_line = parents[var]
        combos = list(itertools.product(*[range(len(declared[p][0])) for p in order]))
        missing = [tuple(declared[p][0][i] for p, i in zip(order, combo)) for combo in combos
                   if combo not in columns[var]]
        if missing:
            raise ValueError(f"line {first_line}: {var!r} is missing parent states {missing[:5]}"
                             + (f" and {len(missing) - 5} more" if len(missing) > 5 else ""))
        values, counts = [], []
        for combo in combos:
            column = columns[var][combo]
            label = f"P({var}" + (" | " + ", ".join(f"{p}={declared[p][0][i]}" for p, i in zip(order, combo))
                                  if order else "") + ")"
            entry_lines = [ln for _, ln in column["entries"].values()]
            if column["whole"] is not None:
                if column["entries"]:
                    where = _lines_text([column["whole"][1], *entry_lines])
                    raise ValueError(f"{where}: {label} is given entry by entry and as a whole column; not both")
                probs, where = column["whole"][0], _lines_text([column["whole"][1]])
            else:
                where = _lines_text(entry_lines)
                left_out = [i for i in range(len(states)) if i not in column["entries"]]
                if len(left_out) > 1:
                    raise ValueError(f"{where}: {label} may leave out at most one state; "
                                     f"missing {[states[i] for i in left_out]}")
                probs = [column["entries"][i][0] if i in column["entries"] else None for i in range(len(states))]
                if left_out:
                    rest = 1.0 - sum(p for p in probs if p is not None)
                    if rest < -1e-9:
                        raise ValueError(f"{where}: {label} adds up to more than 1")
                    probs[left_out[0]] = max(rest, 0.0)
            total = sum(probs)
            if not np.isclose(total, 1, atol=0.01, rtol=1e-5):
                raise ValueError(f"{where}: {label} sums to {total:.4g}, not 1")
            values.append(probs)
            given = {n for n, _ in column["cases"]}
            if len(given) > 1:
                raise ValueError(f"{_lines_text([ln for _, ln in column['cases']])}: {label} is given different "
                                 f"numbers of cases {sorted(given)}")
            counts.append(given.pop() if given else None)
        spec[var] = {"states": states, "parents": order, "values": np.array(values).T.tolist()}
        if any(n is not None for n in counts):
            spec[var]["cases"] = counts
    return spec
