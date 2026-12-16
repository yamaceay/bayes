"""The playground's bridge to bayesq. Runs in the browser under Pyodide and,
for the tests, in ordinary Python.

The page refers to states by index (a state may be an int or a str), sends
arguments as JSON and gets JSON back: either a result or {"error": message}.
"""
import ast
import contextlib
import io
import json
import traceback

from bayesq import BayesNet

TOP_PARAMETERS = 12

_net = None


def _reply(fn):
    def wrapper(*args):
        try:
            return json.dumps({"ok": fn(*[json.loads(a) for a in args])})
        except (ValueError, TypeError, KeyError) as error:
            return json.dumps({"error": str(error)})
    wrapper.__name__ = fn.__name__
    return wrapper


def _describe(net):
    return {
        "variables": net.variables,
        "states": {v: [str(s) for s in net.states[v]] for v in net.variables},
        "parents": net.parents,
    }


def _assignment(indices):
    """{variable: state index} from the page -> {variable: state}."""
    out = {}
    for var, i in indices.items():
        states = _net.states.get(var) if var in _net.parents else None
        if states is None or not 0 <= i < len(states):
            raise ValueError(f"unknown variable or state: {var} #{i}")
        out[var] = states[i]
    return out


def _text(target, state, evidence, do):
    """A probability string for P(target=state | do(...), evidence)."""
    conds = ([f"do({', '.join(f'{k}={v}' for k, v in do.items())})"] if do else [])
    conds += [f"{k}={v}" for k, v in evidence.items()]
    return f"{target}={state}" + (" | " + ", ".join(conds) if conds else "")


@_reply
def load(text):
    """Read .bn text and make it the current network."""
    global _net
    _net = BayesNet.parse_bn(text)
    return _describe(_net)


@_reply
def bif_to_bn(text):
    """BIF text -> .bn text, for the editor."""
    return BayesNet.parse_bif(text).to_bn()


@_reply
def beliefs(evidence, do):
    """Every variable's distribution given the evidence and interventions.
    Observed and intervened variables are certain."""
    ev, dv = _assignment(evidence), _assignment(do)
    if ev:  # even when every variable is fixed, impossible evidence is an error
        first, rest = next(iter(ev)), {k: x for k, x in ev.items() if k != list(ev)[0]}
        if _net.predict_proba(first, rest, do=dv or None)[ev[first]] == 0:
            raise ValueError("the evidence is impossible in this network (probability 0)")
    out = {}
    for v in _net.variables:
        if v in ev or v in dv:
            fixed = (evidence if v in ev else do)[v]
            out[v] = [1.0 if i == fixed else 0.0 for i in range(len(_net.states[v]))]
        else:
            out[v] = [float(p) for p in _net.predict_proba(v, ev, do=dv or None).values]
    return out


@_reply
def explain(target, state, evidence, do):
    ev, dv = _assignment(evidence), _assignment(do)
    result = _net.explain(f"{target}={_net.states[target][state]}", ev, do=dv or None)
    return {
        "prior": result.prior,
        "posterior": result.posterior,
        "unit": result.unit,
        "total": result.total,
        "sampled": result.stderr is not None,
        "contributions": [[f"{k}={ev[k]}", v] for k, v in result.contributions.items()],
    }


@_reply
def rank(target, evidence, do):
    ev, dv = _assignment(evidence), _assignment(do)
    return [[v, bits] for v, bits in _net.rank_observations(target, ev, do=dv or None)]


@_reply
def sensitivity(target, state, evidence, do):
    ev, dv = _assignment(evidence), _assignment(do)
    text = _text(target, _net.states[target][state], ev, dv)
    return [[name, value] for name, value in _net.sensitivity(text)[:TOP_PARAMETERS]]


@_reply
def active_path(x, y, given):
    return _net.active_path(x, y, given=given)


@_reply
def ask(text):
    """P("...") as a number, or a distribution as [[label, p], ...]."""
    result = _net.P(text)
    if isinstance(result, float):
        return result
    return [[", ".join(str(s) for s in (key if isinstance(key, tuple) else (key,))), p]
            for key, p in result.to_dict().items()]


def run(code):
    """Run Python with `net` and `BayesNet` defined; returns the printed
    output, and the value of a final expression, like a notebook cell."""
    namespace = {"net": _net, "BayesNet": BayesNet}
    out = io.StringIO()
    try:
        tree = ast.parse(code)
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        with contextlib.redirect_stdout(out):
            exec(compile(tree, "<playground>", "exec"), namespace)
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<playground>", "eval"), namespace)
                if value is not None:
                    print(repr(value) if not isinstance(value, str) else value)
    except Exception:
        lines = traceback.format_exc().splitlines()
        # Drop the frames of this function; keep the user's.
        start = next((i for i, l in enumerate(lines) if '"<playground>"' in l), 1)
        out.write("Traceback (most recent call last):\n" + "\n".join(lines[start:]) + "\n")
    return out.getvalue()
