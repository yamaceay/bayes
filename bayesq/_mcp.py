"""The MCP server: networks as tools for AI agents, over JSON-RPC 2.0 on
stdin/stdout (SEMANTICS.md §18). No dependency beyond the standard library."""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from typing import Any, Callable, Dict, List, TextIO, Tuple

from ._network import BayesNet
from ._results import Distribution

PROTOCOL_VERSIONS = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]

_MODEL = {"type": "string", "description": "the model's name, from list_models"}
_QUERY = {"type": "string", "description": 'Bayes notation, like "Rain=yes | GrassWet=wet" or '
                                           '"Recovered | do(Treatment=A)"'}


def _schema(required: List[str], **properties: Any) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


TOOLS: List[Dict[str, Any]] = [
    {"name": "list_models", "description": "The Bayesian networks this server holds.",
     "inputSchema": _schema([])},
    {"name": "describe_model",
     "description": "A network's variables, their states and parents, and the whole network as .bn text.",
     "inputSchema": _schema(["model"], model=_MODEL)},
    {"name": "define_model",
     "description": "Add a network written in the .bn text format (lines like 'Rain: no, yes' and "
                    "'P(Rain=yes) = 0.2'), kept while the server runs.",
     "inputSchema": _schema(["name", "bn"], name={"type": "string"}, bn={"type": "string"},
                            replace={"type": "boolean", "description": "overwrite a model with this name"})},
    {"name": "query",
     "description": "A probability or a distribution: P(targets | evidence, do(interventions)). Exact.",
     "inputSchema": _schema(["model", "query"], model=_MODEL, query=_QUERY)},
    {"name": "explain",
     "description": "How much each piece of evidence moved the belief in one target state "
                    "(Shapley values in bits of log-odds). Query: 'T=t | evidence'.",
     "inputSchema": _schema(["model", "query"], model=_MODEL, query=_QUERY)},
    {"name": "what_to_check",
     "description": "Which unobserved variable would tell the most about a target (expected information "
                    "gain in bits). Query: 'T | evidence'.",
     "inputSchema": _schema(["model", "query"], model=_MODEL, query=_QUERY,
                            candidates={"type": "array", "items": {"type": "string"},
                                        "description": "only rank these variables"})},
    {"name": "sensitivity",
     "description": "Which CPT numbers the answer to a point query depends on most.",
     "inputSchema": _schema(["model", "query"], model=_MODEL, query=_QUERY,
                            top={"type": "integer", "description": "how many (default 10)"})},
    {"name": "connected",
     "description": "Whether information can flow between x and y given some observed variables "
                    "(d-separation), and the route it takes.",
     "inputSchema": _schema(["model", "x", "y"], model=_MODEL, x={"type": "string"}, y={"type": "string"},
                            given={"type": "array", "items": {"type": "string"}})},
    {"name": "identifiable",
     "description": "Whether data without the hidden variables could answer a do() question.",
     "inputSchema": _schema(["model", "query"], model=_MODEL, query=_QUERY,
                            hidden={"type": "array", "items": {"type": "string"},
                                    "description": "variables never observed"})},
    {"name": "decide",
     "description": "The action with the highest expected utility, and which observations are worth making "
                    "first. utility: {variable: {state: number}}.",
     "inputSchema": _schema(["model", "decision", "utility"], model=_MODEL,
                            decision={"type": "string", "description": "the variable whose states are the actions"},
                            utility={"type": "object"},
                            given={"type": "string", "description": "what is known, like 'Size=large'"})},
]
_TOOLS = {t["name"]: t for t in TOOLS}
_TYPES = {"string": str, "boolean": bool, "integer": int, "array": list, "object": dict}


class _ProtocolError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _check_arguments(tool: Dict[str, Any], arguments: Any) -> None:
    schema = tool["inputSchema"]
    if not isinstance(arguments, dict):
        raise _ProtocolError(-32602, "arguments must be an object")
    for name in schema["required"]:
        if name not in arguments:
            raise _ProtocolError(-32602, f"{tool['name']} needs {name!r}")
    for name, value in arguments.items():
        spec = schema["properties"].get(name)
        if spec is None:
            raise _ProtocolError(-32602, f"{tool['name']} has no argument {name!r}")
        kind = _TYPES[spec["type"]]
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise _ProtocolError(-32602, f"{name!r} must be a {spec['type']}")
        if spec["type"] == "array" and not all(isinstance(x, str) for x in value):
            raise _ProtocolError(-32602, f"{name!r} must be a list of strings")


def _number(x: Any) -> float:
    return float(x)


class Server:
    def __init__(self, models: Dict[str, Tuple[BayesNet, str]]):
        self.models = dict(models)

    # Tools

    def _net(self, name: str) -> BayesNet:
        if name not in self.models:
            raise ValueError(f"unknown model {name!r}; the models are {sorted(self.models)}")
        return self.models[name][0]

    def _describe(self, name: str) -> Dict[str, Any]:
        net = self._net(name)
        out: Dict[str, Any] = {
            "name": name,
            "variables": [{"name": v, "states": net.states[v], "parents": net.parents[v]} for v in net.variables],
            "bn": net.to_bn(),
        }
        for key in ("hidden", "experiments", "cases"):
            if getattr(net, key):
                out[key] = getattr(net, key)
        return out

    def list_models(self) -> List[Dict[str, Any]]:
        return [{"name": n, "variables": len(net.variables), "source": source}
                for n, (net, source) in sorted(self.models.items())]

    def describe_model(self, model: str) -> Dict[str, Any]:
        return self._describe(model)

    def define_model(self, name: str, bn: str, replace: bool = False) -> Dict[str, Any]:
        if name in self.models and not replace:
            raise ValueError(f"a model named {name!r} exists; pass replace: true to overwrite it")
        self.models[name] = (BayesNet.parse_bn(bn), "defined")
        return self._describe(name)

    def query(self, model: str, query: str) -> Dict[str, Any]:
        net = self._net(model)
        answer = net.P(query)
        out: Dict[str, Any] = {"query": query}
        if isinstance(answer, Distribution):
            out["answer"] = {", ".join(map(str, k)) if isinstance(k, tuple) else str(k): _number(p)
                             for k, p in answer.to_dict().items()}
        else:
            out["answer"] = _number(answer)
            if net.cases:
                out["interval"] = list(net.interval(query))
        return out

    def explain(self, model: str, query: str) -> Dict[str, Any]:
        net = self._net(model)
        targets, assignment, evidence, do = net._parse(query)
        if len(targets) != 1 or not assignment:
            raise ValueError(f"explain needs one target state and its evidence, like 'Rain=yes | GrassWet=wet'; "
                             f"got {query!r}")
        e = net.explain(f"{targets[0]}={assignment[targets[0]]}", evidence, do or None)
        out = {"prior": e.prior, "posterior": e.posterior, "unit": e.unit, "total": e.total,
               "contributions": dict(e.contributions), "text": str(e)}
        if e.stderr is not None:
            out["stderr"] = dict(e.stderr)
        return out

    def what_to_check(self, model: str, query: str, candidates: List[str] | None = None) -> List[Dict[str, Any]]:
        net = self._net(model)
        targets, assignment, evidence, do = net._parse(query)
        if len(targets) != 1 or assignment:
            raise ValueError(f"what_to_check needs one target variable without a state, like "
                             f"'Rain | GrassWet=wet'; got {query!r}")
        ranked = net.rank_observations(targets[0], evidence, do or None, candidates)
        return [{"variable": v, "bits": bits} for v, bits in ranked]

    def sensitivity(self, model: str, query: str, top: int = 10) -> List[Dict[str, Any]]:
        if top < 1:
            raise ValueError(f"top must be at least 1; got {top}")
        return [{"parameter": p, "sensitivity": s} for p, s in self._net(model).sensitivity(query)[:top]]

    def connected(self, model: str, x: str, y: str, given: List[str] | None = None) -> Dict[str, Any]:
        path = self._net(model).active_path(x, y, given or [])
        return {"d_separated": path is None, "path": path}

    def identifiable(self, model: str, query: str, hidden: List[str] | None = None) -> Dict[str, Any]:
        net = self._net(model)
        hidden = net.hidden if hidden is None else hidden
        return {"identifiable": net.identifiable(query, hidden=hidden), "hidden": list(hidden)}

    def decide(self, model: str, decision: str, utility: Dict[str, Any], given: str = "") -> Dict[str, Any]:
        net = self._net(model)
        _, _, evidence, do = net._parse(f"{decision} | {given}" if given.strip() else decision)
        if do:
            raise ValueError("decide takes what is known (evidence), not do(...)")
        table: Dict[str, Dict[Any, float]] = {}
        for var, values in utility.items():
            if not isinstance(values, dict):
                raise ValueError(f"utility[{var!r}] must map states to numbers")
            states = net.states.get(var)
            if states is None and var not in net.variables:
                raise ValueError(f"unknown variable {var!r} in utility")
            parsed = {}
            for state, value in values.items():
                match = [s for s in (states or []) if str(s) == state]
                if not match:
                    raise ValueError(f"{state!r} is not a state of {var!r}; the states are {states}")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"utility[{var!r}][{state!r}] must be a number")
                parsed[match[0]] = value
            table[var] = parsed
        result = net.decide(decision, table, evidence)
        worth = net.value_of_information(decision, table, evidence)
        return {"best": result.best, "expected": {str(a): _number(u) for a, u in result.expected.items()},
                "worth_observing": [{"variable": v, "value": _number(x)} for v, x in worth]}

    # Protocol

    def handle(self, message: Any) -> Dict[str, Any] | None:
        """One JSON-RPC message in, its answer out (None for a notification)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return _error(message.get("id") if isinstance(message, dict) else None, -32600, "not a JSON-RPC 2.0 request")
        if "id" not in message:
            return None
        rid, method, params = message["id"], message["method"], message.get("params") or {}
        try:
            return {"jsonrpc": "2.0", "id": rid, "result": self._dispatch(method, params)}
        except _ProtocolError as e:
            return _error(rid, e.code, str(e))

    def _dispatch(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if method == "initialize":
            asked = params.get("protocolVersion")
            from . import __version__
            return {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[-1],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "bayesq", "version": __version__}}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            name = params.get("name")
            if name not in _TOOLS:
                raise _ProtocolError(-32602, f"unknown tool {name!r}")
            arguments = params.get("arguments") or {}
            _check_arguments(_TOOLS[name], arguments)
            tool: Callable[..., Any] = getattr(self, name)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    value = tool(**arguments)
            except (ValueError, TypeError, KeyError) as e:
                return {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
            return {"content": [{"type": "text", "text": json.dumps(value, indent=2)}],
                    "structuredContent": value if isinstance(value, dict) else {"result": value},
                    "isError": False}
        raise _ProtocolError(-32601, f"unknown method {method!r}")

    def serve(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for line in stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as e:
                answer: Dict[str, Any] | None = _error(None, -32700, f"not JSON: {e}")
            else:
                answer = self.handle(message)
            if answer is not None:
                stdout.write(json.dumps(answer) + "\n")
                stdout.flush()


def _error(rid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def load_models(paths: List[str]) -> Dict[str, Tuple[BayesNet, str]]:
    """The models named by the files and directories in `paths` (SEMANTICS.md §18)."""
    files: List[pathlib.Path] = []
    for p in map(pathlib.Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in (".bn", ".bif"))
        else:
            files.append(p)
    models: Dict[str, Tuple[BayesNet, str]] = {}
    for f in files:
        name = f.stem
        if name in models:
            raise ValueError(f"two models are named {name!r}: {models[name][1]} and {f}")
        try:
            net = BayesNet.read_bif(str(f)) if f.suffix.lower() == ".bif" else BayesNet.read_bn(str(f))
        except (ValueError, OSError) as e:
            raise ValueError(f"{f}: {e}") from None
        models[name] = (net, str(f))
    return models
