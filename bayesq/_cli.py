"""The bayesq command: diff, query, explain (SEMANTICS.md §13) and mcp (§18)."""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ._network import BayesNet
from ._results import Distribution


def _read_network(path: str) -> BayesNet:
    return BayesNet.read_bif(path) if path.lower().endswith(".bif") else BayesNet.read_bn(path)


def main(argv: Sequence[str] | None = None) -> int:
    """The `bayesq` command: diff, query, explain (SEMANTICS.md §13) and mcp (§18)."""
    parser = argparse.ArgumentParser(prog="bayesq", description="Tools for Bayesian networks.")
    commands = parser.add_subparsers(dest="command", required=True)
    diff = commands.add_parser("diff", help="show what changed between two versions of a network")
    diff.add_argument("old", help="a .bn or .bif file")
    diff.add_argument("new", help="a .bn or .bif file")
    diff.add_argument("-q", "--query", action="append", dest="queries", metavar="QUERY",
                      help='a query to compare, like "Rain=yes | GrassWet=wet" (repeatable); '
                           "default: every P(X=x)")
    diff.add_argument("--threshold", type=float, default=0.01,
                      help="list conclusions that moved by more than this (default 0.01)")
    query = commands.add_parser("query", help='answer a query, like "Rain=yes | GrassWet=wet"')
    query.add_argument("file", help="a .bn or .bif file")
    query.add_argument("query", help='a query in Bayes notation; do(...) allowed')
    explain = commands.add_parser("explain", help="show how much each piece of evidence moved a belief")
    explain.add_argument("file", help="a .bn or .bif file")
    explain.add_argument("query", help='a target state and its evidence, like "Rain=yes | GrassWet=wet"')
    explain.add_argument("--samples", type=int, default=None,
                         help="estimate from this many sampled orders (default: exact up to 12 items)")
    explain.add_argument("--seed", type=int, default=0, help="seed for sampling (default 0)")
    mcp = commands.add_parser("mcp", help="serve networks to AI agents over the Model Context Protocol (stdio)")
    mcp.add_argument("paths", nargs="*", help=".bn or .bif files, or directories of them")
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from ._mcp import Server, load_models
        try:
            models = load_models(args.paths)
        except ValueError as error:
            print(f"bayesq: {error}", file=sys.stderr)
            return 2
        Server(models).serve()
        return 0
    try:
        if args.command == "diff":
            result = _read_network(args.old).diff(_read_network(args.new), args.queries, args.threshold)
            print(result)
            return 1 if result else 0
        net = _read_network(args.file)
        if args.command == "query":
            answer = net.P(args.query)
            if isinstance(answer, Distribution):
                print(answer)
            else:
                text = args.query.strip()
                shown = f"{text if text.startswith('P(') else f'P({text})'} = {answer:.4f}"
                if net.cases:
                    low, high = net.interval(args.query)
                    shown += f" (90% credible interval {low:.4f} to {high:.4f})"
                print(shown)
            return 0
        targets, assignment, evidence, do = net._parse(args.query)
        if len(targets) != 1 or not assignment:
            raise ValueError(f'explain needs one target state and its evidence, like "Rain=yes | GrassWet=wet"; '
                             f"got {args.query!r}")
        target = f"{targets[0]}={assignment[targets[0]]}"
        print(net.explain(target, evidence, do or None, samples=args.samples, seed=args.seed))
        return 0
    except (ValueError, OSError) as error:
        print(f"bayesq: {error}", file=sys.stderr)
        return 2
