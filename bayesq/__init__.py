"""bayesq: Bayesian networks you can read, query and explain.

    net = BayesNet({...})                              # a network with its CPTs
    net = BayesNet({'Rain': [], 'Wet': 'Rain'}).fit(rows)   # or learn them from data

    net.P("Rain=yes | Wet=wet")                        # a probability
    net.predict('Rain', {'Wet': 'wet'})                # the most likely state
    net.predict_proba('Rain', {'Wet': 'wet'})          # the whole distribution
    net.predict_proba('Wet', do={'Sprinkler': 'on'})   # the effect of an intervention
    net.explain('Rain=yes', {'Wet': 'wet'})            # why the belief moved
    net.rank_observations('Rain', {'Wet': 'wet'})      # what to observe next
    net.sensitivity("Rain=yes | Wet=wet")              # which CPT numbers matter

What each operation computes is defined in SEMANTICS.md. The engine is exact
variable elimination over numpy arrays.
"""
from ._cli import main
from ._dynamic import DynamicBayesNet
from ._network import BayesNet
from ._results import Decision, Diff, Distribution, Explanation, ImpossibleEvidence

__version__ = "0.3.0"   # kept equal to pyproject.toml by tests/test_version.py

__all__ = ["BayesNet", "Decision", "Diff", "Distribution", "DynamicBayesNet", "Explanation", "ImpossibleEvidence"]
