import pathlib

from bayesq import BayesNet

HERE = pathlib.Path(__file__).parent

if __name__ == "__main__":
    # Read a network written as plain text.
    net = BayesNet.read_bn(HERE / "sprinkler.bn")
    print(net.P("Rain=yes | GrassWet=wet"))

    # Learn a network from data and save it as text.
    rows = [{'Rain': 'no', 'GrassWet': 'dry'}, {'Rain': 'yes', 'GrassWet': 'wet'},
            {'Rain': 'no', 'GrassWet': 'wet'}, {'Rain': 'no', 'GrassWet': 'dry'}]
    learned = BayesNet({'Rain': [], 'GrassWet': 'Rain'}).fit(rows, pseudo_count=1)
    print(learned.to_bn())
