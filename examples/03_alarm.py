from bayesq import BayesNet

if __name__ == "__main__":
    # Burglary and Earthquake set off the Alarm; the Radio reports earthquakes.
    net = BayesNet({
        'B': {'values': [[0.99], [0.01]]},
        'E': {'values': [[0.999999], [0.000001]]},
        'R': {'parents': 'E', 'values': [[1, 0], [0, 1]]},
        'A': {'parents': ['B', 'E'], 'values': [[0.999, 0.59, 0.05, 0.02], [0.001, 0.41, 0.95, 0.98]]},
    })

    print(net.P("A"))           # before any news
    print(net.P("A | R=1"))     # after the radio reports an earthquake
