from bayesq import BayesNet

if __name__ == "__main__":
    # Cloudy -> Sprinkler, Cloudy -> Rain, (Sprinkler, Rain) -> WetGrass
    net = BayesNet({
        'C': {'values': [[0.5], [0.5]]},
        'S': {'parents': 'C', 'values': [[0.5, 0.9], [0.5, 0.1]]},
        'R': {'parents': 'C', 'values': [[0.8, 0.2], [0.2, 0.8]]},
        'W': {'parents': ['S', 'R'], 'values': [[1.0, 0.1, 0.1, 0.01], [0.0, 0.9, 0.9, 0.99]]},
    })

    print(net.P("S, C | W=1"))        # joint distribution of S and C
    print(net.P("S | W=1, R=1"))      # rain explains the wet grass away
