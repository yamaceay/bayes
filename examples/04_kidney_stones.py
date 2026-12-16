from bayesq import BayesModel

if __name__ == "__main__":
    # Simpson's paradox (kidney-stone data, Charig et al. 1986).
    # Z: stone size (0 small, 1 large), T: treatment (0 A, 1 B), R: recovered.
    # Large stones are harder to treat and doctors gave them treatment A more often.
    model = BayesModel.given([
        {'variable': 'Z', 'values': [[357/700], [343/700]]},
        {'variable': 'T', 'values': [[87/357, 263/343], [270/357, 80/343]], 'evidences': ['Z']},
        {'variable': 'R', 'values': [[6/87, 71/263, 36/270, 25/80],
                                     [81/87, 192/263, 234/270, 55/80]], 'evidences': ['T', 'Z']},
    ])

    # Seeing: among patients who got B, more recovered...
    print(model.when('R', {'T': 0}).then())
    print(model.when('R', {'T': 1}).then())

    # ...doing: but giving everyone A beats giving everyone B.
    print(model.when('R').do({'T': 0}).then())
    print(model.when('R').do({'T': 1}).then())

    # Stone size confounds treatment and recovery; given it, they are not separated.
    print('T and R d-separated given Z:', model.d_separated('T', 'R', given='Z'))
