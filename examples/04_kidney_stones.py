from bayesq import BayesNet

if __name__ == "__main__":
    # Simpson's paradox (kidney-stone data, Charig et al. 1986). Large stones
    # are harder to treat, and doctors gave them treatment A more often.
    net = BayesNet({
        'Size': {'states': ['small', 'large'], 'cpt': [357 / 700, 343 / 700]},
        'Treatment': {'states': ['A', 'B'], 'parents': 'Size',
                      'cpt': {'small': {'A': 87 / 357}, 'large': {'A': 263 / 343}}},
        'Recovered': {'states': ['no', 'yes'], 'parents': ['Treatment', 'Size'],
                      'cpt': {('A', 'small'): {'yes': 81 / 87}, ('A', 'large'): {'yes': 192 / 263},
                              ('B', 'small'): {'yes': 234 / 270}, ('B', 'large'): {'yes': 55 / 80}}},
    })

    # Seeing: among patients who got B, more recovered...
    print("seeing A:", net.P("Recovered=yes | Treatment=A"))      # 0.780
    print("seeing B:", net.P("Recovered=yes | Treatment=B"))      # 0.826
    # ...doing: but giving everyone A beats giving everyone B.
    print("doing A: ", net.P("Recovered=yes | do(Treatment=A)"))  # 0.833
    print("doing B: ", net.P("Recovered=yes | do(Treatment=B)"))  # 0.779
