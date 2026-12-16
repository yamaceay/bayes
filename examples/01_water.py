from bayesq import BayesNet

if __name__ == "__main__":
    net = BayesNet({
        'Rain': {'states': ['no', 'yes'], 'cpt': {'yes': 0.2}},
        'Sprinkler': {'states': ['off', 'on'], 'parents': 'Rain',
                      'cpt': {'no': {'on': 0.4}, 'yes': {'on': 0.01}}},
        'GrassWet': {'states': ['dry', 'wet'], 'parents': ['Rain', 'Sprinkler'],
                     'cpt': {('no', 'off'): {'wet': 0.0}, ('no', 'on'): {'wet': 0.9},
                             ('yes', 'off'): {'wet': 0.8}, ('yes', 'on'): {'wet': 0.99}}},
    })

    print(net.P("Rain=yes | GrassWet=wet"))                    # 0.358
    print(net.P("Rain=yes | GrassWet=wet, Sprinkler=on"))      # 0.007: explained away
    print(net.predict_proba('Rain', {'GrassWet': 'wet'}))
    print(net.explain('Rain=yes', {'GrassWet': 'wet', 'Sprinkler': 'on'}))
