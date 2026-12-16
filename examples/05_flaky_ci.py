"""Is my CI flaky, or is my code broken?

A small diagnostic network. The numbers are illustrative, not measured:
replace them with your own, or learn them from your CI history with fit().
"""
import itertools

from bayesq import BayesNet


def noisy_or(leak, strengths):
    """P(effect | causes) when each present cause triggers the effect on its own."""
    table = {}
    for present in itertools.product(['no', 'yes'], repeat=len(strengths)):
        p_not = 1 - leak
        for state, strength in zip(present, strengths):
            if state == 'yes':
                p_not *= 1 - strength
        table[present] = {'yes': 1 - p_not}
    return table


YES_NO = ['no', 'yes']

net = BayesNet({
    # Causes
    'CodeBroken': {'states': YES_NO, 'cpt': {'yes': 0.20}},
    'FlakyTest': {'states': YES_NO, 'cpt': {'yes': 0.15}},
    'RunnerUnhealthy': {'states': YES_NO, 'cpt': {'yes': 0.05}},
    # What you can see
    'TestFailed': {'states': YES_NO, 'parents': ['CodeBroken', 'FlakyTest', 'RunnerUnhealthy'],
                   'cpt': noisy_or(0.01, [0.95, 0.30, 0.60])},
    'PassesOnRetry': {'states': YES_NO, 'parents': ['CodeBroken', 'FlakyTest'],
                      'cpt': {('no', 'no'): {'yes': 0.95}, ('no', 'yes'): {'yes': 0.70},
                              ('yes', 'no'): {'yes': 0.03}, ('yes', 'yes'): {'yes': 0.10}}},
    'FailsLocally': {'states': YES_NO, 'parents': 'CodeBroken',
                     'cpt': {'no': {'yes': 0.03}, 'yes': {'yes': 0.85}}},
    'OtherJobsFailing': {'states': YES_NO, 'parents': 'RunnerUnhealthy',
                         'cpt': {'no': {'yes': 0.05}, 'yes': {'yes': 0.70}}},
    'FlakedBefore': {'states': YES_NO, 'parents': 'FlakyTest',
                     'cpt': {'no': {'yes': 0.05}, 'yes': {'yes': 0.60}}},
    'DiffTouchesCode': {'states': YES_NO, 'parents': 'CodeBroken',
                        'cpt': {'no': {'yes': 0.40}, 'yes': {'yes': 0.90}}},
})

if __name__ == "__main__":
    seen = {'TestFailed': 'yes'}
    print(f"The test failed. P(code broken) = {net.P('CodeBroken=yes | TestFailed=yes'):.0%}\n")

    print("What to check next, by information gained about CodeBroken (bits):")
    for variable, bits in net.rank_observations('CodeBroken', seen, candidates=[
            'PassesOnRetry', 'FailsLocally', 'OtherJobsFailing', 'FlakedBefore', 'DiffTouchesCode']):
        print(f"  {variable:<18} {bits:.3f}")

    seen.update({'PassesOnRetry': 'yes', 'FlakedBefore': 'yes'})
    print(f"\nIt passes on retry and has flaked before. Most likely: "
          f"{net.predict(['CodeBroken', 'FlakyTest', 'RunnerUnhealthy'], seen)}\n")
    print(net.explain('CodeBroken=yes', seen))
    print()
    print(net.explain('FlakyTest=yes', seen))
