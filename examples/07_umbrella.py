"""Time series: the umbrella world (Russell & Norvig). Is it raining
outside, judging only by whether the director brings an umbrella?"""
from bayesq import DynamicBayesNet

dbn = DynamicBayesNet(
    transition={
        'Rain': {'states': ['no', 'yes'], 'parents': 'Rain[t-1]',
                 'cpt': {'no': {'yes': 0.3}, 'yes': {'yes': 0.7}}},
        'Umbrella': {'states': ['no', 'yes'], 'parents': 'Rain',
                     'cpt': {'no': {'yes': 0.2}, 'yes': {'yes': 0.9}}},
    },
    initial={'Rain': {'cpt': {'yes': 0.5}}},
)

if __name__ == "__main__":
    days = [{'Umbrella': 'yes'}, {'Umbrella': 'yes'}, {'Umbrella': 'no'}, {'Umbrella': 'yes'}, {'Umbrella': 'yes'}]
    filtered = dbn.filter('Rain', days)
    smoothed = dbn.smooth('Rain', days)
    print("day  umbrella  P(rain) then  P(rain) in hindsight")
    for t, (seen, f, s) in enumerate(zip(days, filtered, smoothed)):
        print(f"{t:>3}  {seen['Umbrella']:>8}  {f['yes']:>12.3f}  {s['yes']:>20.3f}")
    print("most likely weather:", dbn.most_likely('Rain', days))
    print("next three days:", [round(d['yes'], 3) for d in dbn.forecast('Rain', days, 3)])
