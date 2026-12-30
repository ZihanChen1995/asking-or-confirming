"""Score a simulated user against people, on synthetic answers.

The answers below are drawn by this script; they are not the data of the paper. "People" answer with the fixed
rates of general users. The "simulated user" behaves like the language models in the paper: it always clicks an
option, and among its clicks the first option is about as frequent as among people. The script then shows the
measures of the paper and what the menu-first step changes.

Run from the repository root:  python examples/score_a_simulator.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from menu_first import AnswerRates, scoring  # noqa: E402

rng = np.random.default_rng(7)
rates = AnswerRates()
N = 4000
n_options = rng.choice([2, 3, 4], size=N, p=[0.12, 0.42, 0.46])
baseline = [rates.rates("general_users", int(j), False) for j in n_options]

# People: drawn from the fixed rates. Simulated user: never leaves the menu; picks an option as people who stay do.
people = [int(rng.choice(j + 2, p=b)) for j, b in zip(n_options, baseline)]
sim = [int(rng.choice(j, p=b[:j] / b[:j].sum())) for j, b in zip(n_options, baseline)]

# 1. Where does the surplus of first options come from? (Equations 1 and 6)
s = scoring.split_surplus([1] * N, [int(x == 0) for x in sim],
                          [int(scoring.clicked(y, j)) for y, j in zip(people, n_options)], [int(y == 0) for y in people])
print("Surplus of first options: %.1f points = %.1f from staying on the menu + %.1f from the choice on it"
      % (100 * s["surplus"], 100 * s["staying"], 100 * s["choice"]))
print("   in the other order: %.1f + %.1f" % (100 * s["staying_other_order"], 100 * s["choice_other_order"]))

# 2. Single clicks against the first-option rule (Equation 2)
a, f, n = scoring.agreement(sim, people, n_options)
print("Same option as the person: %.1f%%; first-option rule: %.1f%%; skill %.2f (on %d clicked questions)"
      % (100 * a, 100 * f, scoring.first_option_skill(a, f), n))

# 3. Shares of the four outcomes, before and after the menu-first step (Equation 4)
real = scoring.four_shares([scoring.one_hot(y, j) for y, j in zip(people, n_options)], n_options)
one = scoring.four_shares([scoring.one_hot(x, j) for x, j in zip(sim, n_options)], n_options)
menu = scoring.four_shares([scoring.menu_first_answer(x, b) for x, b in zip(sim, baseline)], n_options)
print("Distance from the people's shares: one answer %.1f points; menu decision from fixed rates, then its answer %.1f points"
      % (100 * scoring.total_variation(one, real), 100 * scoring.total_variation(menu, real)))

# 4. A forecast scored against the fixed rates, in three parts (Equation 7)
# The forecast knows the options a little better than the rates (it shifts weight to the person's option when the
# person clicked) and gives leaving half of its real chance.
forecast = []
for y, j, b in zip(people, n_options, baseline):
    p = b[:j] / b[:j].sum()
    if scoring.clicked(y, j):
        p = 0.8 * p + 0.2 * np.eye(j)[y]
    stay = 1 - 0.5 * b[j:].sum()
    forecast.append(np.r_[stay * p, 0.5 * b[j:]])
parts = scoring.log_gain_parts(forecast, baseline, people, n_options)
print("Log gain of a forecast over the fixed rates: %.3f = leaving %.3f + typed or nothing %.3f + option %.3f"
      % tuple(parts[k].mean() for k in ("all", "leaving", "typed_or_nothing", "option")))
fixed = [scoring.menu_first_forecast(q[:j], b) for q, j, b in zip(forecast, n_options, baseline)]
print("   with the menu decision from the fixed rates the gain is %.3f, the option part alone"
      % scoring.log_gain_parts(fixed, baseline, people, n_options)["all"].mean())

# 5. Questions that are asked together (Equation 12)
m = [rates.stay_rate("general_users", 3, False), rates.stay_rate("general_users", 4, False)]
for w, name in ((0.0, "separate decisions"), (rates.shared_weight("general_users"), "partly shared, as people do"), (1.0, "one decision per call")):
    print("A call with two questions, %s: all clicked %.2f, none %.2f, mixed %.2f" % ((name,) + tuple(scoring.call_patterns(m, w))))
