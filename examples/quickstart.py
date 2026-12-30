"""Quick start: the two model-free baselines, the menu-first simulated user, and the prompts.

Run from the repository root:  python examples/quickstart.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from menu_first import AnswerRates, MenuFirstUser, first_option_rule, prompts, scoring  # noqa: E402

rates = AnswerRates()

# 1. The two baselines that need no model.
b = rates.rates("developers", 3, True)               # three options, one of them marked as recommended
print("Fixed rates, developers, three options, one marked:")
print("   options %s, typed %.2f, nothing %.2f" % (np.round(b[:3], 2), b[3], b[4]))
print("   first-option rule clicks option number", first_option_rule(3) + 1)
print("   people stay on the menu in %.0f%% of such questions" % (100 * rates.stay_rate("developers", 3, True)))

# 2. A simulated user that decides about the menu first. The language model only supplies the second decision.
user = MenuFirstUser("general_users", seed=0)
call = [{"n_options": 3, "marked": False}, {"n_options": 4, "marked": False}]      # two questions asked together
model_answers = [0, [0.50, 0.25, 0.15, 0.10]]         # the model clicked option 1; for the second it gave probabilities
print("\nTen simulated answers to a call with two questions (general users):")
for _ in range(10):
    print("   ", [(a["outcome"], a["option"] if a["option"] is not None else a["typed_kind"]) for a in user.answer_call(call, model_answers)])

# 3. The same step as a forecast for one question (Equation 4 of the paper).
b = rates.rates("general_users", 4, False)
q = scoring.menu_first_forecast([0.50, 0.25, 0.15, 0.10], b)
print("\nMenu-first forecast for the second question:", np.round(q, 3), "(options, typed, nothing)")

# 4. The prompt and the case that a model would see, and the reading of its reply. The texts are placeholders.
context = prompts.excerpt("<first message of the person>",
                          [("person", "<first message of the person>"), ("agent", "<earlier message of the agent>")],
                          "<text of the agent before the question>")
case = prompts.render_case(context, [{"question": "<question>", "options": [
    {"label": "<first option> (Recommended)", "description": "<its description>"},
    {"label": "<second option>", "description": "<its description>"}]}])
print("\nSystem prompt (first 120 characters):", prompts.system_prompt("probabilities")[:120], "...")
print("\nCase:\n" + case)
reply = '{"answers":[{"q":1,"options":[55,20],"typed":20,"none":5}]}'
print("\nA reply", reply, "is read as", np.round(prompts.parse_probabilities(reply, [2])[0], 3))
