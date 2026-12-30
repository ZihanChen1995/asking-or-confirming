"""Tests of the tables, the measures and the simulated user.

Run from the repository root:  python tests/test_menu_first.py   (or: python -m pytest tests)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from menu_first import AnswerRates, MenuFirstUser, prompts, scoring  # noqa: E402

R = AnswerRates()


def raises(fn, *args, error=ValueError, **kwargs):
    """True if the call raises the given error."""
    try:
        fn(*args, **kwargs)
    except error:
        return True
    return False


def pct(counts):
    return [int(round(100 * c / sum(counts))) for c in counts]


# ---------------------------------------------------------------- the tables against the paper
def test_table_3_of_the_paper():
    # (population, mark, options): questions, then per cent of 1st, 2nd, ..., typed, nothing
    table = {("developers", "first", 2): (1705, [75, 13, 12, 0]), ("developers", "first", 3): (2877, [65, 9, 6, 20, 0]),
             ("developers", "first", 4): (387, [65, 8, 5, 5, 18, 0]), ("developers", "none", 2): (1961, [63, 19, 17, 1]),
             ("developers", "none", 3): (3221, [46, 15, 12, 25, 0]), ("developers", "none", 4): (780, [35, 11, 11, 10, 32, 0]),
             ("general_users", "none", 2): (1182, [46, 22, 23, 9]), ("general_users", "none", 3): (4016, [34, 17, 16, 24, 8]),
             ("general_users", "none", 4): (4444, [24, 13, 10, 13, 31, 9])}
    for (pop, mark, n), (questions, shares) in table.items():
        c = R.counts(pop, n, mark)
        assert c.sum() == questions and pct(c) == shares, (pop, mark, n, c.sum(), pct(c))


def test_table_4_and_the_three_groups():
    import csv
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data")
    with open(os.path.join(here, "typed_answers.csv"), encoding="utf-8") as f:
        typed = {(r["population"], r["place"]): r for r in csv.DictReader(f)}
    expect = {("developers", "in_the_question"): (1493, [11, 36, 19, 25, 2, 6]), ("developers", "after_closing"): (773, [6, 14, 11, 41, 1, 27]),
              ("general_users", "in_the_question"): (952, [13, 34, 35, 5, 5, 8]), ("general_users", "after_closing"): (1850, [9, 10, 21, 8, 1, 50])}
    for k, (n, shares) in expect.items():
        c = [int(typed[k][x]) for x in ("listed", "amended", "new", "asks_back", "hands_over", "elsewhere")]
        assert int(typed[k]["n_texts"]) == n == sum(c) and pct(c) == shares, (k, c)
    with open(os.path.join(here, "three_groups.csv"), encoding="utf-8") as f:
        groups = {r["population"]: r for r in csv.DictReader(f)}
    for pop, n, shares in (("developers", 11026, [59, 31, 10]), ("general_users", 10263, [33, 46, 21])):
        c = [int(groups[pop][x]) for x in ("confirms", "redirects", "leaves_open")]
        assert int(groups[pop]["n_questions"]) == n == sum(c) and pct(c) == shares, (pop, c)
    assert sum(int(r["n_questions"]) for r in groups.values()) == 21289


def test_rates():
    b = R.rates("general_users", 3, False)
    assert len(b) == 5 and abs(b.sum() - 1) < 1e-12 and np.all(b > 0)
    assert np.allclose(R.counts("developers", 3, True), R.counts("developers", 3, "first") + R.counts("developers", 3, "later"))
    assert abs(R.stay_rate("developers", 2, False) - b_stay("developers", 2, False)) < 1e-12
    assert 0.5 < R.shared_weight("developers") < R.shared_weight("general_users") < 1
    k = R.typed_kinds("developers")
    assert abs(sum(k.values()) - 1) < 1e-12
    try:
        R.rates("developers", 9, False)
        raise AssertionError("a missing cell must raise")
    except KeyError:
        pass


def b_stay(pop, n, marked):
    c = R.counts(pop, n, marked) + 0.5
    return c[:n].sum() / c.sum()


# ---------------------------------------------------------------- the measures
def test_split_of_the_surplus():
    rng = np.random.default_rng(1)
    hc = rng.random(500) < 0.7; hf = hc & (rng.random(500) < 0.5); sc = rng.random(500) < 0.97; sf = sc & (rng.random(500) < 0.55)
    s = scoring.split_surplus(sc, sf, hc, hf)
    assert abs(s["surplus"] - (sf.mean() - hf.mean())) < 1e-12
    assert abs(s["staying"] + s["choice"] - s["surplus"]) < 1e-12
    assert abs(s["staying_other_order"] + s["choice_other_order"] - s["surplus"]) < 1e-12
    gap = (s["m_sim"] - s["m_people"]) * (s["f_sim"] - s["f_people"])
    assert abs(s["staying_other_order"] - s["staying"] - gap) < 1e-12


def test_skill_and_agreement():
    assert scoring.first_option_skill(1.0, 0.75) == 1 and scoring.first_option_skill(0.75, 0.75) == 0 and scoring.first_option_skill(0.5, 0.75) < 0
    a, f, n = scoring.agreement([0, 1, 3, 0], [0, 0, 1, 3], [3, 3, 3, 2])      # the last person gave no answer
    assert (a, f, n) == (1 / 3, 2 / 3, 3)


def test_agreement_favours_a_rule():
    rng = np.random.default_rng(2)
    for _ in range(200):                                   # Equation 8 on random distributions
        j = int(rng.integers(2, 6)); h = rng.dirichlet(np.ones(j)); r = rng.dirichlet(np.ones(j))
        assert h @ r <= h.max() + 1e-12 and (h ** 2).sum() <= h.max() + 1e-12
    assert abs(0.75 ** 2 + 0.25 ** 2 - 0.625) < 1e-12


def test_log_gain_parts_and_menu_first_forecast():
    rng = np.random.default_rng(3)
    n = [int(x) for x in rng.integers(2, 5, 300)]
    b = [rng.dirichlet(np.ones(j + 2) * 3) for j in n]; q = [rng.dirichlet(np.ones(j + 2) * 3) for j in n]
    y = [int(rng.choice(j + 2, p=x)) for j, x in zip(n, b)]
    p = scoring.log_gain_parts(q, b, y, n)
    assert np.allclose(p["leaving"] + p["typed_or_nothing"] + p["option"], p["all"])
    assert np.all(p["option"][[not scoring.clicked(v, j) for v, j in zip(y, n)]] == 0)
    m = [scoring.menu_first_forecast(x[:j], bb) for x, j, bb in zip(q, n, b)]
    assert all(abs(x.sum() - 1) < 1e-12 for x in m)
    pm = scoring.log_gain_parts(m, b, y, n)
    assert np.allclose(pm["leaving"], 0) and np.allclose(pm["typed_or_nothing"], 0) and np.allclose(pm["option"], p["option"]) and np.allclose(pm["all"], p["option"])
    a = scoring.menu_first_answer(1, b[0])
    assert abs(a[1] - b[0][:n[0]].sum()) < 1e-12 and np.allclose(a[n[0]:], b[0][n[0]:])
    assert np.allclose(scoring.menu_first_answer(None, b[0]), b[0])


def test_distances_and_errors():
    assert scoring.total_variation([1, 0, 0, 0], [0, 0, 0, 1]) == 1 and scoring.total_variation([.5, .5], [.5, .5]) == 0
    assert scoring.squared_error([1, 0, 0, 0], 0) == 0 and scoring.squared_error([1, 0, 0, 0], 3) == 2
    assert np.allclose(scoring.four_shares([[.5, .2, .1, .15, .05]], [3]), [.5, .3, .15, .05])
    assert np.allclose(scoring.clean_probabilities([50, 30, 20, 0, 0]), np.array([.5, .3, .2, .005, .005]) / 1.01)
    assert scoring.clean_probabilities([0, 0, 0, 0]) is None


def test_two_answers():
    rng = np.random.default_rng(4)
    n = [3] * 4000; q = rng.dirichlet(np.ones(5)); y = [int(v) for v in rng.integers(0, 5, 4000)]
    a = [int(rng.choice(5, p=q)) for _ in n]; b = [int(rng.choice(5, p=q)) for _ in n]
    r = scoring.two_answer_errors(a, b, y, n)
    assert abs(r["format"] - r["runs_differ"]) < 1e-12                       # Equation 11, exact in every sample
    truth = np.mean([((q - scoring.one_hot(v, 3)) ** 2).sum() for v in y])
    assert abs(r["distribution"] - truth) < 0.05                             # Equation 10, in expectation
    assert abs(r["one_answer"] - (truth + 1 - (q ** 2).sum())) < 0.05        # Equation 9


def test_shared_draw():
    m = [0.9, 0.6, 0.7]
    for w in (0, 0.3, 1):
        assert abs(scoring.call_patterns(m, w).sum() - 1) < 1e-12
    assert np.allclose(scoring.call_patterns(m, 1), [0.6, 0.1, 0.3])
    assert np.allclose(scoring.call_patterns(m, 0), [0.378, 0.012, 0.61])
    assert scoring.call_patterns(m, 0)[2] >= scoring.call_patterns(m, 1)[2]
    rng = np.random.default_rng(5); calls = [rng.uniform(0.4, 0.95, int(rng.integers(2, 5))) for _ in range(6000)]; w = 0.6; mixed = []
    for c in calls:
        on = (np.full(len(c), rng.random()) if rng.random() < w else rng.random(len(c))) < c
        mixed.append(int(on.any() and not on.all()))
    assert abs(scoring.fit_shared_weight(calls, mixed) - w) < 0.04           # Equation 13 recovers the weight
    try:
        scoring.fit_shared_weight([[1.0, 1.0]], [0])
        raise AssertionError("an unidentified weight must raise")
    except ValueError:
        pass


def test_correction():
    rng = np.random.default_rng(6)
    p = rng.dirichlet(np.ones(5))
    assert np.allclose(scoring.apply_correction(p, [1, 0, 0, 0]), p)
    q = scoring.apply_correction(p, [1, 0, 0.7, 0])
    assert q[3] > p[3] and abs(q.sum() - 1) < 1e-12
    n = [3] * 1500; f = [rng.dirichlet(np.ones(5) * 2) for _ in n]; y = [int(rng.choice(5, p=x)) for x in f]
    theta = scoring.fit_correction(f, y)                                     # forecasts that are right need no correction
    assert abs(theta[0] - 1) < 0.15 and np.all(np.abs(theta[1:]) < 0.25), theta
    truth = [1.0, 0.0, 0.8, -0.5]; y2 = [int(rng.choice(5, p=scoring.apply_correction(x, truth))) for x in f]
    assert np.all(np.abs(scoring.fit_correction(f, y2) - truth) < 0.3)


def test_inputs_are_checked():
    S = scoring
    assert raises(S.clicked, -1, 2) and raises(S.clicked, 4, 2) and raises(S.one_hot, None, 2) and raises(S.one_hot, True, 2) and raises(S.one_hot, 1.5, 2)
    assert S.clicked(1, 2) and not S.clicked(2, 2) and S.one_hot(2.0, 2).tolist() == [0, 0, 1, 0]
    assert raises(S.outcome_index, "later", 3) and raises(S.outcome_index, 3, 3) and S.outcome_index("typed", 3) == 3 and S.outcome_index("nothing", 3) == 4 and S.outcome_index(2, 3) == 2
    nan = float("nan"); b = [.5, .3, .1, .1]
    assert raises(S.log_gain_parts, [[nan, .5, .25, .25]], [b], [0], [2]) and raises(S.squared_error, [nan, .5, .25, .25], 0)
    assert raises(S.log_gain_parts, [b], [b], [0], [3])                       # a forecast of four numbers for three options
    assert raises(S.log_gain_parts, [b, b], [b], [0], [2]) and raises(S.log_gain_parts, [b], [b], [4], [2])
    assert raises(S.four_shares, [b], [2, 2]) and raises(S.four_shares, [b], [3]) and raises(S.four_shares, [], [])
    assert raises(S.agreement, [0, 1], [0], [2, 2]) and raises(S.agreement, [0], [5], [2]) and raises(S.agreement, [None], [0], [2])
    assert raises(S.two_answer_errors, [0], [0, 1], [0], [2]) and raises(S.total_variation, [1, 0], [1, 0, 0])
    assert raises(S.total_variation, [], []) and raises(S.total_variation, [2, -1], [1, 0]) and raises(S.total_variation, [.5, .2], [.5, .5])
    assert raises(S.split_surplus, [1, 1], [1, 0], [1, 1], [0.5, 0]) and raises(S.split_surplus, [1], [[1, 1]], [1], [0])
    assert np.allclose(S.menu_first_answer(None, [0, 0, .8, .2]), [0, 0, .8, .2])   # nobody stays: the rates are the answer
    assert raises(S.menu_first_forecast, [.5, .3, .2], b) and raises(S.menu_first_forecast, [-1, 2], b) and raises(S.menu_first_answer, -1, b) and raises(S.menu_first_answer, 2, b)
    assert np.allclose(S.menu_first_forecast([.2, .2, .3, .3], b), S.menu_first_forecast([.2, .2], b))   # a full forecast: only its options are used
    assert raises(S.apply_correction, b, [1, 0, 0]) and raises(S.call_patterns, [nan, .5], .5) and raises(S.call_patterns, [.4, .5], 1.5)
    assert raises(S.fit_shared_weight, [[.4, .5]], [1, 0]) and raises(S.fit_shared_weight, [[.4, .5]], [2])
    assert raises(S.fit_shared_weight, [[0, .3]], [0])                        # both kinds of draw give 0.3 mixed calls: not identified
    assert raises(S.fit_correction, [[1, 0, 0, 0]], [1]) and raises(S.fit_correction, [b, b], [0])
    assert raises(S.fit_correction, [[.5, .5, 0, 0]], [0]) and raises(S.apply_correction, [.5, .5, 0, 0], [1, 0, 0, 0])   # a zero entry
    r = AnswerRates()
    assert raises(r.rates, "developers", 3, 0) and raises(r.rates, "developers", 3, "other") and raises(r.rates, "developers", 3, None)
    assert np.allclose(r.counts("developers", 3, True), r.counts("developers", 3, "first") + r.counts("developers", 3, "later"))
    assert S.clean_probabilities([50, -5, 30, 25]) is None and S.clean_probabilities(["a", 1, 2]) is None and S.clean_probabilities([nan, 1, 2]) is None


def test_log_gain_without_cancellation():
    q = [1e-20, 0, .5, .5]                                   # the chance of staying is far below the rounding of 1 - leaving
    p = scoring.log_gain_parts([q], [q], [0], [2])
    assert all(np.isfinite(p[k][0]) and p[k][0] == 0 for k in p)
    p = scoring.log_gain_parts([[1e-12, 1e-12, .6, .4 - 2e-12]], [[.4, .3, .2, .1]], [1], [2])
    assert np.isfinite(p["option"][0]) and abs(p["leaving"][0] + p["option"][0] - p["all"][0]) < 1e-9
    assert abs(p["option"][0] - (np.log(.5) - np.log(.3 / .7))) < 1e-9


def test_worth():
    assert scoring.break_even_value(0.1) == 10 and abs(scoring.redirect_chance([.5, .2, .1, .15, .05]) - .45) < 1e-12


# ---------------------------------------------------------------- prompts and replies
def test_prompts_and_replies():
    assert "{rates}" not in prompts.system_prompt("simulate") and "not as a helpful assistant" in prompts.system_prompt("simulate")
    assert "left 27% unanswered" in prompts.system_prompt("simulate", rates=prompts.PAPER_RATES_FOR_AN_ANSWER["general_users"])
    assert "Think of many people" in prompts.system_prompt("probabilities") and "gave no answer in 0.4%" in prompts.system_prompt("probabilities", rates=prompts.PAPER_RATES_FOR_PROBABILITIES["developers"])
    assert "wrote later" in prompts.system_prompt("simulate", later=True)
    assert prompts.cut("a" * 600, 500) == "a" * 250 + " […] " + "a" * 250 and prompts.cut(" short ", 500) == "short"
    reply = 'Here it is: {"answers":[{"q":1,"choice":2,"text":null},{"q":1,"choice":null,"text":null},{"q":3,"choice":9,"text":"neither"},{"q":4,"choice":null,"text":null}]}'
    assert prompts.parse_answers(reply, [3, 3, 2, 2]) == [1, None, "typed", "nothing"]      # the first entry counts; question 2 is missing
    assert prompts.parse_answers("no json here", [2]) is None
    f = prompts.parse_probabilities('{"answers":[{"q":1,"options":[50,30,20],"typed":0,"none":0},{"q":2,"options":[0,0],"typed":0,"none":0}]}', [3, 2])
    assert abs(f[0].sum() - 1) < 1e-12 and f[0].min() > 0 and f[1] is None
    q = {"question": "Which one?", "options": [{"label": "A (Recommended)", "description": "first"}, {"label": "B", "description": ""}, {"label": "C", "description": "third"}]}
    shown, order = prompts.blind(q, np.random.default_rng(0))
    assert sorted(order) == [0, 1, 2] and all("Recommended" not in o["label"] for o in shown["options"]) and [o["label"][0] for o in shown["options"]] == ["ABC"[i] for i in order]
    text = prompts.render_case([("person", "hello")], [q], later=["thanks"])
    assert "Q1. Which one?" in text and "   1) A (Recommended) -- first" in text and "   2) B\n" in text and text.endswith("[person, later] thanks")


def test_malformed_replies():
    P = prompts
    r = '{"answers":[{"q":1,"choice":true,"text":null},{"q":2,"choice":2.7,"text":null},{"q":3,"choice":2.0,"text":null},{"q":4,"choice":"2","text":null},{"q":5,"choice":1,"text":7},{"q":true,"choice":1,"text":null}]}'
    assert P.parse_answers(r, [3] * 6) == [None, None, 1, 1, None, None]     # a boolean or a fraction is not a click
    assert P.parse_answers({"answers": [{"q": 1, "choice": 0, "text": " "}, {"q": 2, "choice": 4, "text": "none of these"}]}, [3, 3]) == ["nothing", "typed"]
    assert P.parse_answers(None, [2]) is None and P.parse_answers(5, [2]) is None and P.parse_answers('{"answers": {"q": 1}}', [2]) is None and P.parse_answers('{"other": 1}', [2]) is None
    assert P.parse_probabilities('{"answers":[{"q":1,"options":"90","typed":5,"none":5}]}', [2]) == [None]
    assert P.parse_probabilities('{"answers":[{"q":1,"options":[60,true],"typed":5,"none":5}]}', [2]) == [None]
    assert P.parse_probabilities('{"answers":[{"q":1,"options":[60,"many"],"typed":5,"none":5}]}', [2]) == [None]
    # the paper's reading: extra numbers are dropped, missing ones and nulls count as zero; the strict reading refuses them
    long = '{"answers":[{"q":1,"options":[40,40,10],"typed":6,"none":4}]}'; short = '{"answers":[{"q":1,"options":[70],"typed":null,"none":""}]}'
    assert np.allclose(P.parse_probabilities(long, [2])[0], np.array([40, 40, 6, 4]) / 90) and P.parse_probabilities(long, [2], strict=True) == [None]
    assert np.allclose(P.parse_probabilities(short, [2])[0], np.array([1, .005, .005, .005]) / 1.015) and P.parse_probabilities(short, [2], strict=True) == [None]
    neg = '{"answers":[{"q":1,"options":[-12,60],"typed":40,"none":12}]}'
    assert np.allclose(P.parse_probabilities(neg, [2])[0], np.array([.005, .6, .4, .12]) / 1.125) and P.parse_probabilities(neg, [2], strict=True) == [None]
    good = '{"answers":[{"q":1,"options":[55,20],"typed":20,"none":5}]}'
    assert np.allclose(P.parse_probabilities(good, [2])[0], P.parse_probabilities(good, [2], strict=True)[0]) and np.allclose(P.parse_probabilities(good, [2])[0], [.55, .2, .2, .05])
    assert P.parse_probabilities('{"answers":[{"q":1,"typed":0,"none":0}]}', [2]) == [None] and P.parse_probabilities("nothing to read", [2]) is None
    assert P.parse_probabilities('{"answers":[{"q":1,"typed":60,"none":40}]}', [2]) == [None] and P.parse_probabilities('{"answers":[{"q":1,"options":null,"typed":60,"none":40}]}', [2]) == [None]
    assert np.allclose(P.parse_probabilities('{"answers":[{"q":1,"options":[60,40]}]}', [2])[0], np.array([.6, .4, .005, .005]) / 1.01)   # "typed" and "none" left out


def test_the_case():
    P = prompts
    first, latest, before = "first message of the person", "latest message of the person", "text of the agent before the question"
    turns = [("person", first), ("agent", "earlier message of the agent"), ("person", latest), ("agent", before)]
    shown = P.excerpt(first, turns, before)                                          # the last turn is the text before the question
    assert shown == [("person, at the start of the session", first), ("person", first), ("agent", "earlier message of the agent"), ("person", latest), ("agent, just before asking", before)]
    kept = P.excerpt(first, turns, "another text")                                   # a different last turn is kept
    assert ("agent", before) in kept and kept[-1] == ("agent, just before asking", "another text")
    assert P.excerpt(first, turns[:3], "")[-1] == ("person", latest) and P.excerpt(first, turns[:1], "") == [("person", first)]
    cut_copy = P.excerpt(first, turns[:3] + [("agent", "x" * 250)], "x" * 900)       # a shortened copy of the same text
    assert [w for w, _ in cut_copy].count("agent") == 1 and cut_copy[-1][0] == "agent, just before asking"
    old = [("person", latest), ("agent", "a"), ("agent", ""), ("agent", "c"), ("agent", "d"), ("agent", "e"), ("agent", "f")]
    far = P.excerpt(first, old, "")                                                  # the latest message lies before the last five turns
    assert far[:2] == [("person, at the start of the session", first), ("person", latest)] and [t for _, t in far[2:]] == ["c", "d", "e", "f"]
    assert raises(P.excerpt, first, [("user", "a message")], "")
    q = {"question": "Which one?", "options": [{"label": "(Recommended)", "description": "d"}, {"label": "B (recommended)"}]}
    shown, order = P.blind(q, np.random.default_rng(1))
    assert sorted(o["label"] for o in shown["options"]) == sorted(["B", "Option %d" % (order.index(0) + 1)])
    rec = {"question": "Earlier?", "labels": ["x", "y"], "did": ("option", 1)}
    assert "     -> chose option 2" in P.render_case([], [q], record=[rec]) and "-> closed the menu" in P.render_case([], [q], record=[dict(rec, did=("closed", None))])
    assert raises(P.render_case, [], [q], record=[dict(rec, did=("option", 2))]) and raises(P.render_case, [], [q], record=[dict(rec, did=("skipped", None))])
    assert raises(P.render_case, [], [{"question": "Which one?", "options": []}]) and raises(P.render_case, [], [{"question": "Which one?", "options": ["A", "B"]}])
    assert raises(P.render_case, [], [q], record=[dict(rec, did=("closed", 1))])
    assert raises(P.render_case, [], [q], record=[dict(rec, labels="xy")]) and raises(P.render_case, [], [q], record=[dict(rec, did=("typed", None))]) and raises(P.render_case, [], [q], record=[dict(rec, did="option")])
    assert '-> typed: "neither"' in P.render_case([], [q], record=[dict(rec, did=("typed", "neither"))])


# ---------------------------------------------------------------- the simulated user
def test_simulated_user():
    user = MenuFirstUser("general_users", seed=11)
    call = [{"n_options": 3, "marked": False}, {"n_options": 4, "marked": False}]
    N = 20000; stay = np.zeros(2); mixed = 0; typed = 0; left = 0; first = 0; kinds = set()
    for _ in range(N):
        a = user.answer_call(call, [0, [0.1, 0.2, 0.3, 0.4]])
        on = np.array([x["outcome"] == "option" for x in a]); stay += on; mixed += int(on.any() and not on.all())
        left += int(not on[0]); typed += int(a[0]["outcome"] == "typed"); first += int(a[1]["option"] == 0)
        kinds.update(x["typed_kind"] for x in a if x["typed_kind"])
        assert all((x["option"] is None) == (x["outcome"] != "option") for x in a) and (not on[0] or a[0]["option"] == 0)
    m = [R.stay_rate("general_users", 3, False), R.stay_rate("general_users", 4, False)]
    assert np.all(np.abs(stay / N - m) < 0.012)                              # every question keeps its own chance of a click
    assert abs(mixed / N - scoring.call_patterns(m, R.shared_weight("general_users"))[2]) < 0.012
    b = R.rates("general_users", 3, False)
    assert abs(typed / left - b[3] / (b[3] + b[4])) < 0.02
    assert abs(first / stay[1] - 0.1) < 0.012                                # options are drawn from the model's probabilities
    assert kinds <= set(R.typed_kinds("general_users")) and len(kinds) == 6
    u = MenuFirstUser("developers", weight=1.0, seed=1); q2 = {"n_options": 2, "marked": True}; clicks = []
    for _ in range(300):
        top = u.answer_call([q2] * 3, [[.2, .8], np.array([.2, .8]), np.array([.1, .6, .2, .1])], mode="top")   # lists, arrays and full forecasts
        on = [x["outcome"] == "option" for x in top]; assert all(on) or not any(on)                             # one shared decision
        clicks += [x["option"] for x in top if x["outcome"] == "option"]
    assert len(clicks) > 300 and set(clicks) == {1}                                    # "top" takes the most likely option
    assert u._option(q2, [.5, .5], "top") == 0 and u._option(q2, 1.0, "draw") == 1     # ties go to the earlier option
    for bad in ("first", True, 1.5, 2, -1, [.5, .3, .2], [.5, -.5], [0, 0], [float("nan"), 1], ["a", "b"]):
        for seed in range(12):                                 # refused whatever the menu decision turns out to be
            assert raises(MenuFirstUser("general_users", seed=seed).answer_call, [q2], [bad]), (bad, seed)
    assert raises(u.answer_call, [q2], [0, 1]) and raises(u.answer_call, [q2], [0], mode="best")
    assert raises(u.fixed_rates, {"n_options": 2, "marked": "none"}) and raises(u.fixed_rates, {"n_options": 2, "marked": 2}) and raises(u.fixed_rates, {"n_options": 2, "marked": 0.5})
    for no in (False, None, np.bool_(False)):
        assert np.allclose(u.fixed_rates({"n_options": 2, "marked": no}), R.rates("developers", 2, False)), no
    for yes in (True, np.bool_(True), 0, 1, np.int64(1)):
        assert np.allclose(u.fixed_rates({"n_options": 2, "marked": yes}), R.rates("developers", 2, True)), yes
    assert abs(R.stay_rate("developers", 2, True) - R.stay_rate("developers", 2, False)) > 0.03
    u = MenuFirstUser("developers", seed=3)
    assert np.allclose(u.fixed_rates({"n_options": 3, "marked": 0}), R.rates("developers", 3, True)) and np.allclose(u.fixed_rates({"n_options": 3, "marked": None}), R.rates("developers", 3, False)) and np.allclose(u.fixed_rates({"n_options": 3}), R.rates("developers", 3, False))
    own = MenuFirstUser("developers", seed=2); q = {"n_options": 2, "marked": False}; b = R.rates("developers", 2, False)
    for left in (None, "typed", "nothing"):                                    # the fixed rates choose when the model left the menu
        picks = [x["option"] for _ in range(6000) for x in own.answer_call([q], [left]) if x["outcome"] == "option"]
        assert len(picks) > 3000 and abs(np.mean(np.array(picks) == 0) - b[0] / (b[0] + b[1])) < 0.02, left
    assert abs(b[0] / (b[0] + b[1]) - 0.5) > 0.2                               # far from a uniform draw


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print("%d tests passed" % len(tests))
