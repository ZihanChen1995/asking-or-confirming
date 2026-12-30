"""Measures for comparing simulated users with people on multiple-choice clarifying questions.

Conventions
-----------
A question has ``J`` options. An *outcome* is an integer: ``0 .. J-1`` for a click on that option (0 is the agent's
first option), ``J`` for a typed answer and ``J + 1`` for no answer. A *forecast* is a vector of ``J + 2``
probabilities in the same order. Questions can have different numbers of options, so the functions take lists with
one entry per question.

Equation numbers refer to the paper. Every function checks its inputs and raises ``ValueError`` for an outcome
index outside the menu, a forecast that is not a vector of ``J + 2`` probabilities, or sequences of unequal length.
"""
import warnings

import numpy as np

TYPED, NOTHING = "typed", "nothing"


# ---------------------------------------------------------------- checks of the inputs
def _whole(value, name):
    """A whole number as an int. Whole floats and numpy integers count; booleans, fractions and None do not."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("%s must be a whole number, not %r" % (name, value))
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    raise ValueError("%s must be a whole number, not %r" % (name, value))


def _menu(n_options):
    j = _whole(n_options, "the number of options")
    if j < 1:
        raise ValueError("a question needs at least one option")
    return j


def _index(outcome_idx, n_options):
    """An outcome index, checked: 0 .. J-1 for a click, J for a typed answer, J + 1 for no answer."""
    j, y = _menu(n_options), _whole(outcome_idx, "an outcome index")
    if not 0 <= y <= j + 1:
        raise ValueError("outcome index %r is outside 0..%d" % (outcome_idx, j + 1))
    return y


def _same_length(*sequences):
    """Number of questions, after checking that all sequences cover the same questions and at least one."""
    n = len(sequences[0])
    if n == 0 or any(len(x) != n for x in sequences):
        raise ValueError("the sequences must cover the same questions, and at least one")
    return n


# ---------------------------------------------------------------- outcomes and forecasts
def outcome_index(outcome, n_options):
    """Turn an outcome given as an option index, "typed" or "nothing" into its position in a forecast vector."""
    j = _menu(n_options)
    if isinstance(outcome, str):
        if outcome == TYPED:
            return j
        if outcome == NOTHING:
            return j + 1
        raise ValueError('an outcome is an option index, "typed" or "nothing", not %r' % (outcome,))
    k = _whole(outcome, "an option index")
    if not 0 <= k < j:
        raise ValueError("option index %r is outside 0..%d" % (outcome, j - 1))
    return k


def clicked(outcome_idx, n_options):
    """True if the outcome is a click on one of the options (the person stays on the menu)."""
    return _index(outcome_idx, n_options) < _menu(n_options)


def clean_probabilities(values, floor=0.005):
    """Turn stated numbers into a forecast: divide by their sum, raise values below ``floor`` to it, divide again.

    Returns None if a value is not a number, is negative or is not finite, or if the numbers do not sum to a
    positive value.
    """
    try:
        v = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if v.ndim != 1 or len(v) < 3 or not np.all(np.isfinite(v)) or np.any(v < 0) or v.sum() <= 0:
        return None
    v = np.clip(v / v.sum(), floor, None)
    return v / v.sum()


def _check(q, name="forecast", n_options=None):
    """A vector of J + 2 probabilities, checked (and of the right length if the number of options is given)."""
    try:
        q = np.asarray(q, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("%s must be a vector of J + 2 probabilities that add up to one" % name)
    if q.ndim != 1 or len(q) < 3 or not np.all(np.isfinite(q)) or np.any(q < 0) or abs(q.sum() - 1) > 1e-8:
        raise ValueError("%s must be a vector of J + 2 probabilities that add up to one" % name)
    if n_options is not None and len(q) != _menu(n_options) + 2:
        raise ValueError("%s has %d entries, but a question with %d options needs %d" % (name, len(q), n_options, _menu(n_options) + 2))
    return q


# ---------------------------------------------------------------- Equations 1 and 6: the two decisions
def split_surplus(sim_clicked, sim_first, human_clicked, human_first):
    """Split a simulated user's surplus of first options into the two decisions (Equations 1 and 6).

    All four arguments are sequences of 0/1 over the same questions: whether an option was clicked at all, and
    whether the first option was clicked, for the simulated user and for the people.

    Returns a dict with the shares m (an option is clicked) and f (first option among the clicks), the surplus
    ``m_S f_S - m_H f_H``, its parts "staying" and "choice" in the order of Equation 1, and the two parts in the
    other order (Equation 6). In each order the two parts add up to the surplus.
    """
    sc, sf, hc, hf = (np.asarray(x, dtype=float) for x in (sim_clicked, sim_first, human_clicked, human_first))
    if any(x.ndim != 1 for x in (sc, sf, hc, hf)) or not (len(sc) == len(sf) == len(hc) == len(hf)) or len(sc) == 0:
        raise ValueError("the four sequences must cover the same questions")
    if not all(np.all(np.isin(x, (0.0, 1.0))) for x in (sc, sf, hc, hf)):
        raise ValueError("the four sequences hold 0 or 1 for every question")
    if np.any(sf > sc) or np.any(hf > hc):
        raise ValueError("a click on the first option is a click on an option")
    if sc.sum() == 0 or hc.sum() == 0:
        raise ValueError("the share of first options among the clicks needs at least one click on each side")
    m_s, m_h = sc.mean(), hc.mean()
    f_s, f_h = sf.sum() / sc.sum(), hf.sum() / hc.sum()
    return {"m_sim": m_s, "m_people": m_h, "f_sim": f_s, "f_people": f_h,
            "surplus": m_s * f_s - m_h * f_h,
            "staying": (m_s - m_h) * f_h, "choice": m_s * (f_s - f_h),
            "staying_other_order": (m_s - m_h) * f_s, "choice_other_order": m_h * (f_s - f_h)}


# ---------------------------------------------------------------- Equation 2: single clicks
def agreement(sim_outcomes, human_outcomes, n_options):
    """Share of the people's clicks that a simulated user reproduces, and the same share for the first-option rule.

    Only questions in which the person clicked an option count. A simulated user that types or gives no answer
    there does not agree. Returns (agreement of the simulated user, agreement of the rule, number of questions).
    """
    _same_length(sim_outcomes, human_outcomes, n_options)
    same, first, n = 0, 0, 0
    for s, h, j in zip(sim_outcomes, human_outcomes, n_options):
        s, h = _index(s, j), _index(h, j)
        if not clicked(h, j):
            continue
        n += 1
        same += int(s == h)
        first += int(h == 0)
    if n == 0:
        raise ValueError("no question in which the person clicked an option")
    return same / n, first / n, n


def first_option_skill(agreement_sim, agreement_rule):
    """First-option skill (Equation 2): 1 = always the person's option, 0 = as good as the rule, negative = worse."""
    if not agreement_rule < 1:
        raise ValueError("the skill is undefined when the rule is always right")
    return (agreement_sim - agreement_rule) / (1 - agreement_rule)


# ---------------------------------------------------------------- shares and distances
def four_shares(vectors, n_options):
    """Average shares of the four outcomes (first option, another option, typed, nothing).

    ``vectors`` holds one vector of ``J + 2`` numbers per question: a forecast, or a single outcome written as a
    vector with a one for the outcome (see ``one_hot``).
    """
    n = _same_length(vectors, n_options)
    out = np.zeros(4)
    for v, j in zip(vectors, n_options):
        j = _menu(j)
        v = _check(v, "a vector of shares", j)
        out += [v[0], v[1:j].sum(), v[j], v[j + 1]]
    return out / n


def one_hot(outcome_idx, n_options):
    """An outcome as a vector with a one for the outcome and zeros elsewhere."""
    y = _index(outcome_idx, n_options)
    v = np.zeros(_menu(n_options) + 2)
    v[y] = 1.0
    return v


def total_variation(p, q):
    """Total variation distance between two sets of shares: the smallest mass that has to move to make them equal."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.shape != q.shape or p.ndim != 1 or len(p) == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("need two sets of shares over the same outcomes")
    if np.any(p < 0) or np.any(q < 0) or abs(p.sum() - 1) > 1e-8 or abs(q.sum() - 1) > 1e-8:
        raise ValueError("each set of shares must be non-negative and add up to one")
    return 0.5 * float(np.abs(p - q).sum())


# ---------------------------------------------------------------- Equation 7: the log gain and its three parts
def log_gain_parts(forecasts, baselines, outcomes, n_options):
    """Log gain of forecasts over baseline rates, per question, and its three parts (Equation 7).

    For each question: ``forecasts[i]`` and ``baselines[i]`` are vectors of ``J + 2`` probabilities and
    ``outcomes[i]`` is the index of what the person did. Every probability of an outcome that occurred must be
    positive (see ``clean_probabilities``).

    Returns a dict of arrays with one value per question: "all" = log q(outcome) - log b(outcome), and its parts
    "leaving" (the chance of leaving the menu), "typed_or_nothing" (the split of that chance, zero for a click) and
    "option" (the chances of the options among those who stay, zero off the menu). The three parts add up to
    "all" in every question; average each over all questions to get the parts of the log gain.
    """
    _same_length(forecasts, baselines, outcomes, n_options)
    out = {k: [] for k in ("all", "leaving", "typed_or_nothing", "option")}
    for q, b, y, j in zip(forecasts, baselines, outcomes, n_options):
        j = _menu(j)
        q, b, y = _check(q, "forecast", j), _check(b, "baseline", j), _index(y, j)
        sq, sb = q[:j].sum(), b[:j].sum()          # the chances of staying on the menu
        lq, lb = q[j:].sum(), b[j:].sum()          # the chances of leaving the menu
        if q[y] <= 0 or b[y] <= 0:
            raise ValueError("an outcome that occurred has probability zero")
        out["all"].append(np.log(q[y]) - np.log(b[y]))
        if clicked(y, j):
            out["leaving"].append(np.log(sq) - np.log(sb))
            out["typed_or_nothing"].append(0.0)
            out["option"].append(np.log(q[y] / sq) - np.log(b[y] / sb))
        else:
            out["leaving"].append(np.log(lq) - np.log(lb))
            out["typed_or_nothing"].append(np.log(q[y] / lq) - np.log(b[y] / lb))
            out["option"].append(0.0)
    return {k: np.array(v) for k, v in out.items()}


def squared_error(forecast, outcome_idx):
    """Squared error of a forecast over all outcomes (the Brier score, from 0 to 2)."""
    q = _check(forecast)
    return float(((q - one_hot(outcome_idx, len(q) - 2)) ** 2).sum())


# ---------------------------------------------------------------- Equation 3: the correction with four numbers
def _groups(n_options):
    """Group of every outcome: 0 first option, 1 later option, 2 typed, 3 nothing."""
    return np.array([0] + [1] * (n_options - 1) + [2, 3])


def _positive(p):
    if np.any(p <= 0):
        raise ValueError("the correction needs a positive probability for every outcome; see clean_probabilities")
    return p


def apply_correction(forecast, theta):
    """Corrected forecast q_k proportional to p_k**a * exp(beta_g(k)) (Equation 3).

    ``theta`` = (a, beta_later, beta_typed, beta_nothing); the shift of the first option is zero. Every entry of
    the forecast must be positive (see ``clean_probabilities``).
    """
    p = _positive(_check(forecast))
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (4,) or not np.all(np.isfinite(theta)):
        raise ValueError("theta holds four numbers: a, beta_later, beta_typed, beta_nothing")
    a, beta = float(theta[0]), np.r_[0.0, theta[1:]]
    logit = a * np.log(p) + beta[_groups(len(p) - 2)]
    q = np.exp(logit - logit.max())
    return q / q.sum()


def fit_correction(forecasts, outcomes):
    """Fit the four numbers of Equation 3 by penalized maximum likelihood.

    Minimizes the negative log-likelihood (summed over the questions) plus 0.5 * ((a - 1)**2 + sum(beta**2) / 4).
    ``forecasts`` holds one vector per question and ``outcomes`` the index of what the person did. Every entry of
    every forecast must be positive (see ``clean_probabilities``). Fit on some people and apply to
    others. Raises ``RuntimeError`` if the fit fails and warns if the optimizer does not report convergence.
    Needs scipy.
    """
    from scipy.optimize import minimize

    _same_length(forecasts, outcomes)
    forecasts = [_positive(_check(p)) for p in forecasts]
    outcomes = [_index(y, len(p) - 2) for p, y in zip(forecasts, outcomes)]

    def loss(theta):
        total = 0.5 * ((theta[0] - 1) ** 2 + float((np.asarray(theta[1:]) ** 2).sum()) / 4)
        for p, y in zip(forecasts, outcomes):
            total -= np.log(apply_correction(p, theta)[y])
        return total

    fit = minimize(loss, np.array([1.0, 0.0, 0.0, 0.0]), method="L-BFGS-B")
    if not (np.all(np.isfinite(fit.x)) and np.isfinite(fit.fun)):
        raise RuntimeError("the fit failed: the penalized likelihood is not finite")
    if not fit.success:
        warnings.warn("the fit of the correction did not converge: %s" % (fit.message,), RuntimeWarning)
    return fit.x


# ---------------------------------------------------------------- Equation 4: decide about the menu first
def menu_first_forecast(option_probabilities, baseline):
    """The menu-first forecast (Equation 4).

    The chances of a typed answer and of no answer are those of the baseline (the fixed rates); the rest is spread
    over the options in proportion to ``option_probabilities``, the model's probabilities for the options alone.
    A forecast of ``J + 2`` numbers is accepted too; its last two entries are not used.
    """
    b = _check(baseline, "baseline")
    j = len(b) - 2
    try:
        p = np.asarray(option_probabilities, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("need one non-negative probability per option, with a positive sum")
    if p.ndim != 1 or len(p) not in (j, j + 2):
        raise ValueError("need one probability per option (or a forecast of J + 2 numbers, of which the options are used)")
    p = p[:j]
    if not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("need one non-negative probability per option, with a positive sum")
    return np.r_[b[:j].sum() * p / p.sum(), b[j:]]


def menu_first_answer(option, baseline):
    """The menu-first answer as a distribution: the model's click takes the place of its probabilities.

    ``option`` is the index of the option that the model clicked, or None if the model itself typed or gave no
    answer; then the fixed rates choose the option.
    """
    b = _check(baseline, "baseline")
    j = len(b) - 2
    if option is None:
        return b.copy()                                     # the fixed rates choose the option: the answer is the rates
    k = _whole(option, "the clicked option")
    if not 0 <= k < j:
        raise ValueError("option index %r is outside 0..%d" % (option, j - 1))
    return menu_first_forecast(np.eye(j)[k], b)


# ---------------------------------------------------------------- Equations 9 to 11: two answers to the same request
def two_answer_errors(first_run, second_run, human, n_options):
    """Error of the distribution behind single answers, from two independent runs (Equations 9 to 11).

    The three sequences hold outcome indices for the same questions. Returns a dict with the average over the
    questions of: "one_answer" (squared error of one answer, averaged over the two runs), "distribution" (the
    product (X1 - y).(X2 - y), an unbiased estimate of the squared error of the distribution behind the answers)
    and "format" (their difference, which equals the share of questions in which the two runs differ).
    """
    _same_length(first_run, second_run, human, n_options)
    one, dist, differ = [], [], []
    for a, b, y, j in zip(first_run, second_run, human, n_options):
        x1, x2, yv = one_hot(a, j), one_hot(b, j), one_hot(y, j)
        one.append((((x1 - yv) ** 2).sum() + ((x2 - yv) ** 2).sum()) / 2)
        dist.append(float(((x1 - yv) * (x2 - yv)).sum()))
        differ.append(float(_index(a, j) != _index(b, j)))
    one, dist = float(np.mean(one)), float(np.mean(dist))
    return {"one_answer": one, "distribution": dist, "format": one - dist, "runs_differ": float(np.mean(differ))}


# ---------------------------------------------------------------- Equations 12 and 13: one decision for the whole call
def call_patterns(stay_rates, weight):
    """Chances that the questions of one call are all clicked, none clicked, or mixed (Equation 12).

    ``stay_rates`` holds the chance of a click for each question of the call. With probability ``weight`` the
    questions share one draw; otherwise each has its own.
    """
    m = np.asarray(stay_rates, dtype=float)
    if m.ndim != 1 or len(m) < 2 or not np.all(np.isfinite(m)) or np.any(m < 0) or np.any(m > 1) or not 0 <= weight <= 1:
        raise ValueError("need at least two chances between zero and one, and a weight between zero and one")
    separate = np.array([m.prod(), (1 - m).prod(), 1 - m.prod() - (1 - m).prod()])
    shared = np.array([m.min(), 1 - m.max(), m.max() - m.min()])
    return weight * shared + (1 - weight) * separate


def fit_shared_weight(stay_rates_per_call, mixed):
    """The weight w that gives the observed number of mixed calls (Equation 13), kept between zero and one.

    ``stay_rates_per_call`` holds, for each call with several questions, the chances of a click for its questions;
    ``mixed`` holds 1 for a call in which some questions were clicked and others not, else 0.
    """
    _same_length(stay_rates_per_call, mixed)
    x = np.asarray(mixed, dtype=float)
    if x.ndim != 1 or not np.all(np.isin(x, (0.0, 1.0))):
        raise ValueError("mixed holds 0 or 1 for every call")
    sep = sum(call_patterns(m, 0.0)[2] for m in stay_rates_per_call)
    one = sum(call_patterns(m, 1.0)[2] for m in stay_rates_per_call)
    if not sep - one > 1e-9 * max(sep, 1.0):       # equal up to rounding: both kinds of draw give the same number
        raise ValueError("the weight is not identified: separate and shared draws give the same number of mixed calls")
    return float(np.clip((sep - float(x.sum())) / (sep - one), 0.0, 1.0))


# ---------------------------------------------------------------- Equation 5: is a question worth the interruption
def redirect_chance(forecast):
    """A forecast's chance of a redirecting answer, taken as it is: a later option or a typed answer."""
    q = _check(forecast)
    return float(q[1:-1].sum())


def break_even_value(redirect_probability):
    """How many interruptions a redirection must be worth for a question to pay (Equation 5): Delta / c > 1 / rho."""
    if not 0 < redirect_probability <= 1:
        raise ValueError("the chance of a redirecting answer must be positive")
    return 1.0 / redirect_probability
