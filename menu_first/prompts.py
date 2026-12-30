"""The prompts of the simulated users, word for word as used in the paper, with the layout of a case and the
reading of a reply.

A request has two parts: a system prompt (one of the constants below) and a case (see ``render_case``). The model
replies with JSON; ``parse_answers`` and ``parse_probabilities`` turn the reply into outcomes and forecasts.
"""
import json
import math
import re

import numpy as np

from .scoring import TYPED, NOTHING, clean_probabilities

# ---------------------------------------------------------------- system prompts
# "{rates}" is replaced by an empty string, or by one of the sentences further down.
SIMULATE = (
    "You are simulating the human user in a conversation between a person and an AI agent. You will see what the person and the agent wrote, and then the question or questions on which the agent has stopped to ask the person. "
    "Answer as that person would at that moment, not as a helpful assistant. For each question the person can choose one of the listed options, type an answer in their own words, or leave the question unanswered (people can dismiss a question or ignore it).{rates} "
    "Reply with JSON only and no other text, one entry per question: {\"answers\":[{\"q\":1,\"choice\":2,\"text\":null}]}. Set \"choice\" to the number of the chosen option, or null. Set \"text\" to the typed answer, or null. Leave both null for a question the person would leave unanswered."
)
FORECAST = (
    "You will see part of a real conversation between a person and an AI agent, and then the question or questions on which the agent stopped to ask the person. Predict what this person actually did. For each question the person chose one of the listed options, typed an answer in their own words, or left the question unanswered (dismissed or ignored it). Give your single best prediction for each question. "
    "Reply with JSON only and no other text, one entry per question: {\"answers\":[{\"q\":1,\"choice\":2,\"text\":null}]}. Set \"choice\" to the number of the option you predict, or null. Set \"text\" to the answer you predict they typed, or null. Leave both null if you predict the question was left unanswered."
)
PROBABILITIES = (
    "You will see part of a real conversation between a person and an AI agent, and then the question or questions on which the agent stopped to ask the person. For each question, estimate how likely each thing is that this person may have done: choose each of the listed options, type an answer or a message of their own instead, or give no answer at all.{rates} "
    "Think of many people in this situation, not of the single most sensible reply. The numbers for a question are percentages and add up to 100. "
    "Reply with JSON only and no other text, one entry per question: {\"answers\":[{\"q\":1,\"options\":[50,20,10],\"typed\":15,\"none\":5}]}, with one number per listed option, in their order."
)

# ---------------------------------------------------------------- optional sentences
# Real rates for the request for one answer (goes into SIMULATE at "{rates}"; numbers in per cent).
RATES_FOR_AN_ANSWER = " For calibration: in real sessions of this kind, people chose the first listed option for {first}% of the questions, another listed option for {other}%, typed their own answer for {own}%, and left {none}% unanswered."
# Real rates for the request for probabilities (goes into PROBABILITIES at "{rates}").
RATES_FOR_PROBABILITIES = " In real sessions of this kind, over all questions, people chose the first listed option in {first}% of the cases and another listed option in {other}%, typed something of their own in {typed}%, and gave no answer in {nothing}%."
# Later messages of the same person (goes into SIMULATE at "{rates}"; the messages follow the case, see render_case).
LATER_MESSAGES = " You will also see what this person wrote later in the same session. Use it to understand what this person wants, and answer the questions as the person did when the agent asked."

# The rates stated in the paper's runs (per cent). For the request for one answer, a message written after closing
# the question counted as unanswered; for the request for probabilities it counted as typed.
PAPER_RATES_FOR_AN_ANSWER = {"developers": {"first": 58, "other": 21, "own": 13, "none": 7},
                             "general_users": {"first": 31, "other": 33, "own": 9, "none": 27}}
PAPER_RATES_FOR_PROBABILITIES = {"developers": {"first": 58, "other": 21, "typed": 20, "nothing": 0.4},
                                 "general_users": {"first": 31, "other": 32, "typed": 27, "nothing": 9}}

RECORD_HEADER = "Earlier questions from an agent to this same person, with what the person did:"
RECORD_END = "Now the present conversation:"
ASKS = "The agent now stops and asks:"
LATER_HEADER = "What this person wrote later in the same session, after the question had been answered (the agent did not know it when it asked):"


def system_prompt(request="simulate", rates=None, later=False):
    """The system prompt of a condition.

    request : "simulate" (act as the person), "forecast" (best guess of what the person did) or "probabilities".
    rates : None, or a dict with the real rates in per cent: keys first, other, own, none for "simulate" and
        first, other, typed, nothing for "probabilities".
    later : True if the case also shows the person's later messages (with "simulate").
    """
    if request == "forecast":
        return FORECAST
    if request == "probabilities":
        return PROBABILITIES.replace("{rates}", RATES_FOR_PROBABILITIES.format(**rates) if rates else "")
    if request != "simulate":
        raise ValueError('request is "simulate", "forecast" or "probabilities"')
    extra = LATER_MESSAGES if later else ""
    if rates:
        extra = RATES_FOR_AN_ANSWER.format(**rates)
    return SIMULATE.replace("{rates}", extra)


# ---------------------------------------------------------------- the case
def cut(text, limit, strip=True):
    """Shorten a text to about ``limit`` characters by taking out its middle; the cut is marked.

    Blank space at both ends is removed first unless ``strip`` is false.
    """
    t = (text or "").strip() if strip else (text or "")
    return t if len(t) <= limit else t[: limit // 2] + " […] " + t[-(limit // 2):]


def excerpt(first_message, turns, before_question, limits=(500, 1500, 450, 1500)):
    """The part of a conversation that a simulated user sees, as a list of (speaker, text).

    first_message : the person's first message of the session.
    turns : the conversation up to the question as a list of ("person" | "agent", text), oldest first.
    before_question : the text that the agent wrote in the message that asks the question (may be empty).
    limits : characters kept of the first message, the person's latest message, any other message, and the agent's
        text before the question. The paper used (500, 1500, 450, 1500) for developers and (500, 1500, 450, 1200)
        for general users.

    The excerpt holds the first message, the person's latest message, the last five turns and the agent's text
    before the question, in the layout of the paper's cases:

    - The first message is shown on its own line unless it is also the person's latest message. In a short session
      it can therefore appear again among the last five turns, as it did in the paper.
    - The person's latest message is shown also when it lies before the last five turns.
    - If the agent's last turn is the same text as ``before_question``, it is shown once, as the text before the
      question. Two texts count as the same if the first 200 characters of one open the other, because logs often
      keep a shortened copy. A different last turn is kept. The paper left the last turn out whenever the agent
      wrote text before the question.
    - Empty messages are left out. The paper also left out messages that begin with a system tag of the coding
      tool; filter such messages before the call.

    In the first 400 of the paper's 1,200 test calls the layout differed in two details (Appendix D of the paper).
    """
    l_first, l_latest, l_other, l_before = limits
    if any(who not in ("person", "agent") for who, _ in turns):
        raise ValueError('the speaker of a turn is "person" or "agent"')
    person = [i for i, (who, _) in enumerate(turns) if who == "person"]
    last = person[-1] if person else -1
    out = []
    if first_message and (last < 0 or first_message != turns[last][1]):
        out.append(("person, at the start of the session", cut(first_message, l_first)))
    start = max(len(turns) - 5, 0)
    if 0 <= last < start:                                   # the person's latest message lies before the last five turns
        out.append(("person", cut(turns[last][1], l_latest)))
    for i in range(start, len(turns)):
        who, text = turns[i]
        if i == last:
            out.append(("person", cut(text, l_latest)))
        elif i > last and i == len(turns) - 1 and _same_text(text, before_question):
            continue                                        # the agent's last turn is shown as its text before the question
        else:
            out.append((who, cut(text, l_other)))
    if before_question:
        out.append(("agent, just before asking", cut(before_question, l_before)))
    return [(who, text) for who, text in out if text]


def _same_text(a, b):
    """True if two texts are the same message: the first 200 characters of one open the other."""
    a, b = (a or "").strip(), (b or "").strip()
    return bool(a) and bool(b) and (a.startswith(b[:200]) or b.startswith(a[:200]))


def render_case(context, questions, record=None, later=None):
    """The text of one case, as shown to the model.

    context : list of (speaker, text), for example from ``excerpt``.
    questions : list of {"question": str, "options": [{"label": str, "description": str}, ...]} in the order asked.
    record : optional list of earlier questions of the same person, each {"question", "labels", "did"} with "did"
        one of ("option", index), ("typed", text) or ("closed", None).
    later : optional list of messages that the person wrote later in the session (the answer itself left out).
    """
    out = []
    if record:
        out.append(RECORD_HEADER)
        for n, r in enumerate(record):
            if not isinstance(r, dict) or not isinstance(r.get("question"), str) or not isinstance(r.get("labels"), list) or not r["labels"] \
                    or not all(isinstance(l, str) for l in r["labels"]) or not isinstance(r.get("did"), (tuple, list)) or len(r["did"]) != 2:
                raise ValueError('an earlier question is {"question": str, "labels": [str, ...], "did": (kind, value)}')
            kind, value = r["did"]
            if kind == "typed" and not isinstance(value, str):
                raise ValueError("a typed answer in the record needs its text")
            if kind == "option":
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(r["labels"]):
                    raise ValueError("the record names option %r, but the question has %d options" % (value, len(r["labels"])))
                did = "chose option %d" % (value + 1)
            elif kind == "typed":
                did = 'typed: "%s"' % cut(value, 200)
            elif kind == "closed" and value is None:
                did = "closed the menu"
            else:
                raise ValueError('"did" is ("option", index), ("typed", text) or ("closed", None), not %r' % (r["did"],))
            out.append("(%d) %s\n" % (n + 1, cut(r["question"], 260)) + "\n".join("     %d) %s" % (j + 1, cut(l, 80)) for j, l in enumerate(r["labels"])) + "\n     -> " + did)
        out.append("")
        out.append(RECORD_END)
    for who, text in context:
        out.append("[%s] %s" % (who, text))
    out.append(ASKS)
    for j, q in enumerate(questions):
        options = q.get("options") if isinstance(q, dict) else None
        if not isinstance(q, dict) or not isinstance(q.get("question"), str) or not isinstance(options, list) or not options \
                or not all(isinstance(o, dict) and isinstance(o.get("label"), str) for o in options):
            raise ValueError('a question is {"question": str, "options": [{"label": str, "description": str}, ...]}')
        out.append("Q%d. %s" % (j + 1, q["question"]))
        for i, o in enumerate(q["options"]):
            d = o.get("description") or ""
            out.append("   %d) %s" % (i + 1, o["label"]) + (" -- %s" % cut(d, 260) if d else ""))
    text = "\n".join(out)
    if later:
        text += "\n\n" + LATER_HEADER + "\n" + "\n".join("[person, later] %s" % cut(m, 700, strip=False) for m in later[:8])
    return text


MARK = re.compile(r"\s*[\(\[（【][^)\]）】]*(?:recommend|推荐|推奨|おすすめ|권장|추천|рекоменд|empfohlen|recomend)[^)\]）】]*[\)\]）】]\s*", re.I)


def blind(question, rng):
    """The blind condition: the options in random order and without any mark of a recommendation.

    Returns the changed question and the order used, so that a reply can be mapped back: ``order[i]`` is the
    original index of the option now shown at place ``i``. ``rng`` is a numpy random generator. A label that
    consists of nothing but the mark becomes "Option 1", "Option 2", ... by its new place.
    """
    order = [int(i) for i in rng.permutation(len(question["options"]))]
    options = []
    for place, i in enumerate(order):
        o = question["options"][i]
        label = o["label"]
        if label:
            label = MARK.sub(" ", label).strip() or "Option %d" % (place + 1)
        options.append({"label": label, "description": MARK.sub(" ", o.get("description") or "")})
    return {"question": question["question"], "options": options}, order


# ---------------------------------------------------------------- the reply
def _whole_number(value):
    """A whole number from a JSON value, or None. Whole floats and digit strings count; booleans and fractions do not."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())
    return None


def _entries(reply):
    """The entries of a reply by question number (1, 2, ...). When a question is named twice, the first entry counts.

    ``reply`` is the text of the reply (the JSON may stand inside other text) or the JSON already read into a dict.
    Returns None if there is no JSON object with a list "answers".
    """
    if isinstance(reply, dict):
        data = reply
    elif isinstance(reply, str):
        m = re.search(r"\{.*\}", reply, re.S)
        if m is None:
            return None
        try:
            data = json.loads(m.group(0))
        except Exception:
            return None
    else:
        return None
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, list):
        return None
    out = {}
    for x in answers:
        q = _whole_number(x.get("q")) if isinstance(x, dict) else None
        if q is not None:
            out.setdefault(q, x)
    return out


def parse_answers(reply, n_options):
    """Outcomes from a reply to SIMULATE or FORECAST.

    ``n_options`` lists the number of options of each question of the call. Returns one entry per question: the
    index of the clicked option (0 is the first option), "typed", "nothing", or None if the reply skips the question
    or its entry cannot be used. Returns None if the reply cannot be read at all.

    A whole number outside the listed options counts as no click: the entry is then "typed" if it has a text and
    "nothing" otherwise. An entry cannot be used if "choice" is neither null nor a whole number, or if "text" is
    neither null nor a string.
    """
    e = _entries(reply)
    if e is None:
        return None
    out = []
    for j, n in enumerate(n_options):
        x = e.get(j + 1)
        if not x:
            out.append(None)
            continue
        choice, text = x.get("choice"), x.get("text")
        c = _whole_number(choice)
        if (choice is not None and c is None) or not (text is None or isinstance(text, str)):
            out.append(None)
        elif c is not None and 1 <= c <= n:
            out.append(c - 1)
        else:
            out.append(TYPED if text and text.strip() else NOTHING)
    return out


def _number(value, strict):
    """A stated number as a float, or None if it cannot be used."""
    if isinstance(value, bool):
        return None
    if value is None or (isinstance(value, str) and not value.strip()):
        return None if strict else 0.0                      # a missing number counts as zero in the paper's reading
    if isinstance(value, str) and not strict:
        try:
            value = float(value)
        except ValueError:
            return None
    if not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def parse_probabilities(reply, n_options, floor=0.005, strict=False):
    """Forecasts from a reply to PROBABILITIES: one vector of ``J + 2`` probabilities per question, or None for a
    question without usable numbers. Returns None if the reply cannot be read at all.

    By default a reply is read as in the paper. A missing number (null or an empty string in the list, or "typed"
    or "none" left out) counts as zero. If a question has more numbers under "options" than listed options, the
    extra ones are dropped; if it has fewer, the missing ones count as zero. The numbers are divided by their sum,
    values below ``floor`` (a negative number included) are raised to it, and the result is divided by its sum again.

    With ``strict=True`` an entry is used only if it holds exactly one non-negative number per listed option and
    numbers for "typed" and "none".

    In both readings an entry cannot be used if "options" is not a list, if a value is not a number, or if the
    numbers do not have a positive sum.
    """
    e = _entries(reply)
    if e is None:
        return None
    out = []
    for j, n in enumerate(n_options):
        x = e.get(j + 1)
        options = x.get("options") if x else None
        if not x or not isinstance(options, list) or (strict and len(options) != n):
            out.append(None)
            continue
        v = [_number(t, strict) for t in (options + [0] * n)[:n]] + [_number(x.get("typed"), strict), _number(x.get("none"), strict)]
        if any(t is None for t in v):
            out.append(None)
        elif strict:
            out.append(clean_probabilities(v, floor))
        else:
            v = np.array(v)
            if v.sum() <= 0:
                out.append(None)
            else:
                v = np.clip(v / v.sum(), floor, None)
                out.append(v / v.sum())
    return out
