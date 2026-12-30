"""A simulated user that decides about the menu first.

People who are asked a multiple-choice question often leave the menu: they type an answer of their own or give
none. Language models that play the user almost never do. The menu-first simulated user therefore takes the first
decision (stay on the menu or leave it) from counted answer rates, mostly once for all questions that are asked
together, and asks the language model only for the second decision (which option).

The class below makes the first decision and combines it with whatever a model returns for the second. It does not
call a model itself: pass the model's answer for each question.
"""
import numpy as np

from .rates import AnswerRates, TYPED_CODES
from .scoring import TYPED, NOTHING


class MenuFirstUser:
    """Decide about the menu from fixed rates, then about the option from a model.

    Parameters
    ----------
    population : "developers" or "general_users"; selects the answer rates and the weight of the shared decision.
    rates : an ``AnswerRates`` object; by default the tables shipped with this package.
    weight : chance that the questions of one call share one menu decision; by default the value estimated for the
        population. 0 decides every question separately, 1 uses one draw for the whole call.
    seed : seed of the random draws.
    """

    def __init__(self, population, rates=None, weight=None, seed=None):
        self.population = population
        self.rates = rates or AnswerRates()
        self.weight = self.rates.shared_weight(population) if weight is None else float(weight)
        if not 0 <= self.weight <= 1:
            raise ValueError("the weight must lie between zero and one")
        self.rng = np.random.default_rng(seed)

    # ---- the first decision
    def fixed_rates(self, question):
        """Fixed rates of the ``J + 2`` outcomes for a question given as {"n_options": J, "marked": bool}.

        "marked" says whether the agent marked one of the options as recommended. The index of the marked option
        (0 for the first) is accepted too, and None or a missing key mean that no option is marked.
        """
        j, m = int(question["n_options"]), question.get("marked", False)
        if m is None:
            marked = False
        elif isinstance(m, (bool, np.bool_)):
            marked = bool(m)
        elif isinstance(m, (int, np.integer)) and 0 <= m < j:
            marked = True
        else:
            raise ValueError('"marked" is True, False, None or the index of the marked option, not %r' % (m,))
        return self.rates.rates(self.population, j, marked)

    def menu_decisions(self, questions):
        """For each question of one call: "stay", "typed" or "nothing".

        With probability ``weight`` the questions share one uniform draw U, and the person stays on the menu of
        question i if U is below its chance of a click; otherwise every question has its own draw. Each question
        keeps its own chance of a click whatever the weight. Among the questions that are left, typing and silence
        are drawn question by question in the proportion of their fixed rates.
        """
        b = [self.fixed_rates(q) for q in questions]
        stay = np.array([x[:-2].sum() for x in b])
        if len(questions) > 1 and self.rng.random() < self.weight:
            u = np.full(len(questions), self.rng.random())
        else:
            u = self.rng.random(len(questions))
        out = []
        for x, on in zip(b, u < stay):
            if on:
                out.append("stay")
            else:
                out.append(TYPED if self.rng.random() < x[-2] / (x[-2] + x[-1]) else NOTHING)
        return out

    # ---- the second decision
    @staticmethod
    def _read_answer(question, answer):
        """Check a model answer and return it as None (the model left the menu), an option index or probabilities."""
        j = int(question["n_options"])
        if answer is None or (isinstance(answer, str) and answer in (TYPED, NOTHING)):
            return None
        if isinstance(answer, str):
            raise ValueError('a model answer is an option index, probabilities, None, "typed" or "nothing", not %r' % (answer,))
        if np.ndim(answer) == 0:                               # the model clicked an option
            whole = isinstance(answer, (int, np.integer)) or (isinstance(answer, (float, np.floating)) and float(answer).is_integer())
            if isinstance(answer, (bool, np.bool_)) or not whole:
                raise ValueError("an option index must be a whole number, not %r" % (answer,))
            if not 0 <= int(answer) < j:
                raise ValueError("option index %r is outside 0..%d" % (answer, j - 1))
            return int(answer)
        try:
            p = np.asarray(answer, dtype=float)                # the model's probabilities for the options
        except (TypeError, ValueError):
            raise ValueError("need one non-negative probability per option, with a positive sum")
        if p.ndim != 1 or len(p) not in (j, j + 2):
            raise ValueError("need one probability per option (or a forecast of J + 2 numbers, of which the options are used)")
        p = p[:j]
        if not np.all(np.isfinite(p)) or np.any(p < 0) or p.sum() <= 0:
            raise ValueError("need one non-negative probability per option, with a positive sum")
        return p

    def _option(self, question, answer, mode):
        j = int(question["n_options"])
        answer = self._read_answer(question, answer)
        if answer is None:                                     # the model itself left the menu: the fixed rates choose
            p = self.fixed_rates(question)[:j]
            return int(self.rng.choice(j, p=p / p.sum()))
        if isinstance(answer, int):
            return answer
        p = answer
        if mode == "top":
            return int(np.argmax(p))                           # ties go to the earlier option
        return int(self.rng.choice(j, p=p / p.sum()))

    def answer_call(self, questions, model_answers, mode="draw"):
        """Answers of the simulated user to the questions that an agent asks in one call.

        questions : list of {"n_options": J, "marked": bool}.
        model_answers : for each question, what the language model returned when it played the person: the index of
            the option it clicked (0 is the first option), or its probabilities for the options (a list or an array;
            a forecast of ``J + 2`` numbers as returned by ``prompts.parse_probabilities`` works too, and only its
            options are used), or None / "typed" / "nothing" if it left the menu itself or gave no usable answer.
            If the simulated user stays on the menu, the fixed rates then choose the option.
        mode : what to do with probabilities: "draw" an option from them (a simulated user that stands for a
            population) or take the "top" one (a prediction of one person's click).

        Returns one dict per question: {"outcome": "option" | "typed" | "nothing", "option": index or None,
        "typed_kind": for a typed answer, what it does with the question}. The words of a typed answer are not
        written here; "typed_kind" says which kind to write (see ``typed_kind``).
        """
        if len(questions) != len(model_answers):
            raise ValueError("need one model answer per question")
        if mode not in ("draw", "top"):
            raise ValueError('mode is "draw" or "top"')
        for q, a in zip(questions, model_answers):              # every answer is checked before anything is drawn
            self._read_answer(q, a)
        out = []
        for q, a, d in zip(questions, model_answers, self.menu_decisions(questions)):
            if d == "stay":
                out.append({"outcome": "option", "option": self._option(q, a, mode), "typed_kind": None})
            elif d == TYPED:
                out.append({"outcome": TYPED, "option": None, "typed_kind": self.typed_kind()})
            else:
                out.append({"outcome": NOTHING, "option": None, "typed_kind": None})
        return out

    def typed_kind(self, place=None):
        """Draw what a typed answer does with the question, in the proportions seen in real answers.

        One of "listed" (picks an option in its own words), "amended" (changes an option), "new" (an answer that is
        not on the menu), "asks_back", "hands_over" (leaves the choice to the agent), "elsewhere" (turns to
        something else).
        """
        shares = self.rates.typed_kinds(self.population, place)
        return str(self.rng.choice(TYPED_CODES, p=[shares[c] for c in TYPED_CODES]))
