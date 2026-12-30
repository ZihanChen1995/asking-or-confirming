"""Fixed answer rates: how often people take each outcome of a multiple-choice clarifying question.

The counts in ``data/answer_rates.csv`` come from 21,289 questions that AI agents put to real people in two public
logs (developers who work with coding agents, and general users of an agent platform). They are the model-free
baseline of the paper for shares and probabilities, and the source of the menu decision of the menu-first simulated
user.

An outcome vector for a question with ``J`` options has ``J + 2`` entries: one per option in the order shown, then
"typed" (the person typed an answer of their own), then "nothing" (the person gave no answer).
"""
import csv
import json
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data")
POPULATIONS = ("developers", "general_users")
TYPED_CODES = ("listed", "amended", "new", "asks_back", "hands_over", "elsewhere")
PLACES = ("in_the_question", "after_closing")


class AnswerRates:
    """Counts of answers by population, mark and number of options, with the rates derived from them."""

    def __init__(self, data_dir=None):
        data_dir = data_dir or DATA_DIR
        self._cells = {}
        with open(os.path.join(data_dir, "answer_rates.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                n = int(r["n_options"])
                counts = [int(r[f"click_{k + 1}"]) for k in range(n)] + [int(r["typed"]), int(r["nothing"])]
                if sum(counts) != int(r["n_questions"]):
                    raise ValueError("counts do not add up in the row %r" % (r,))
                self._cells[(r["population"], r["mark"], n)] = np.array(counts, dtype=float)
        self._typed = {}
        with open(os.path.join(data_dir, "typed_answers.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self._typed[(r["population"], r["place"])] = np.array([int(r[c]) for c in TYPED_CODES], dtype=float)
        with open(os.path.join(data_dir, "parameters.json"), encoding="utf-8") as f:
            self._parameters = json.load(f)

    def cells(self):
        """The available cells as (population, mark, number of options), mark being "none", "first" or "later"."""
        return sorted(self._cells)

    def counts(self, population, n_options, marked):
        """Counts of the ``n_options + 2`` outcomes.

        ``marked`` is True or False (is any option marked as recommended, as in the paper's fixed rates), or one of
        "none", "first", "later" for the place of the mark.
        """
        if population not in POPULATIONS:
            raise ValueError("population must be one of %s" % (POPULATIONS,))
        if isinstance(marked, str) and marked in ("none", "first", "later"):
            marks = [marked]
        elif isinstance(marked, (bool, np.bool_)):
            marks = ["first", "later"] if marked else ["none"]
        else:
            raise ValueError('marked is True, False, "none", "first" or "later", not %r' % (marked,))
        found = [self._cells[(population, m, n_options)] for m in marks if (population, m, n_options) in self._cells]
        if not found:
            have = [c for c in self.cells() if c[0] == population]
            raise KeyError("no counts for %s, marked=%r, %d options; available cells: %s" % (population, marked, n_options, have))
        return np.sum(found, axis=0)

    def rates(self, population, n_options, marked, added=None):
        """Fixed rates: the shares of the outcomes, with ``added`` counts given to every outcome (default 0.5)."""
        if added is None:
            added = self._parameters["smoothing"]["count_added_to_every_outcome"]
        c = self.counts(population, n_options, marked) + added
        return c / c.sum()

    def stay_rate(self, population, n_options, marked):
        """The chance that a person clicks one of the options at all."""
        return float(self.rates(population, n_options, marked)[:n_options].sum())

    def typed_kinds(self, population, place=None):
        """What typed answers do with the question: shares of the six codes, as a dict.

        ``place`` is "in_the_question" (text typed into the field of the question), "after_closing" (a message in
        the conversation after the question was closed), or None for both together.
        """
        places = PLACES if place is None else (place,)
        c = np.sum([self._typed[(population, p)] for p in places], axis=0)
        return dict(zip(TYPED_CODES, (c / c.sum()).tolist()))

    def shared_weight(self, population):
        """The weight w of one shared menu decision per call (Section 6.4 and Appendix F of the paper)."""
        return float(self._parameters["shared_decision_weight"][population]["w"])


def first_option_rule(n_options):
    """The model-free baseline for a single click: always take the first option. Returns its index (0)."""
    if n_options < 1:
        raise ValueError("a question needs at least one option")
    return 0
