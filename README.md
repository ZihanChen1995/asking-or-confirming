# Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions

**Zihan Chen**<sup>1</sup>, **Di Zhu**<sup>1</sup>, **Zixuan Li**<sup>2</sup>, **Lei Nico Zheng**<sup>3</sup>

<sup>1</sup> Stevens Institute of Technology &nbsp;·&nbsp; <sup>2</sup> Columbia University &nbsp;·&nbsp; <sup>3</sup> University of Massachusetts Boston

[![arXiv](https://img.shields.io/badge/arXiv-2612.49042-b31b1b.svg)](https://arxiv.org/abs/2612.49042)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](#license)
![Needs](https://img.shields.io/badge/needs-numpy%20%7C%20scipy-green.svg)

**Paper:** <https://arxiv.org/abs/2612.49042> &nbsp;|&nbsp; **Answer rates:** [data/](data/) &nbsp;|&nbsp;
**Start:** [two minutes, no model needed](#quick-start-two-minutes-no-model-needed)

> **When an AI agent stops to ask a multiple-choice question, people often leave the menu.**
> **Simulated users almost never do.**
> What looks like a simulated user siding with the agent is mostly a user who never walks away.

AI agents built on large language models (LLMs) stop to ask clarifying questions, often as a menu of options that
the agent writes itself. Benchmarks and training pipelines for such agents answer these questions with an LLM that
plays the user. This repository holds the answer rates of real people, a reference implementation of the paper's
measures, and a simulated user that decides about the menu first. They come from a study of **21,289 questions**
that agents put to **3,281 people** in two public logs (developers who work with coding agents, and general users
of an agent platform), and of what four language models answer in the place of the same people.

![What comes back when an agent asks: people and three simulated users](docs/figures/outcomes.png)

## Key findings

1. **People do more than confirm.** Developers take the agent's first option in 59% of the questions, answer
   something else in 31% and leave 10% open. For general users the three shares are 33%, 46% and 21%.
2. **Simulated users stay on the menu.** On the questions put to simulated users, developers typed an answer or gave
   none in 17% and general users in 34%. Three Claude models that act as the user do so in at most 4%, even when
   they are told how often people do. This accounts for most of their surplus of first options: 11.7 of 12.3 points
   among developers and 15.2 of 18.1 among general users (Claude Opus 5.6). Once on the menu, Opus takes the first
   option about as often as people.
3. **Click by click, a rule that reads nothing is hard to beat.** In the paper's test questions, always taking the
   first option reproduces 75% of the developers' clicks and 49% of the general users' clicks. Opus reproduces 75%
   and 54%.
4. **Decide about the menu first.** A simulated user that takes the decision to leave from counted answer rates, and
   only the option from the model, comes within 4.6 and 4.2 points of the people's shares, down from 15.6 and 30.9.
   People take the menu decision mostly once for all questions that are asked together.
5. **Ask for probabilities, not for a best guess.** The probabilities that Opus states predict which option a person
   takes better than fixed answer rates do, and they rank which interruptions will bring back an answer other than
   the agent's first proposal.

For builders of benchmarks this suggests two habits: give the simulated user two decisions, and report every result
next to two baselines that need no model, the **first-option rule** and **fixed answer rates**.

### Results at a glance

| | Developers | General users |
| --- | --- | --- |
| Questions, people | 11,026, 443 | 10,263, 2,838 |
| People: confirm / redirect / leave open | 59% / 31% / 10% | 33% / 46% / 21% |
| People leave the menu (test questions) | 17% | 34% |
| Three Claude models leave the menu | at most 2% | at most 4% |
| Surplus of first options, Opus 5.6 (points) | 12.3 | 18.1 |
| &nbsp;&nbsp;of which from staying on the menu | 11.7 | 15.2 |
| Same option as the person (test questions): Opus 5.6 / first-option rule | 75% / 75% | 54% / 49% |
| Distance from the people's shares, one answer of Opus (points) | 15.6 | 30.9 |
| &nbsp;&nbsp;with the menu decision from fixed rates | 4.6 | 4.2 |
| &nbsp;&nbsp;fixed rates alone, no model | 4.7 | 3.5 |
| Weight of one shared menu decision per call | 0.57 | 0.79 |

The simulated users were Claude Haiku 5.5, Claude Sonnet 5.6 and Claude Opus 5.6 on 1,200 calls, and GPT-6.3 on 200
of them. Distances are total variation distances between the shares of the four outcomes (first option, another
option, typed, nothing).

## What is in this repository

| Path | Contents |
| --- | --- |
| [data/](data/) | Counts of real answers by population, mark and number of options (the fixed rates), what typed answers do, the three groups, and how the questions of one call are answered together. Aggregates only: no text and no identifiers. See [docs/DATA.md](docs/DATA.md). |
| [menu_first/rates.py](menu_first/rates.py) | Loads the counts and returns the fixed rates for a question. |
| [menu_first/simulator.py](menu_first/simulator.py) | `MenuFirstUser`: the menu decision from fixed rates, shared across the questions of a call, then the option from your model. |
| [menu_first/scoring.py](menu_first/scoring.py) | The measures of the paper, with the equation numbers in the docstrings: the split of the surplus into two decisions, first-option skill, total variation, the log gain and its three parts, the correction with four numbers, the menu-first forecast, the two-answer estimate, the shared draw. The functions check their inputs. |
| [menu_first/prompts.py](menu_first/prompts.py) | The prompts of the simulated users word for word, the layout of a case, and the reading of a reply (as in the paper, or strict). Also in [docs/PROMPTS.md](docs/PROMPTS.md). |
| [codebooks/](codebooks/) | The three codebooks (typed answers, the agent's course without an answer, what a question asks for), as in Appendix C of the paper. |
| [examples/](examples/) | A quick start and a worked example on synthetic answers. |
| [tests/](tests/) | Tests of the tables against the paper, of every identity, of the simulated user, and of malformed input. |

## Quick start (two minutes, no model needed)

```bash
git clone https://github.com/ZihanChen1995/asking-or-confirming.git
cd asking-or-confirming
pip install -r requirements.txt
python tests/test_menu_first.py          # 18 tests
python examples/quickstart.py            # the baselines, the simulated user, a prompt and a reply
python examples/score_a_simulator.py     # the measures on synthetic answers
```

Tested with Python 3.10, numpy 1.23 and scipy 1.10. The package itself needs numpy; `scoring.fit_correction` and
its test also need scipy.

### The two baselines

```python
from menu_first import AnswerRates, first_option_rule

rates = AnswerRates()
b = rates.rates("developers", n_options=3, marked=True)   # options 1 to 3, then typed, then nothing
click = first_option_rule(3)                              # always option 1 (index 0)
```

### A simulated user that decides about the menu first

```python
from menu_first import MenuFirstUser

user = MenuFirstUser("general_users", seed=4)
call = [{"n_options": 3, "marked": False}, {"n_options": 4, "marked": False}]   # two questions asked together
model_answers = [0, [0.50, 0.25, 0.15, 0.10]]     # what your model returned: a click, or probabilities for the options
answers = user.answer_call(call, model_answers, mode="draw")
# [{'outcome': 'option', 'option': 0, 'typed_kind': None}, {'outcome': 'typed', 'option': None, 'typed_kind': 'asks_back'}]
```

`MenuFirstUser` does not call a model. Ask your model with the prompts in `menu_first/prompts.py` (or your own),
read its reply with `prompts.parse_answers` or `prompts.parse_probabilities`, and pass the result. The readers
return `None` for a question without a usable answer, and `MenuFirstUser` then draws the option from the fixed rates
if the simulated user stays on the menu, so count or set aside unreadable replies before the call. Use `mode="top"`
when the simulated user stands for one person whose click you want to predict, and `mode="draw"` when it stands for
a population. For a typed answer, `typed_kind` says what the answer should do with the question (amend an option,
give a new answer, ask back, ...); writing its words is up to you.

### Score a simulated user on your own log

```python
from menu_first import scoring

# outcomes are indices: 0 .. J-1 for a click on that option, J for a typed answer, J + 1 for no answer
split = scoring.split_surplus(sim_clicked, sim_first, human_clicked, human_first)     # Equations 1 and 6
same, rule, n = scoring.agreement(sim_outcomes, human_outcomes, n_options)            # against the first-option rule
skill = scoring.first_option_skill(same, rule)                                        # Equation 2
parts = scoring.log_gain_parts(forecasts, fixed_rates, human_outcomes, n_options)     # Equation 7
```

## What you can and cannot reproduce from here

- **From this repository alone:** Tables 3 and 4 of the paper and the shares of the three groups (from `data/`), and
  every identity behind the measures (`tests/`).
- **With the two logs and a model:** the comparison of simulated users with people (Sections 5 and 6 of the paper):
  the shares of the four outcomes, the split of the surplus, single clicks against the first-option rule, the
  forecasts with their log gain and correction, the menu-first simulated user and the shared decision. The logs
  are public but are not redistributed here: [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat)
  (Baumann et al., COLM 2026) and [Agent Arena](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k) (Arena
  Team et al., arXiv 2612.27331). Draw calls, lay out each case with `prompts.excerpt` and `prompts.render_case`,
  ask a model with the prompts in `prompts.py`, read the replies with `prompts.parse_answers` and
  `prompts.parse_probabilities`, and score with `scoring.py`.
- **Not in this repository:** the scripts that extract the questions from the two logs and draw the calls, the
  coding of typed answers (the codebooks are here), the classifier that the forecasts are compared with, and the
  computation of the intervals. The paper describes them.

## Build on it

- **Report the two baselines.** For single clicks, compare your simulated user with the first-option rule. For
  shares and probabilities, compare it with the fixed rates in `data/answer_rates.csv`. On menus with a marked
  option the rule alone reproduces 86% of the developers' clicks in the paper's test questions, and 82% over all
  questions in `data/answer_rates.csv`.
- **Replace the first decision of your simulator.** Wrap any LLM-based user with `MenuFirstUser`, or count rates on
  your own log and pass them as an `AnswerRates` folder with the same three files.
- **Check where your simulator's cooperation comes from.** `split_surplus` separates staying on the menu from the
  choice on it, in both orders.
- **Correct forecasts with a few real answers.** `fit_correction` fits four numbers; in the paper the answers to 40
  calls were enough to beat the fixed rates in more than nine of ten random splits.

## Scope

The answer rates come from two settings in 2026: developers who work mostly with one family of coding agents, and
general users of a platform on which agents are compared. Other products will have other rates, and the measures
here can be computed from any log that keeps the options and the answer. The simulated users were three models of
one provider on all calls and one model of a second provider on a part of them. The codes of typed answers were
assigned by a language model under a written codebook ([codebooks/](codebooks/)).

## Citation

If you use this code or these tables, please cite:

```bibtex
@article{chen2026asking,
  title   = {Asking or Confirming? How People and Simulated Users Answer {AI} Agents' Clarifying Questions},
  author  = {Chen, Zihan and Zhu, Di and Li, Zixuan and Zheng, Lei Nico},
  journal = {arXiv preprint arXiv:2612.49042},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.49042}
}
```

Please also cite the two logs behind the answer rates: Baumann et al., *SWE-chat: Coding Agent Interactions From
Real Users in the Wild* (COLM 2026; [dataset](https://huggingface.co/datasets/SALT-NLP/SWE-chat)), and Arena Team
et al., *Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation*
([arXiv:2612.27331](https://arxiv.org/abs/2612.27331); [dataset](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k)).

## License

Code: MIT (see [LICENSE](LICENSE)). The tables in `data/`, the prompts, the codebooks and the figures:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The tables in `data/` are counts that the authors computed from two public logs:
[SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat), released under the
[Open Data Commons Attribution License (ODC-BY) 1.0](https://opendatacommons.org/licenses/by/1-0/), and
[Agent Arena](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k), whose user prompts are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The logs are separate releases and are not
redistributed here; their publishers have not reviewed or endorsed these tables.

**Keywords:** clarifying questions, clarification seeking, LLM agents, coding agents, user simulation, simulated
users, assistant bias, human-in-the-loop, underspecification, agent evaluation.
