# The data files

The files in `data/` hold aggregate counts and a few estimated parameters. They hold no text of any conversation
and no identifier of a person, a session or a question.

## Where the counts come from

The paper studies 21,289 single-choice clarifying questions that AI agents put to 3,281 people in two public logs:

- **developers**: [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) (Baumann et al., COLM 2026), sessions of open-source developers with coding agents,
  January to September 2026: 11,026 questions to 443 people;
- **general_users**: [Agent Arena](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k) (Arena Team et al., arXiv 2612.27331), sessions of the public with a general agent
  whose model is drawn at random, June to December 2026: 10,263 questions to 2,838 people.

The logs themselves are not redistributed here. Get them from their publishers, under their terms.

Each question has one of four outcomes, read from the logs without any coding: the person clicks the **first
option**, clicks **another option**, **types** an answer (in the text field of the question, or as a message in the
conversation after closing the question), or does **nothing**.

What a typed answer does with the question was coded by a language model under a written codebook; see
[codebooks/typed_answers.md](../codebooks/typed_answers.md) for the codes, the second coding and the
agreement. The files `typed_answers.csv` and `three_groups.csv` rest on these codes. The files `answer_rates.csv`
and `call_patterns.csv` do not.

## `answer_rates.csv`

Answers by population, mark and number of options. This is the model-free baseline for shares and probabilities
(the "fixed rates" of the paper) and the source of the menu decision of the menu-first simulated user.

| Column | Meaning |
| --- | --- |
| `population` | `developers` or `general_users` |
| `mark` | whether the agent marked an option as recommended: `none`, `first` (the mark is on the first option) or `later` (on another option) |
| `n_options` | number of options of the question |
| `n_questions` | questions in the cell |
| `click_1` ... `click_6` | questions in which the person clicked the option in that place; empty beyond `n_options` |
| `typed` | questions answered with a typed answer |
| `nothing` | questions without an answer |

The row counts add up to `n_questions`. Cells with fewer than 20 questions are left out, so the file covers 21,251
of the 21,289 questions. Rows with `mark` = `first` or `none` and two to four options give Table 3 of the paper (which leaves out the marked
questions of general users).
`AnswerRates.rates(population, n_options, marked)` turns the counts into rates: it adds the cells `first` and
`later` when `marked` is true and gives every outcome half a count, as the paper does.

The paper's evaluation used rates from the questions outside the calls that it set aside (its 1,200 test calls and
the calls of the condition that shows a person's earlier answers) and without the questions of the person under
test. The file here pools all questions of the cells that it covers.

## `typed_answers.csv`

What typed answers do with the question (Table 4 of the paper), by population and by `place`: `in_the_question`
(text typed into the field of the question) or `after_closing` (a message in the conversation after the question
was closed). `n_texts` is the number of typed answers, and the columns `listed`, `amended`, `new`, `asks_back`,
`hands_over` and `elsewhere` count the six codes. After closing, one message can answer several questions of a
call, and it is counted once per question.

## `three_groups.csv`

All answers in the three groups of the paper: `confirms` (the person takes the agent's first option, by click or
in words), `redirects` (takes another option, amends an option or gives an answer of their own) and `leaves_open`
(asks back, hands the choice over, turns to something else, or gives no answer).

## `call_patterns.csv`

How the questions of one call are answered together, for calls with two or more questions: `all_clicked` (an option
is clicked in every question), `none_clicked`, and `mixed`. Rows with fewer than 20 calls are left out.

## `parameters.json`

- `shared_decision_weight`: the weight *w* of one shared menu decision per call (Section 6.4 and Appendix F of the
  paper), with its 95% interval and the number of calls and people behind it. It was estimated on the calls with
  several questions outside the calls that the paper set aside. It cannot be re-estimated from `call_patterns.csv`, because the estimate
  needs the fixed rates of the questions of each call.
- `smoothing`, `probability_floor`, `correction_penalty`: the constants of the measures.

## Licence and attribution

The files in `data/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They hold counts
and parameters that the authors computed from [SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat), released under the
[Open Data Commons Attribution License (ODC-BY) 1.0](https://opendatacommons.org/licenses/by/1-0/), and from
[Agent Arena](https://huggingface.co/datasets/lmarena-ai/agent-arena-10k), whose user prompts are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The publishers of the logs have not reviewed or endorsed
these files. If you use them, please cite the paper and the two sources.
