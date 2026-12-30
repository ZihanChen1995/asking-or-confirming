# Codebook: what a typed answer does with the question

Used for every answer that a person typed instead of clicking an option: text typed into the field of the question, and a message written in the conversation after the question was closed. The six codes are the columns of `data/typed_answers.csv` and of Table 4 of the paper. The definitions are those of Appendix C of the paper.

**How it was applied.** Every item was coded by a language model (Claude Opus 5.6) under the definitions below. A second model (Claude Sonnet 5.6) coded 1,200 randomly drawn texts independently; the comparison covers the 1,123 of them that enter the results with the same text. Each item showed the question, its options in random order and without marks, and the text that the person typed, in the original language. The agreement of the two codings is in Table 14 of the paper.

**The six codes and the three groups of the paper.**

| Code | Name in the data | Definition | Group |
| --- | --- | --- | --- |
| Listed | `listed` | The text picks one of the options as it stands, in the person's own words. The option is recorded. | confirms if the option is the first one, redirects otherwise |
| Amended | `amended` | It starts from an option but changes it, combines it with another, or adds a condition or a detail that the option did not contain. | redirects |
| New | `new` | It answers the question with something that none of the options says. | redirects |
| Asks back | `asks_back` | It does not decide yet. It asks something, wants an explanation, or doubts the premise of the question. | leaves open |
| Hands over | `hands_over` | It leaves the choice to the agent. | leaves open |
| Elsewhere | `elsewhere` | It does not answer the question. It turns to something else or gives another instruction. | leaves open |

A text that answers the question and adds other instructions is coded by its answer. An answer that names an option by its number or place ("the second one") is matched to the order that the person saw. When one message followed a closed call with several questions, it was read against each question separately. Messages that a program had generated, such as the notice of an interruption, do not count as typed.
