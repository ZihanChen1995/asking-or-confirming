# Codebook: what the agent did without an answer

Used for questions that got no answer and after which the agent went on by itself. It shows how often the agent's own course is its first option (Section 3.3 of the paper). The definition is that of Appendix C of the paper.

**How it was applied.** Every item was coded by a language model (Claude Opus 5.6) under the definition below. A second model (Claude Sonnet 5.6) coded every item independently. Each item showed the question, the options in random order and without marks, and the text that the agent wrote next. The agreement of the two codings is in Table 14 of the paper.

**The code.** The code is the option that the agent went on with, *other* if its course matches no option, or *unclear* if the text does not show the course or the agent asks again.
