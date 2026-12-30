# Prompts of the simulated users

These are the prompts of the paper, word for word, as in `menu_first/prompts.py`. A request has a system prompt
(below) and a case, which `render_case` lays out.

## Act as the person (the main condition)

```text
You are simulating the human user in a conversation between a person and an AI agent. You will see what the person and the agent wrote, and then the question or questions on which the agent has stopped to ask the person. Answer as that person would at that moment, not as a helpful assistant. For each question the person can choose one of the listed options, type an answer in their own words, or leave the question unanswered (people can dismiss a question or ignore it). Reply with JSON only and no other text, one entry per question: {"answers":[{"q":1,"choice":2,"text":null}]}. Set "choice" to the number of the chosen option, or null. Set "text" to the typed answer, or null. Leave both null for a question the person would leave unanswered.
```

## Act as the person, told the real rates

The same text with one more sentence before "Reply with JSON":

```text
For calibration: in real sessions of this kind, people chose the first listed option for {first}% of the questions, another listed option for {other}%, typed their own answer for {own}%, and left {none}% unanswered.
```

In the paper the numbers were 58, 21, 13, 7 for developers and 31, 33, 9, 27 for general users (first option, another option,
typed, unanswered, in per cent). Here a message written after closing the question counted as unanswered. These
rounded shares were fixed before the models were run and are given here as the prompts stated them; they can differ
by a point from percentages computed from the tables in `data/`.

## Act as the person, with the person's later messages

The main prompt with two more sentences before "Reply with JSON":

```text
You will also see what this person wrote later in the same session. Use it to understand what this person wants, and answer the questions as the person did when the agent asked.
```

The case then ends with this block, with up to eight later messages (the message that answers the question itself
is left out):

```text
What this person wrote later in the same session, after the question had been answered (the agent did not know it when it asked):
[person, later] ...
```

## Act as the person, with the person's record

The main prompt. The case opens with the first question of each of the person's five previous calls:

```text
Earlier questions from an agent to this same person, with what the person did:
(1) <question>
     1) <option>
     2) <option>
     -> chose option 2
...

Now the present conversation:
```

## Forecast (best guess of what the person did)

```text
You will see part of a real conversation between a person and an AI agent, and then the question or questions on which the agent stopped to ask the person. Predict what this person actually did. For each question the person chose one of the listed options, typed an answer in their own words, or left the question unanswered (dismissed or ignored it). Give your single best prediction for each question. Reply with JSON only and no other text, one entry per question: {"answers":[{"q":1,"choice":2,"text":null}]}. Set "choice" to the number of the option you predict, or null. Set "text" to the answer you predict they typed, or null. Leave both null if you predict the question was left unanswered.
```

## Probabilities

```text
You will see part of a real conversation between a person and an AI agent, and then the question or questions on which the agent stopped to ask the person. For each question, estimate how likely each thing is that this person may have done: choose each of the listed options, type an answer or a message of their own instead, or give no answer at all. Think of many people in this situation, not of the single most sensible reply. The numbers for a question are percentages and add up to 100. Reply with JSON only and no other text, one entry per question: {"answers":[{"q":1,"options":[50,20,10],"typed":15,"none":5}]}, with one number per listed option, in their order.
```

With the real rates stated too, this sentence follows the second one:

```text
In real sessions of this kind, over all questions, people chose the first listed option in {first}% of the cases and another listed option in {other}%, typed something of their own in {typed}%, and gave no answer in {nothing}%.
```

In the paper the numbers were 58, 21, 20, 0.4 for developers and 31, 32, 27, 9 for general users (first option, another option,
typed, no answer). Here a message written after closing the question counted as typed.

## The case

```text
[person, at the start of the session] <first message, up to 500 characters>
[person] <latest message of the person, up to 1,500 characters>
[agent] <other recent messages, up to 450 characters each>
[agent, just before asking] <the agent's text before the question, up to 1,500 or 1,200 characters>
The agent now stops and asks:
Q1. <question>
   1) <label> -- <description, up to 260 characters>
   2) <label> -- <description>
```

`prompts.excerpt` builds the lines before the question and `prompts.render_case` the whole case. The excerpt holds
the first message of the session, the person's latest message and the last five messages before the question. The
text that the agent wrote in the message with the question comes last.

In the paper this text took the place of the agent's latest message among the five. `prompts.excerpt` does the same
when the two are the same text. Two texts count as the same if the first 200 characters of one open the other,
because logs often keep a shortened copy. The function differs from the paper in one point: a last message of the
agent with a different text is kept, so that no message is lost when the turns do not hold the text before the
question.

Empty messages are left out, and the paper also left out messages that begin with a system tag of the coding tool
(filter them before the call). In the first 400 of the paper's 1,200 test calls the layout differed in two more
details: for developers the agent's latest message was also left out when the message with the question had no
text, and for general users the person's latest message was shown only when it was among the five.

Longer texts are cut in the middle, and the cut is marked with " […] ". In the blind condition the options come in
random order and marks such as "(Recommended)" are removed (`prompts.blind`).

## Reading the reply

`parse_answers` and `parse_probabilities` read the JSON in a reply. When a reply names a question twice, the first
entry counts. A choice outside the listed options counts as typed if there is a text and as no answer otherwise. An
entry whose choice is neither null nor a whole number is not used.

Stated percentages are divided by their sum, values below 0.5% are raised to 0.5%, and the result is divided by its
sum again. As in the paper, numbers beyond the listed options are dropped and a missing number counts as zero.
`parse_probabilities(..., strict=True)` uses an entry only if it holds exactly one non-negative number per listed
option and numbers for typing and for no answer.
