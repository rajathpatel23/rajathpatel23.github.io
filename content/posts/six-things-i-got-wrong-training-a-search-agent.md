---
title: "Six Things I Got Wrong About Training a Simple Search Agent"
date: 2026-12-19
draft: false
description: "Six things I got wrong training a tiny search agent, and what they taught me about measuring anything."
tags: ["reinforcement-learning", "agents", "llm", "evaluation", "grpo"]
categories: ["Technical"]
showToc: true
TocOpen: false
---

_Six lessons from training a tiny search agent, most of them from predictions I got wrong, and what they taught me about measuring anything._

My AI agent was asked, "What city is the inventor of the Glimmer bell from?" and it scored zero.

I opened the attempt and read the search log. The agent had already found the inventor, Neri Birch, and then
found her city, Cavren. With the answer already in the retrieved text, it searched for "Cavren" once more.
That extra search used the last turn, so it never wrote an answer. The run scored zero because the budget
ran out, even though the log already contained the right city.

That was the first of six things I got wrong while teaching a tiny AI agent to search. Most of them were
beliefs I held without noticing, and I only found them when I wrote a prediction down and then checked it
against the code. Each one came back to the same idea: **an AI agent does exactly what the score says. Most of
the work is finding out what your score really says.**

None of the six are really about AI. They're about measuring things, and anyone who has run a team, a sales
process or a performance review will recognise them.

## The agent, in sixty seconds

My agent answers questions by searching a small set of documents. Given "What city is the inventor of the
Luma compass from?", it can search, read what comes back, search again, and then answer. The answer is
scored: 1 if right, 0 if wrong.

![The smallest agent](/img/posts/six-things/03-smallest-agent.png)

Training is trial and error at scale. The agent tries the same question several times, each attempt is
scored, and it gets nudged toward whatever scored well. Repeat that over many questions and the agent
should learn when to search, what to search for, and when to stop.

![One attempt is a log, and every line has an author](/img/posts/six-things/04-agent-loop.png)

I expected the hard part to be the training algorithm. It wasn't. The hard part was trusting three things,
one after another: the score, the learning, and the fixes. I'll take them in the order I ran into them.

## First, can I trust the score?

The first failures looked like the agent being dumb. None of them were.

### Lesson 1: I mixed up turns and documents

I assumed my agent could search six times: three actions, and two search results each. I only found out I was
wrong when I was asked to predict the number before checking the code.

That's wrong twice over. The agent gets three **turns**, and a turn is something it writes: a search or an
answer. Reading results is free. And a search returns one document, not two. I had multiplied two settings
that have nothing to do with each other.

With three turns, the agent can search twice and then answer. My question needs exactly two searches (who
invented the bell, then where she's from), so the budget has no slack at all. The agent in the opening had
done everything right and then spent its last turn double-checking. It ran out of turns, never answered, and
scored zero for work that was already right.

![Turns are not documents](/img/posts/six-things/06-turns.png)

That wasn't a formatting problem or a knowledge problem. It was a budget problem, and from the score alone it
looked exactly like the agent not knowing.

<details>
<summary>Under the hood</summary>

`max_actions=3` counts model turns; `top_k=1` is documents per search. On
`reward_eval_0` the model retrieved "Neri Birch is from Cavren", then issued `<search>Cavren</search>` on
turn 3 and hit `budget_exhausted`.

</details>

### Lesson 2: I thought a right answer was a right answer

Here was the question: an agent writes `<answer>Orin.</answer>`, with a full stop, and the right answer is
`Orin`. What reward does it get? I said 1, because it's the right answer.

It's 0. My scorer lowercases the answer and tidies the spaces, but it doesn't strip punctuation. `Orin` scores
1; `Orin.` scores 0. A person would accept both. The scorer compares letters. (I never saw this cost me in a
run, but it's the kind of thing that quietly would.)

![The scorer is literal](/img/posts/six-things/07-scorer-literal.png)

Fixing punctuation is easy. The bigger problem is what I chose to score at all: only the **final answer**.
That sounds fair, and it has a blind spot. An agent that searched for exactly the right thing and then
fumbled the last line gets zero. An agent that skipped the work and guessed right would get full marks.

![Only the outcome counts](/img/posts/six-things/08-outcome-only.png)

It's like paying a sales team only on closed deals. The rep who spent months building trust gets nothing if
the client walks away, and the rep whose client was always going to buy collects the full bonus. Paying on
outcomes is simple and hard to game, but it can't tell skill from luck. And all the credit for the earlier
work arrives at once, at the very end.

<details>
<summary>Under the hood</summary>

`score_answer_text("Orin.")` returns 0.0 with gold `Orin`. Only the last `<answer>` is
graded: one rollout wrote `<answer>Pelor.</answer><answer>Pelor</answer>` and scored 1. A reward that
arrives only at the end is a delayed reward; spreading it back over the earlier steps is credit assignment.

</details>

By now I trusted my score more, because I knew where it lied: the budget, the punctuation, the blind spot. So
I moved on to the next question. With an honest score, was the agent actually learning anything?

## Next, is anything actually being learned?

A training run can look busy, with steps ticking by and numbers in the log, and still teach nothing. I found
two ways that happens.

### Lesson 3: Don't train the agent on words it never wrote

An attempt is a log with several authors: my question, the agent's searches, the search engine's replies,
and the agent's answer. Training nudges the agent toward the words in a good attempt. If you treat the whole
log the same, you'd also nudge it toward the search engine's replies, which would teach it to write its own
evidence.

I had this one right on paper, because it's the central idea of the paper I was following. What surprised me
was seeing the failure for real: in one of my runs an attempt typed out a "search result" itself instead of
waiting for the search engine. That is exactly what the training must not reward.

The fix is to train the agent only on the words it wrote. It reads the replies but is never nudged toward
them. This idea, called masking, is at the heart of the Search-R1 paper my project follows.

![Train only what the model wrote](/img/posts/six-things/09-masking.png)

The way I think about it now: the agent shouldn't memorise facts. It should learn **when to look something
up and what to ask for**, and leave the facts to the system built to hold them. It's like judging a
consultant on the analysis they wrote, not on the client's data pasted into the appendix.

<details>
<summary>Under the hood</summary>

Position `i` of the loss predicts token `i+1`, so a position trains only when the next
token belongs to the model. Retrieved spans get label `-100` and drop out of the loss.

</details>

### Lesson 4: A group of attempts that all score the same teaches nothing

Here is how the agent actually learns from a score. It tries a question four times, and each attempt is
compared with the group's average. The attempts that beat the average get pushed up, and the ones below it
get pushed down. One score for a whole attempt, spread across every word in it.

![One reward, many words](/img/posts/six-things/10-credit.png)

Now suppose all four attempts score the same. Nothing is above average, nothing is below, and nothing is
learned. It's like a manager who rates every candidate "meets expectations": the review happened, but it
can't tell you who to promote.

I knew this in theory. What I hadn't expected was how often it happened: two of my six training steps
changed nothing at all, which I only saw in the training log. Ties happen most on questions that are too easy or too hard. If
the agent gets a question right half the time, about 12% of groups tie. At 5% or 95%, about 81% do.

![Groups that tie teach nothing](/img/posts/six-things/11-ties.png)

A paper called DAPO calls the fix "dynamic sampling": throw away groups that tie and sample again. My version
is a simple one: if a group ties, draw a fresh group for the same question, up to a limit. That took my run
from 4 of 6 steps learning something to 6 of 6. It wasn't free. It needed 44 attempts instead of 24, and one
hard question took four tries by itself.

<details>
<summary>Under the hood</summary>

Advantage = reward minus group mean (GRPO also divides by the spread). Equal rewards
give zero advantage and zero gradient. Tie probability for a group of 4 is p^4 + (1-p)^4. My trainer redraws
up to `--max-resamples` times. Steps 2 and 6 recovered on the second draw, step 4 needed four. Accuracy
stayed at 0.50 on four evaluation questions.

</details>

So now I had a score I understood and training steps that actually taught. The remaining failures, like the
over-searching from the first section, were real behaviour problems. This is where I did what I think most engineers
would do. I went looking for published fixes.

## Finally, would a published fix save me?

### Lesson 5: I thought a bonus for tidy answers would help

The agent writes in a fixed format, with tags for thinking, searching and answering. A published study
found that format rewards improve final performance, so I added a small one. Structure should make an agent more
reliable.

In my run, it didn't show up in accuracy. Accuracy ended the same with and without the bonus. When I looked at why, the answer
was obvious in hindsight. My agent already wrote the format correctly three times out of four before
training even started. Its real failure was over-searching, and no amount of reward for neatness fixes that. That doesn't contradict the study, which used much bigger models and datasets than mine. It only says the bonus wasn't what my agent needed.

![Does a format reward help?](/img/posts/six-things/12-format-reward.png)

Worse, the version I ran paid 0.2 for a wrong answer in the right format. That's a reward for a tidy report
with the wrong numbers. My next version pays the bonus only when the answer is right.

![What went wrong in practice](/img/posts/six-things/13-what-went-wrong.png)

<details>
<summary>Under the hood</summary>

Held-out accuracy went 0.75 to 0.50 in both runs; 4 vs 6 of 6 steps updated. One rollout
typed its own `<information>` block and was docked from 1.0 to 0.8. Four evaluation questions, one seed.
Format reward from Jin et al., "An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents" (arXiv 2505.15117).

</details>

### Lesson 6: I predicted a fix would help, and it didn't

The problem looked real. Standard training spreads an attempt's score across all its words, so a long wrong
answer shares the blame among more words and each word gets off lightly. A 200-word wrong answer gets five
times less blame per word than a 40-word one. A paper called Dr. GRPO fixes that by dividing by one fixed
number instead, so every wrong word gets the same blame whatever the length. I read the paper, wrote tests
proving the fix worked mechanically, and predicted it would make my agent better.

It didn't. Accuracy was the same. So I built a tiny simulated agent to test the effect in isolation, and it
showed something I hadn't predicted: with a five-turn budget, the **old** method searched slightly less.

The length rule has two sides. Long wrong answers get less blame per word, which is the bias the paper
removes. But short right answers get **more credit** per word. In an agent with a tight budget, that second
side worked as a free nudge against wasteful searching. Removing the bias was fair in principle, and it took
away a side effect that happened to help me.

![Dr. GRPO: my prediction failed](/img/posts/six-things/14-dr-grpo.png)

That's when the whole project clicked for me. The fix was correct. It just fixed a problem I didn't have.
Every one of the earlier mistakes had been a gap between what I thought my score measured and what it really
measured. This one was the same gap, one level up: between what I thought a fix did and what it actually did
in my setting.

<details>
<summary>Under the hood</summary>

Toy agent: 30 seeds, 300 steps, groups of 8, using the same `group_advantages` and
`clipped_surrogate` as the real trainer. Five turns: accuracy 0.88 vs 0.89, searches per attempt 2.13 vs
2.31. Three turns: identical. The toy has binary rewards, so it doesn't test Dr. GRPO's other change (not
dividing by the reward spread).

</details>

## What I can't claim

This was a few minutes of training on my MacBook laptop: four evaluation questions, one random seed, and a model that
had already learned the format before I started. Accuracy went from 0.75 to 0.50 in every run, which with
four questions is a single question. I can't tell you any method here is better than another.

![What I can't claim](/img/posts/six-things/15-cant-claim.png)

What the runs do show is mechanical: how the agent fails, where the score and my intentions came apart, and
what each fix really does when you look closely. That was the point.

## The habit

If I compress the project into one habit, it's the one that kept catching me out: **write down what you expect
before you look.** I predicted a full stop was harmless and it zeroes the score. I predicted a published fix would help and it didn't. Each time, the gap between my prediction and the
result was the lesson, and it showed up in the attempts themselves, not in the score. When a number surprises
you, don't argue with it and don't blame the agent. Open what actually happened.

Here are the questions I now ask before I trust any score, whether it's measuring an AI agent, a model or a
team.

![A checklist for any agent](/img/posts/six-things/16-checklist.png)

1. Can I say who produced every part of the result, and credit only that?
2. Is the score computed from the agent's own output alone?
3. What does the scorer reward, and what does it quietly punish?
4. What happens when the budget runs out?
5. Will different attempts score differently, or will most reviews say the same thing?
6. Does my evaluation share anything with what I trained on?

An AI agent does exactly what the score says. The score is the part you wrote.

---

## References

- [post-training-roadmap](https://github.com/rajathpatel23/post-training-roadmap). The code, experiments and tests for this post are in `search_r1/`.
- Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei Han. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516), 2025. The agent loop and the masking of retrieved text.
- Bowen Jin, Jinsung Yoon, Priyanka Kargupta, Sercan O. Arik, and Jiawei Han. [An Empirical Study on Reinforcement Learning for Reasoning-Search Interleaved LLM Agents](https://arxiv.org/abs/2505.15117), 2025. The format reward.
- Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, and others. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024. Where GRPO, the group comparison, was introduced.
- Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, and others. [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476), 2025. Dynamic sampling, for groups that tie.
- Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783), 2025. The Dr. GRPO changes.
