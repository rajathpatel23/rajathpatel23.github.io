---
title: "GRPO, from a Reward to a Transformer Weight: My First-Principles Walkthrough"
date: 2026-12-24
draft: false
description: "I understood GRPO's loss before I understood its gradients. A worked journey through group rewards, policy ratios, clipping, KL, the log-softmax Jacobian, and shared transformer weights."
summary: "How does a single reward on a whole response move a transformer weight? I followed that question through GRPO's math, one misconception at a time."
tags: ["reinforcement-learning", "grpo", "llm", "post-training", "pytorch"]
categories: ["Technical", "Tutorial"]
showToc: true
TocOpen: false
math: true
---

Give a model a math problem. It writes several solutions. You score them: correct or incorrect. After enough training, it gets better.

I could describe that loop, and I could calculate the GRPO loss. But one question kept bothering me:

**How does a reward of 1 or 0 on an entire response become a change in one transformer weight?**

The reward doesn't point to a particular token, attention head, or weight. It doesn't say which word was responsible for the answer. Yet after an optimizer step, the probabilities of many words can change.

I wanted to follow that signal all the way through the math. It took a few corrections to my mental model. The important ones weren't arithmetic mistakes; they were distinctions between quantities that looked similar but did very different jobs.

This is the derivation I wish I'd had when I started. I'll use a small, consistent example and finish with a PyTorch gradient check. The point is not to memorize a loss equation. It's to understand where its gradient goes.

## Start with a group, not a token

GRPO (Group Relative Policy Optimization), introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300), replaces PPO's learned value-function critic with a relative comparison of responses to the same prompt.

Take the prompt *What is 6 × 7?* Suppose our rollout policy samples four responses:

| Response | Answer | Outcome reward |
| --- | --- | ---: |
| $o_1$ | 42 | 1 |
| $o_2$ | 41 | 0 |
| $o_3$ | 42 | 1 |
| $o_4$ | 48 | 0 |

The outcome reward $R_i$ grades a **whole response**. GRPO compares rewards within the prompt's group. In the commonly used group-standardized formulation,

$$
A_i = \frac{R_i-\bar R}{\sigma_R}.
$$

Here $\bar R=0.5$ and the population standard deviation is $\sigma_R=0.5$, so:

$$
[A_1,A_2,A_3,A_4]=[+1,-1,+1,-1].
$$

A positive advantage says "better than the others in this group"; a negative advantage says "worse." This is relative, not an absolute definition of good reasoning. And if all rewards tie, we need a convention for the zero standard deviation; mean-centered advantages are then zero.

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 245" width="100%" role="img" aria-labelledby="grpo-group-title">
<title id="grpo-group-title">One prompt produces four complete responses, each with a response-level reward and group advantage</title>
<rect x="268" y="7" width="224" height="46" rx="9" fill="none" stroke="currentColor" stroke-width="1.5"/>
<text x="380" y="26" text-anchor="middle" fill="currentColor" font-size="15" font-weight="600">One prompt</text><text x="380" y="43" text-anchor="middle" fill="currentColor" font-size="13">What is 6 × 7?</text>
<path d="M380 53 V73 M95 73 H665 M95 73 V97 M285 73 V97 M475 73 V97 M665 73 V97" fill="none" stroke="currentColor" stroke-width="1.3"/>
<g fill="none" stroke="currentColor" stroke-width="1.3">
<rect x="12" y="97" width="166" height="108" rx="8"/><rect x="202" y="97" width="166" height="108" rx="8"/><rect x="392" y="97" width="166" height="108" rx="8"/><rect x="582" y="97" width="166" height="108" rx="8"/>
</g>
<g fill="currentColor" text-anchor="middle" font-size="14">
<text x="95" y="119" font-weight="600">Response 1: 42</text><text x="95" y="148">Reward 1</text><text x="95" y="175">Advantage +1</text>
<text x="285" y="119" font-weight="600">Response 2: 41</text><text x="285" y="148">Reward 0</text><text x="285" y="175">Advantage −1</text>
<text x="475" y="119" font-weight="600">Response 3: 42</text><text x="475" y="148">Reward 1</text><text x="475" y="175">Advantage +1</text>
<text x="665" y="119" font-weight="600">Response 4: 48</text><text x="665" y="148">Reward 0</text><text x="665" y="175">Advantage −1</text>
<text x="380" y="233" font-size="12">The comparison is within one prompt's group, not across unrelated prompts.</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">Outcome supervision gives one advantage per response.</figcaption>
</figure>

This part made sense to me. The next part didn't.

**If $A_i$ belongs to the whole response, what determines the gradient for each generated token?**

## My first wrong mental model: reward and probability ratio were the same thing

At one point, I asked whether the reward $R_i$ was the new policy's probability divided by the old policy's probability. That sounded plausible because both quantities occur in the GRPO equation.

But these are two different measurements:

- **Reward $R_i$**: how well the complete response did on the task.
- **Advantage $A_i$**: how that response did relative to the other responses in its group.
- **Ratio $r_{i,t}$**: how the probability of one *sampled token* has changed between the current and rollout policies.

The ratio for the sampled token $a_{i,t}$ at its particular prefix $s_{i,t}$ is

$$
r_{i,t}=\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
{\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})}
=\exp(q_{i,t}-q^{\mathrm{old}}_{i,t}),
$$

where $q_{i,t}=\log\pi_\theta(a_{i,t}\mid s_{i,t})$.

If the old policy gave a sampled token probability $0.40$ and the current policy gives it $0.44$, then $r=1.1$. That is **not** a reward of 1.1. It says the current policy makes this sampled token 10% more likely than the rollout policy did.

Here's the distinction that finally clicked: **a response can have one advantage but many token ratios.** Under this outcome-reward formulation, every generated token receives the same $A_i$, yet each token is evaluated at a different context and can have a different ratio.

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 195" width="100%" role="img" aria-labelledby="grpo-token-title">
<title id="grpo-token-title">One response has one shared advantage but three token ratios and different clipping outcomes</title>
<rect x="12" y="8" width="736" height="43" rx="8" fill="none" stroke="currentColor" stroke-width="1.4"/>
<text x="380" y="34" fill="currentColor" font-size="15" font-weight="600" text-anchor="middle">One response: shared advantage A = +2</text>
<path d="M380 51 V67 M125 67 H635 M125 67 V85 M380 67 V85 M635 67 V85" fill="none" stroke="currentColor" stroke-width="1.2"/>
<g stroke="currentColor" fill="none" stroke-width="1.2"><rect x="13" y="85" width="224" height="87" rx="8"/><rect x="268" y="85" width="224" height="87" rx="8"/><rect x="523" y="85" width="224" height="87" rx="8"/></g>
<g fill="currentColor" font-size="14" text-anchor="middle">
<text x="125" y="107" font-weight="600">Token 1</text><text x="125" y="129">ratio = 1.1</text><text x="125" y="152">policy dL/dq = −2.2</text>
<text x="380" y="107" font-weight="600">Token 2</text><text x="380" y="129">ratio = 1.5</text><text x="380" y="152">policy dL/dq = 0</text>
<text x="635" y="107" font-weight="600">Token 3</text><text x="635" y="129">ratio = 0.9</text><text x="635" y="152">policy dL/dq = −1.8</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">Illustrative ratios with ε = 0.2. Derivatives are per-token, before averaging and without KL.</figcaption>
</figure>

So the shared response signal doesn't imply identical token gradients. I needed to understand why one of those token gradients could be zero.

## My second question: why not keep increasing good tokens?

For a token with advantage $A$ and ratio $r$, GRPO uses a PPO-style clipped policy loss:

$$
L_{\mathrm{policy}}(r,A)=
-\min\left(rA,\operatorname{clip}(r,1-\epsilon,1+\epsilon)A\right).
$$

With $\epsilon=0.2$, the interval is $[0.8,1.2]$.

For a **positive** advantage, say $A=+2$, imagine the token's ratio has grown to $r=1.5$:

$$
L_{\mathrm{policy}}=-\min(1.5\cdot2,1.2\cdot2)
=-\min(3,2.4)=-2.4.
$$

The clipped branch is selected. As long as $r$ stays above $1.2$, this branch is locally constant:

$$
\frac{\partial L_{\mathrm{policy}}}{\partial r}=0.
$$

The opposite case works for **negative** advantage. If $A=-2$ and $r=0.5$:

$$
L_{\mathrm{policy}}=-\min(-1,-1.6)=+1.6,
\qquad \frac{\partial L_{\mathrm{policy}}}{\partial r}=0.
$$

The asymmetry matters: going *outside* the interval is not enough by itself to guarantee zero gradient. The flat branch applies when we have already pushed the sampled-token probability farther in the direction encouraged by the advantage.

| Advantage | Ratio region where policy loss is flat |
| --- | --- |
| $A>0$ | $r>1+\epsilon$ |
| $A<0$ | $r<1-\epsilon$ |

I initially described clipping as preventing the model from deviating too far from the reference policy. That wasn't quite right. **Clipping compares the current policy with the old rollout policy.** An optional KL penalty compares the current policy with a *separate frozen reference model*.

And clipping doesn't freeze a probability. It removes a particular **direct policy-loss gradient contribution** on that branch. More on that shortly.

## From the clipped loss to a log-probability gradient

This was the differentiation step I wanted to work out by hand.

Take an active (non-flat) branch, where:

$$
L_{\mathrm{policy}}=-Ar.
$$

There are two different derivatives, depending on the variable:

$$
\frac{\partial L_{\mathrm{policy}}}{\partial r}=-A.
$$

But the model gives us a current **log probability**, $q$, not a ratio directly. With the old log probability held fixed,

$$
r=\exp(q-q_{\mathrm{old}})
\quad\Rightarrow\quad
\frac{\partial r}{\partial q}=r.
$$

The chain rule gives:

$$
\boxed{\frac{\partial L_{\mathrm{policy}}}{\partial q}
=\frac{\partial L}{\partial r}
\frac{\partial r}{\partial q}
=-Ar.}
$$

That extra $r$ is not optional. The derivative with respect to the ratio is $-A$; the derivative with respect to the **current log probability** is $-Ar$.

For example, with $A=+2$ and $r=1.1$:

$$
\frac{\partial L_{\mathrm{policy}}}{\partial q}=-2(1.1)=-2.2.
$$

If the token is on the flat clipped branch, that policy-loss derivative is instead zero.

## The other path: KL regularization

Three policy names are easy to collapse together, but I now keep them separate:

| Policy | What it does |
| --- | --- |
| $\pi_\theta$ | Current model; receives parameter updates |
| $\pi_{\mathrm{old}}$ | Frozen rollout snapshot for the probability ratio during this update |
| $\pi_{\mathrm{ref}}$ | Frozen baseline for optional KL regularization |

A commonly used *sampled-token* KL estimator is

$$
K=e^\Delta-\Delta-1,
\qquad \Delta=q_{\mathrm{ref}}-q.
$$

Its value for one sampled token isn't the complete KL across the vocabulary. Its expectation over tokens sampled from the current policy equals $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$; using stale rollout samples without correction complicates that interpretation.

If we include $L_{\mathrm{KL}}=\beta K$, then:

$$
\frac{\partial K}{\partial \Delta}=e^\Delta-1,
\qquad \frac{\partial\Delta}{\partial q}=-1,
$$

and hence

$$
\boxed{\frac{\partial L_{\mathrm{KL}}}{\partial q}=\beta(1-e^\Delta).}
$$

So, on an active policy branch, the *combined* local derivative is

$$
\boxed{\frac{\partial L}{\partial q}
=-Ar+\beta(1-e^\Delta).}
$$

On a flat clipped policy branch, it is just $\beta(1-e^\Delta)$.

This resolved another puzzle: **a token whose clipped policy-loss gradient is zero can still contribute a KL gradient**, if $\beta>0$.

As a numeric check, with $A=+2$, $r=1.1$, $\beta=0.2$, and $\Delta=0.5$:

$$
\frac{\partial L}{\partial q}
=-2(1.1)+0.2(1-e^{0.5})
\approx -2.329744.
$$

The policy and KL paths meet at the current token log probability. Now what?

## The part I really wanted: the log-softmax Jacobian

A transformer computes vocabulary logits $z_1,\ldots,z_V$. The log probability of the sampled token $a$ is

$$
q=\log p_a
=z_a-\log\sum_{k=1}^{V}e^{z_k}.
$$

Differentiating with respect to any vocabulary logit $z_j$:

$$
\boxed{\frac{\partial q}{\partial z_j}
=\mathbf{1}[j=a]-p_j.}
$$

For the sampled token's own logit, the derivative is $1-p_a$. For another token's logit, it is $-p_j$.

This was a useful surprise: **we only sample one token, but its log probability depends on *all* vocabulary logits through the softmax denominator.**

If $p=[0.44,0.56]$ and token 0 was sampled, the relevant log-softmax Jacobian row is

$$
\frac{\partial q}{\partial\mathbf z}=[0.56,-0.56].
$$

Multiply by our GRPO upstream derivative:

$$
\nabla_{\mathbf z}L
\approx-2.329744[0.56,-0.56]
=[-1.304657,+1.304657].
$$

Gradient descent locally encourages the sampled logit upward and the competing logit downward. This is a gradient for one token position and one simplified two-token vocabulary; real transformers use a much larger vocabulary and accumulate signals across positions.

## One last Jacobian: into shared model weights

Suppose the transformer's hidden state at a position is $\mathbf h$, and an output projection gives the logits:

$$
\mathbf z=W\mathbf h+\mathbf b.
$$

The gradient with respect to this weight matrix is the **outer product**

$$
\boxed{\nabla_W L=(\nabla_{\mathbf z}L)\,\mathbf h^\top.}
$$

For example, if

$$
\nabla_{\mathbf z}L=
\begin{bmatrix}-0.4\\+0.4\end{bmatrix},
\qquad
\mathbf h=\begin{bmatrix}2\\3\end{bmatrix},
$$

then

$$
\nabla_W L=
\begin{bmatrix}
-0.8&-1.2\\
+0.8&+1.2
\end{bmatrix}.
$$

The same $W$ is used at many token positions. Each position contributes an outer product; those contributions **sum into the same parameter gradient** (with masking and loss-reduction weights accounted for):

$$
\boxed{\nabla_W L=\sum_{i,t}
(\nabla_{\mathbf z_{i,t}}L)\mathbf h_{i,t}^\top.}
$$

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 246" width="100%" role="img" aria-labelledby="grpo-backward-title">
<title id="grpo-backward-title">Backward chain from response-level advantage and policy ratio to shared transformer weight gradients</title>
<g fill="none" stroke="currentColor" stroke-width="1.3">
<rect x="7" y="12" width="141" height="65" rx="8"/><rect x="159" y="12" width="141" height="65" rx="8"/><rect x="311" y="12" width="141" height="65" rx="8"/><rect x="463" y="12" width="141" height="65" rx="8"/><rect x="615" y="12" width="138" height="65" rx="8"/>
<path d="M148 45 H159 M300 45 H311 M452 45 H463 M604 45 H615" />
</g>
<g font-size="13" text-anchor="middle" fill="currentColor">
<text x="77" y="36" font-weight="600">Reward</text><text x="77" y="53">Advantage A</text>
<text x="229" y="36" font-weight="600">Token loss</text><text x="229" y="53">ratio + KL</text>
<text x="381" y="36" font-weight="600">Log prob q</text><text x="381" y="53">dL/dq</text>
<text x="533" y="36" font-weight="600">Logits z</text><text x="533" y="53">log-softmax</text>
<text x="684" y="36" font-weight="600">Weights W</text><text x="684" y="53">outer product</text>
<text x="380" y="106" font-size="13">During backpropagation, gradients flow from right to left.</text>
</g>
<path d="M684 115 V143 H77 V115" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="5 5"/>
<g fill="none" stroke="currentColor" stroke-width="1.3"><rect x="76" y="160" width="270" height="63" rx="8"/><rect x="414" y="160" width="270" height="63" rx="8"/></g>
<g fill="currentColor" text-anchor="middle" font-size="14">
<text x="211" y="185" font-weight="600">Token 1 contribution</text><text x="211" y="205">g₁ h₁ᵀ</text>
<text x="549" y="185" font-weight="600">Token 2 contribution</text><text x="549" y="205">g₂ h₂ᵀ</text>
<text x="380" y="198" font-size="22">+</text>
<text x="380" y="238" font-size="12">Both contributions update the same W.</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">One model, many token-level contributions to the shared parameter gradient.</figcaption>
</figure>

This answered my final misconception: I had briefly assumed that if one token's gradient was zero, the shared weight gradient must be zero too.

Not so. If token 2 contributes zero but token 1 contributes a nonzero gradient, $W$ still updates. Because $W$ is shared, the probability of token 2 **may change** after that update even though token 2 contributed no direct policy gradient.

And the output layer isn't the end of the backward pass:

$$
\nabla_{\mathbf h}L=W^\top\nabla_{\mathbf z}L.
$$

That gradient continues through the earlier transformer layers. Now the route from reward to parameters is complete.

## Checking the chain with PyTorch

I don't want to trust the handwritten derivative alone. Here's a minimal check using a two-token vocabulary, a positive advantage, an active policy branch, and KL regularization. It deliberately isolates one token position; it isn't a complete rollout trainer.

~~~python
import math
import torch
import torch.nn.functional as F

dtype = torch.float64

# Trainable logits: p(sampled token 0) = 0.44
logits = torch.tensor(
    [math.log(0.44), math.log(0.56)],
    dtype=dtype,
    requires_grad=True,
)

q = F.log_softmax(logits, dim=0)[0]
q.retain_grad()

# Old/ref probabilities are fixed for this update
q_old = torch.tensor(math.log(0.40), dtype=dtype)
q_ref = torch.tensor(math.log(0.44) + 0.5, dtype=dtype)

A, eps, beta = 2.0, 0.2, 0.2
r = torch.exp(q - q_old)
policy_loss = -torch.minimum(
    r * A,
    r.clamp(1 - eps, 1 + eps) * A,
)

delta = q_ref - q
kl = torch.exp(delta) - delta - 1
loss = policy_loss + beta * kl

loss.backward()

manual_dq = -A * r.item() + beta * (1 - math.exp(delta.item()))
manual_dz = torch.tensor(
    [1 - 0.44, -0.56], dtype=dtype
) * manual_dq

print("dL/dq (manual):", manual_dq)
print("dL/dq (autograd):", q.grad.item())
print("dL/dz (manual):", manual_dz.tolist())
print("dL/dz (autograd):", logits.grad.tolist())

assert abs(q.grad.item() - manual_dq) < 1e-10
assert torch.allclose(logits.grad, manual_dz, atol=1e-10)
~~~

Both paths should agree: $dL/dq\approx-2.329744$ and $dL/d\mathbf z\approx[-1.304657,+1.304657]$.

In a real GRPO implementation, we must additionally generate grouped responses, calculate rewards, mask non-completion tokens, choose a loss reduction, and let gradients flow through the full network. A notable implementation detail is that the original GRPO response-level reduction and later token-level variants (including DAPO-style reductions) weight variable-length responses differently. This matters enough that I would always specify the reduction when discussing "the GRPO loss."

## The mental model I'm keeping

I started out able to *calculate* the GRPO objective, but not yet able to explain how it trained a transformer. The biggest improvement came from separating the meanings of variables instead of trying to memorize an equation.

**Reward** evaluates a whole response. **Advantage** compares responses within a group. **Probability ratio** measures how the current policy has changed at a sampled token. **Clipping** limits the incentive to push further in a favorable direction. **Optional KL regularization** discourages drift from a reference model. And **the chain rule** carries that combined signal through log probabilities, logits, and shared weights.

The full story fits into one chain:

$$
\boxed{
R_i\ \rightarrow\ A_i\ \rightarrow\ L_{i,t}\
\rightarrow\ \frac{\partial L}{\partial q_{i,t}}\
\rightarrow\ \nabla_{\mathbf z_{i,t}}L\
\rightarrow\ \nabla_\theta L
}
$$

A reward never has to tell the optimizer which weight to move. It has to define a learning signal whose derivative can travel through the model.

That's what I wanted to understand. Next I'd like to implement a small end-to-end training step and study what changes when rewards tie, completions have different lengths, clipping activates, or KL is switched off.

---

### References

- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024.
- Hugging Face, [TRL GRPO Trainer documentation](https://huggingface.co/docs/trl/grpo_trainer).
- Nathan Lambert, [Reinforcement Learning and Post-Training](https://rlhfbook.com/).
