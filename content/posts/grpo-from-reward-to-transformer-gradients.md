---
title: "GRPO - backwards"
date: 2026-12-24
draft: false
description: "A reward of 1 or 0 grades a whole response. This post follows that score through advantages, token ratios, clipping, KL, logits, and weights."
summary: "How does a 1 or 0 on a whole response change a transformer weight? One example, from the score to the gradient."
tags: ["reinforcement-learning", "grpo", "llm", "post-training", "pytorch"]
categories: ["Technical", "Tutorial"]
showToc: true
TocOpen: false
math: true
---

Give a model a math problem. It writes several solutions. You score each one correct or incorrect. After enough training, it gets better.

I can write the GRPO loss. What I wanted to explain was the next step:

**How does a reward of 1 or 0 on an entire response become a change in one transformer weight?**

The reward never names a token or a weight. After one weight update, many token probabilities can still change. I'll follow that score through one example.

$$
R_i \rightarrow A_i \rightarrow L_{i,t} \rightarrow \frac{\partial L}{\partial q_{i,t}} \rightarrow \nabla_{\mathbf z_{i,t}} L \rightarrow \nabla_{\theta} L
$$

Reward becomes advantage. Advantage and the token ratio become a loss. The loss becomes a gradient on the sampled token's log probability, then on the logits, then on the weights.

## 1. Score a group of responses

GRPO (Group Relative Policy Optimization), from [DeepSeekMath](https://arxiv.org/abs/2402.03300), compares several responses to the same prompt. PPO trains a second model to guess how good a response is. GRPO uses the other responses in the group for that comparison.

Take the prompt *What is 6 × 7?* Suppose the model samples four responses:

| Response | Answer | Reward |
| --- | --- | ---: |
| $o_1$ | 42 | 1 |
| $o_2$ | 41 | 0 |
| $o_3$ | 42 | 1 |
| $o_4$ | 48 | 0 |

The reward $R_i$ grades a **whole response**. A correct answer gets 1. An incorrect answer gets 0.

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 280" width="100%" role="img" aria-labelledby="grpo-group-title">
<title id="grpo-group-title">One prompt produces four complete responses, each with a reward and a group advantage</title>
<rect x="268" y="8" width="224" height="46" rx="9" fill="none" stroke="currentColor" stroke-width="1.5"/>
<text x="380" y="27" text-anchor="middle" fill="currentColor" font-size="15" font-weight="600">One prompt</text>
<text x="380" y="44" text-anchor="middle" fill="currentColor" font-size="13">What is 6 × 7?</text>
<path d="M380 54 V74 M200 74 H560 M200 74 V96 M560 74 V96 M200 166 V182 M560 166 V182" fill="none" stroke="currentColor" stroke-width="1.3"/>
<g fill="none" stroke="currentColor" stroke-width="1.3">
<rect x="70" y="96" width="260" height="70" rx="8"/>
<rect x="430" y="96" width="260" height="70" rx="8"/>
<rect x="70" y="182" width="260" height="70" rx="8"/>
<rect x="430" y="182" width="260" height="70" rx="8"/>
</g>
<g fill="currentColor" text-anchor="middle" font-size="14">
<text x="200" y="122" font-weight="600">Response 1: 42</text>
<text x="200" y="146">Reward 1 · Advantage +1</text>
<text x="560" y="122" font-weight="600">Response 2: 41</text>
<text x="560" y="146">Reward 0 · Advantage −1</text>
<text x="200" y="208" font-weight="600">Response 3: 42</text>
<text x="200" y="232">Reward 1 · Advantage +1</text>
<text x="560" y="208" font-weight="600">Response 4: 48</text>
<text x="560" y="232">Reward 0 · Advantage −1</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">The comparison stays inside one prompt's group.</figcaption>
</figure>

## 2. Compare the scores

GRPO compares each reward with the other rewards in the same group:

$$
A_i = \frac{R_i - \bar{R}}{\sigma_R + \varepsilon}.
$$

Here $\bar{R} = 0.5$ and $\sigma_R = 0.5$. With a tiny $\varepsilon$, the advantages are

$$
[A_1, A_2, A_3, A_4] = [+1, -1, +1, -1].
$$

A positive advantage means the response beat the others in this group. A negative advantage means it did worse. If every reward ties, the advantages are zero and the group teaches nothing.

The rest of the example uses response 1, with $A = +1$.

## 3. Reward, advantage, and ratio

These three numbers sit in the same equation. They measure different things.

| Quantity | What it measures |
| --- | --- |
| Reward $R_i$ | How well the complete response did |
| Advantage $A_i$ | How that response did relative to its group |
| Ratio $r_{i,t}$ | How the probability of one sampled token changed |

The ratio for sampled token $a_{i,t}$, given the tokens that came before it, $s_{i,t}$, is

<div class="with-comment">
<div class="with-comment-main">

$$
r_{i,t} = \frac{\pi_\theta(a_{i,t} \mid s_{i,t})}{\pi_{\mathrm{old}}(a_{i,t} \mid s_{i,t})} = \exp(q_{i,t} - q^{\mathrm{old}}_{i,t}),
$$

where $q_{i,t} = \log \pi_\theta(a_{i,t} \mid s_{i,t})$.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>The ratio comes from PPO. $q_{i,t}$ is the log probability of the sampled token. The model gives us that log probability, and $\exp(q_{i,t} - q^{\mathrm{old}}_{i,t})$ turns the two log probabilities back into the ratio.</p>
</aside>
</div>

If the old policy gave a sampled token probability $0.40$ and the current policy gives it $0.44$, then $r = 1.1$. The current policy makes this token 10% more likely than the policy that sampled it.

<div class="with-comment">
<div class="with-comment-main">

**One response has one advantage and many token ratios.** Every generated token gets the same $A_i$. Each token has its own context, so each token can have its own ratio.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>$A_i$ belongs to the whole response. $r_{i,t}$ belongs to one sampled token.</p>
</aside>
</div>

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 195" width="100%" role="img" aria-labelledby="grpo-token-title">
<title id="grpo-token-title">One response has one shared advantage but three token ratios and different clipping outcomes</title>
<rect x="12" y="8" width="736" height="43" rx="8" fill="none" stroke="currentColor" stroke-width="1.4"/>
<text x="380" y="34" fill="currentColor" font-size="15" font-weight="600" text-anchor="middle">Response 1: shared advantage A = +1</text>
<path d="M380 51 V67 M125 67 H635 M125 67 V85 M380 67 V85 M635 67 V85" fill="none" stroke="currentColor" stroke-width="1.2"/>
<g stroke="currentColor" fill="none" stroke-width="1.2">
<rect x="13" y="85" width="224" height="87" rx="8"/>
<rect x="268" y="85" width="224" height="87" rx="8"/>
<rect x="523" y="85" width="224" height="87" rx="8"/>
</g>
<g fill="currentColor" font-size="14" text-anchor="middle">
<text x="125" y="107" font-weight="600">Token 1</text>
<text x="125" y="129">ratio = 1.1</text>
<text x="125" y="152">policy dL/dq = −1.1</text>
<text x="380" y="107" font-weight="600">Token 2</text>
<text x="380" y="129">ratio = 1.5</text>
<text x="380" y="152">policy dL/dq = 0</text>
<text x="635" y="107" font-weight="600">Token 3</text>
<text x="635" y="129">ratio = 0.9</text>
<text x="635" y="152">policy dL/dq = −0.9</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">Example ratios with ε = 0.2. Each derivative is for one token, before combining tokens and without KL.</figcaption>
</figure>

Token 2's policy gradient is zero because clipping has already stopped that token's loss from changing.

## 4. Clip the update

For a token with advantage $A$ and ratio $r$, GRPO uses a clipped policy loss:

<div class="with-comment">
<div class="with-comment-main">

$$
L_{\mathrm{policy}}(r, A) = -\min\bigl(rA,\ \mathrm{clip}(r, 1-\epsilon, 1+\epsilon)\, A\bigr).
$$

With $\epsilon = 0.2$, the clip interval is $[0.8, 1.2]$.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>Why clip: one update should stay close to the policy that sampled the tokens. After the ratio has already moved past the clip range, the loss stops paying for a larger push in that direction.</p>
</aside>
</div>

For $A = +1$ and $r = 1.5$:

$$
L_{\mathrm{policy}} = -\min(1.5 \cdot 1,\ 1.2 \cdot 1) = -\min(1.5,\ 1.2) = -1.2.
$$

The loss uses the clipped value. While $r$ stays above $1.2$, that value stays the same:

$$
\frac{\partial L_{\mathrm{policy}}}{\partial r} = 0.
$$

For $A = -1$ and $r = 0.5$:

$$
L_{\mathrm{policy}} = -\min(-0.5,\ -0.8) = +0.8, \qquad \frac{\partial L_{\mathrm{policy}}}{\partial r} = 0.
$$

Leaving the interval does not zero the gradient by itself. The loss stays flat after the token probability has already moved farther in the direction the advantage asks for.

| Advantage | Where the policy loss is flat |
| --- | --- |
| $A > 0$ | $r > 1 + \epsilon$ |
| $A < 0$ | $r < 1 - \epsilon$ |

<div class="with-comment">
<div class="with-comment-main">

Clipping compares the current model with the model that sampled the tokens. The optional KL penalty compares the current model with a frozen reference model. Clipping can drop one token's policy gradient. The probability can still change.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>The policy gradient is zero when the loss uses the clipped value. That happens after the token has already moved past the clip interval.</p>
</aside>
</div>

## 5. Gradient on the log probability

When clipping is not limiting the update, the policy loss is

$$
L_{\mathrm{policy}} = -A r.
$$

The derivative with respect to the ratio is

$$
\frac{\partial L_{\mathrm{policy}}}{\partial r} = -A.
$$

The model gives us a log probability $q$, not a ratio. Holding the old log probability fixed,

$$
r = \exp(q - q_{\mathrm{old}}) \quad \Rightarrow \quad \frac{\partial r}{\partial q} = r.
$$

The chain rule gives

$$
\frac{\partial L_{\mathrm{policy}}}{\partial q} = \frac{\partial L_{\mathrm{policy}}}{\partial r} \frac{\partial r}{\partial q} = -A r.
$$

The derivative with respect to the ratio is $-A$. The derivative with respect to the current log probability is $-Ar$.

For response 1, with $A = +1$ and $r = 1.1$:

$$
\frac{\partial L_{\mathrm{policy}}}{\partial q} = -1 \cdot 1.1 = -1.1.
$$

When the loss uses the clipped value, that policy-loss derivative is zero.

## 6. KL to the reference model

<div class="with-comment">
<div class="with-comment-main">

Three policies show up in the update:

| Policy | What it does |
| --- | --- |
| $\pi_\theta$ | Current model; receives parameter updates |
| $\pi_{\mathrm{old}}$ | The model that sampled these tokens; held fixed during this update |
| $\pi_{\mathrm{ref}}$ | A frozen model used by the KL penalty |

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>$\pi_{\mathrm{old}}$ is the model that sampled the tokens. $\pi_{\mathrm{ref}}$ is the frozen model in the KL penalty. They can be different saved copies of the model.</p>
</aside>
</div>

For one sampled token, the KL score is

<div class="with-comment">
<div class="with-comment-main">

$$
K = e^\Delta - \Delta - 1, \qquad \Delta = q_{\mathrm{ref}} - q.
$$

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>$\Delta = q_{\mathrm{ref}} - q$ is the log-probability gap on this token. If the models agree, $\Delta = 0$ and $K = 0$.</p>
</aside>
</div>

One token's $K$ measures how far this token's probability is from the reference model. Averaged over many sampled tokens, it estimates how far the current model is from the reference model, $D_{\mathrm{KL}}(\pi_{\theta} \Vert \pi_{\mathrm{ref}})$.

If the loss includes $L_{\mathrm{KL}} = \beta K$, then

$$
\frac{\partial K}{\partial \Delta} = e^\Delta - 1, \qquad \frac{\partial \Delta}{\partial q} = -1,
$$

so

$$
\frac{\partial L_{\mathrm{KL}}}{\partial q} = \beta(1 - e^\Delta).
$$

When clipping is not limiting the update, the combined derivative is

$$
\frac{\partial L}{\partial q} = -A r + \beta(1 - e^\Delta).
$$

When the loss uses the clipped value, it is $\beta(1 - e^\Delta)$. A token with a zero policy gradient can still get a KL gradient when $\beta > 0$.

With $A = +1$, $r = 1.1$, $\beta = 0.2$, and $\Delta = 0.5$:

$$
\frac{\partial L}{\partial q} = -1 \cdot 1.1 + 0.2(1 - e^{0.5}) \approx -1.229744.
$$

The policy term and the KL term both land on the current token log probability.

## 7. Logits

A transformer computes vocabulary logits $z_1, \ldots, z_V$. Softmax turns those logits into probabilities:

$$
p_j = \frac{e^{z_j}}{\sum_{k=1}^{V} e^{z_k}}.
$$

The log probability of the sampled token $a$ is

$$
q = \log p_a = z_a - \log \sum_{k=1}^{V} e^{z_k}.
$$

Nudge one logit $z_j$. The sampled token's own logit moves $q$ only when $j = a$. The log of the softmax denominator moves for every logit, by that logit's probability $p_j$. So

<div class="with-comment">
<div class="with-comment-main">

$$
\frac{\partial q}{\partial z_j} = \mathbf{1}[j = a] - p_j.
$$

For the sampled token's logit, $q$ changes by $1 - p_a$. For every other logit, $q$ changes by $-p_j$.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>Why $p_j$: write $S = \sum_{k=1}^{V} e^{z_k}$. Raising $z_j$ raises $S$ by $e^{z_j}$, so $\log S$ rises by $e^{z_j}/S = p_j$. Every logit sits in that sum, so every logit changes $q$.</p>
</aside>
</div>

If $p = [0.44, 0.56]$ and token 0 was sampled, each nudge splits into those two pieces:

<figure class="logit-nudge">
<div class="logit-nudge-head">Sampled token 0 · p = [0.44, 0.56]</div>
<div class="logit-nudge-grid">
<div class="logit-nudge-card">
<div class="logit-nudge-title">Raise sampled logit $z_0$</div>
<div class="logit-nudge-row"><span>From sampled logit</span><span>+1</span></div>
<div class="logit-nudge-row"><span>From softmax sum</span><span>−0.44</span></div>
<div class="logit-nudge-row logit-nudge-net"><span>Net change in $q$</span><span>+0.56</span></div>
</div>
<div class="logit-nudge-card">
<div class="logit-nudge-title">Raise other logit $z_1$</div>
<div class="logit-nudge-row"><span>From sampled logit</span><span>0</span></div>
<div class="logit-nudge-row"><span>From softmax sum</span><span>−0.56</span></div>
<div class="logit-nudge-row logit-nudge-net"><span>Net change in $q$</span><span>−0.56</span></div>
</div>
</div>
<figcaption>The sampled logit gets +1. Every logit, including the sampled one, loses its own probability.</figcaption>
</figure>

Those same numbers fill a table of derivatives. Each row is one token's log probability. Each column is one logit we nudge.

<figure class="jacobian-matrix">
<div class="jacobian-matrix-title">$\partial \log \mathbf p / \partial \mathbf z$ · $p = [0.44, 0.56]$</div>
<div class="jacobian-matrix-grid" role="img" aria-label="Two by two table of log-probability derivatives. Rows are tokens. Columns are logits. Sampled token 0 row is 0.56 and minus 0.56.">
<div></div>
<div class="jacobian-matrix-col">nudge $z_0$</div>
<div class="jacobian-matrix-col">nudge $z_1$</div>
<div class="jacobian-matrix-row">token 0</div>
<div class="jacobian-matrix-cell jacobian-matrix-sampled">0.56</div>
<div class="jacobian-matrix-cell jacobian-matrix-sampled">−0.56</div>
<div class="jacobian-matrix-row">token 1</div>
<div class="jacobian-matrix-cell">−0.44</div>
<div class="jacobian-matrix-cell">0.44</div>
</div>
<figcaption>Token 0 was sampled, so $q$ uses the highlighted row.</figcaption>
</figure>

$$
\frac{\partial q}{\partial \mathbf z} = [0.56,\ -0.56].
$$

Multiply by $\partial L / \partial q$ from the same token:

$$
\nabla_{\mathbf z} L \approx -1.229744 \cdot [0.56,\ -0.56] = [-0.688657,\ +0.688657].
$$

Gradient descent raises the sampled logit and lowers the competing logit. This is one token position and a two-token vocabulary. A real model uses a much larger vocabulary and adds signals across positions.

## 8. Shared weights

At one token position, the model has a vector $\mathbf h$. A weight matrix turns that vector into the logits:

$$
\mathbf z = W\mathbf h + \mathbf b.
$$

The gradient for this weight matrix multiplies the logit gradient by the vector $\mathbf h$:

$$
\nabla_W L = (\nabla_{\mathbf z} L)\, \mathbf h^\top.
$$

Using the rounded logit gradient from the same token, $\nabla_{\mathbf z} L \approx [-0.69,\ +0.69]$, and $\mathbf h = [2,\ 3]$:

$$
\nabla_W L \approx \begin{bmatrix} -1.38 & -2.07 \\\\ +1.38 & +2.07 \end{bmatrix}.
$$

The same $W$ is used at many token positions. Each position contributes one of those products, and those contributions sum:

$$
\nabla_W L = \sum_{i,t} (\nabla_{\mathbf z_{i,t}} L)\, \mathbf h_{i,t}^\top.
$$

<figure style="margin:1.6rem 0">
<svg viewBox="0 0 760 246" width="100%" role="img" aria-labelledby="grpo-backward-title">
<title id="grpo-backward-title">Backward chain from reward and policy ratio to shared transformer weight gradients</title>
<g fill="none" stroke="currentColor" stroke-width="1.3">
<rect x="7" y="12" width="141" height="65" rx="8"/>
<rect x="159" y="12" width="141" height="65" rx="8"/>
<rect x="311" y="12" width="141" height="65" rx="8"/>
<rect x="463" y="12" width="141" height="65" rx="8"/>
<rect x="615" y="12" width="138" height="65" rx="8"/>
<path d="M148 45 H159 M300 45 H311 M452 45 H463 M604 45 H615"/>
</g>
<g font-size="13" text-anchor="middle" fill="currentColor">
<text x="77" y="36" font-weight="600">Reward</text>
<text x="77" y="53">Advantage A</text>
<text x="229" y="36" font-weight="600">Token loss</text>
<text x="229" y="53">ratio + KL</text>
<text x="381" y="36" font-weight="600">Log prob q</text>
<text x="381" y="53">dL/dq</text>
<text x="533" y="36" font-weight="600">Logits z</text>
<text x="533" y="53">log-softmax</text>
<text x="684" y="36" font-weight="600">Weights W</text>
<text x="684" y="53">logit grad × h</text>
<text x="380" y="106" font-size="13">During the backward pass, gradients flow from right to left.</text>
</g>
<path d="M684 115 V143 H77 V115" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="5 5"/>
<g fill="none" stroke="currentColor" stroke-width="1.3">
<rect x="76" y="160" width="270" height="63" rx="8"/>
<rect x="414" y="160" width="270" height="63" rx="8"/>
</g>
<g fill="currentColor" text-anchor="middle" font-size="14">
<text x="211" y="185" font-weight="600">Token 1 contribution</text>
<text x="211" y="205">g₁ h₁ᵀ</text>
<text x="549" y="185" font-weight="600">Token 2 contribution</text>
<text x="549" y="205">g₂ h₂ᵀ</text>
<text x="380" y="198" font-size="22">+</text>
<text x="380" y="238" font-size="12">Both contributions update the same W.</text>
</g>
</svg>
<figcaption style="font-size:0.9rem;opacity:.8;text-align:center">One model, many token contributions to the same weight gradient.</figcaption>
</figure>

<div class="with-comment">
<div class="with-comment-main">

If token 2 contributes zero and token 1 contributes a nonzero gradient, $W$ still updates. Because $W$ is shared, token 2's probability may change after that update even though token 2 contributed no direct policy gradient.

</div>
<aside class="comment-box">
<span class="comment-box-label">My learning probe</span>
<p>A token with a zero gradient can still change. The shared weights can move it on the next forward pass.</p>
</aside>
</div>

The output layer is one step of the backward pass:

$$
\nabla_{\mathbf h} L = W^\top \nabla_{\mathbf z} L.
$$

That gradient continues through the earlier layers.

## 9. Check in PyTorch

The derivative we wrote by hand should match the gradient PyTorch computes. This check uses one token position, a two-token vocabulary, a positive advantage, clipping that is not limiting the update, and KL.

```python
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

A, eps, beta = 1.0, 0.2, 0.2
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
manual_dz = torch.tensor([1 - 0.44, -0.56], dtype=dtype) * manual_dq

print("dL/dq (manual):", manual_dq)
print("dL/dq (pytorch):", q.grad.item())
print("dL/dz (manual):", manual_dz.tolist())
print("dL/dz (pytorch):", logits.grad.tolist())

assert abs(q.grad.item() - manual_dq) < 1e-10
assert torch.allclose(logits.grad, manual_dz, atol=1e-10)
```

Both paths should agree: $dL/dq \approx -1.229744$ and $dL/d\mathbf z \approx [-0.688657,\ +0.688657]$.

A real training run still has more steps. The model writes a group of answers, and we score them. We skip tokens the model did not write, such as the prompt. Then we combine the token losses into one number and update the weights.

How we combine those token losses matters. A long answer and a short answer can count differently. When I talk about the GRPO loss, I want to say how those token losses were combined.

## The path

Reward scores a whole response. Advantage compares responses in a group. The ratio measures how the current model has changed at a sampled token. Clipping limits the incentive to push further in a favorable direction. KL keeps the model near a reference model. The chain rule carries that signal through log probabilities, logits, and shared weights.

The reward never has to name a weight. It only has to define a score whose derivative can travel through the model.

The earlier post, [Six Learnings from Training a Simple Search Agent](/posts/six-things-i-got-wrong-training-a-search-agent/), looks at what happens when that score is brittle. This post stays with the gradient.

---

### References

- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024.
- Hugging Face, [TRL GRPO Trainer documentation](https://huggingface.co/docs/trl/grpo_trainer).
- Nathan Lambert, [Reinforcement Learning and Post-Training](https://rlhfbook.com/).
