# Credit Where Credit Isn't Due: Binary RLVR as Search and Distill

## 1. A puzzle in reasoning RL

In a standard training step of reinforcement learning with verifiable rewards (RLVR), you give a language model a math prompt $x$, sample a group of $G$ completions $`y^{(1)}, \dots, y^{(G)}`$ from the current policy $`\pi_{\text{old}}`$, check each final answer with a verifier, and get back binary rewards $`r(x, y) \in \lbrace0, 1\rbrace`$. Algorithms like GRPO (Shao et al., 2024) and RLOO (Ahmadian et al., 2024) compute one scalar advantage $`A(x, y)`$ for each completion and apply that same number to every token in the response:

$$
\nabla_\theta J(\theta) \;=\; \mathbb{E}\!\left[\sum_{t=1}^T A_t\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right], \qquad A_t \equiv A(x, y).
$$

Anyone reading a chain-of-thought rollout immediately senses something awkward about that update. Out of three hundred tokens, most are formatting, connective wording, or mechanical algebra forced by earlier lines. Only a few choices actually decide whether the solution holds together or breaks down. Spreading one pass/fail bit evenly across every token looks like an obvious weakness waiting for token-level credit assignment.

Through 2025 and 2026, that intuition produced a wave of token-credit methods. PRIME (Cui et al., 2025) trains an implicit process reward model from binary outcome labels. VinePPO (Kazemnejad et al., 2024) resamples continuations from intermediate reasoning steps to estimate step values by Monte Carlo. HAPO (He et al., 2026) and PEPO (Kim & Kwak, 2026) gate policy updates using next-token entropy. Another group uses the model itself as a privileged teacher by placing a verified solution in the prompt: RLSD (Yang et al., 2026) and RLCSD (Pan et al., 2026) weight tokens by hinted log-probability differences, SC-GRPO (Shan et al., 2026) weights GRPO gradients by the per-token KL divergence induced by conditioning on a verified solution, and HSD (Li et al., 2026) applies self-distillation where a failed rollout diverges from a winning peer.

Right beside all of that machinery sit two stubborn empirical results. Xiong et al. (2025) tested minimal rejection-sampling baselines on Qwen2.5-Math-7B-base across math benchmarks (average@16, starting from 23.6% base accuracy). Plain supervised fine-tuning on verified winners (vanilla RAFT) reaches 52.3% before stalling from entropy collapse. Adding importance sampling and PPO clipping on positive samples alone (RAFT++), while still throwing away every failed rollout and keeping uniform token weights, reaches 56.1%. Full GRPO gets 56.3%, and PPO gets 52.5%. Even more strikingly, training-free power sampling directly from the base model's own likelihoods matches GRPO's single-sample accuracy on math and code benchmarks with no verifier and no parameter updates (Karan & Du, 2025; Ji et al., 2026).

If uniform imitation of your own winners nearly ties GRPO, what work is per-token credit actually doing?

We did not start this project as skeptics. We set out to build another self-conditioned credit method: put a verified solution in context, re-score the model's own rollout, and subtract a format-matched blank hint so prompting style would cancel out. Before writing a trainer, we checked whether those hinted token weights actually matched counterfactual Monte Carlo credit on a small toy task and on GSM8K. That check broke our method, broke our Monte Carlo yardstick along with it, and pushed us back to basic probability to work out what binary RLVR actually optimizes.

## 2. What token credit is, and why binary rewards collapse the update

Most of the confusion around token credit clears up once we write RLVR as conditioning a rollout policy on success.

### Conditioning on binary success reduces the target to STaR

Let $`\pi_{\text{old}}(y \mid x)`$ be the frozen rollout policy that generates completions, and let $`\pi_\theta`$ be the trainable policy being updated. The verifier returns a binary score $`r(x, y) \in \lbrace0, 1\rbrace`$. Let $`V(x) = \mathbb{E}_{y \sim \pi_{\text{old}}}[r(x, y)]`$ be the prompt's pass rate under $`\pi_{\text{old}}`$. Whenever $`V(x) \gt 0`$, conditioning $`\pi_{\text{old}}`$ on getting the answer right ($`r(x, y) = 1`$) gives the winning distribution

$$
\pi^{\ast}(y \mid x) \;=\; P_{\pi_{\text{old}}}(y \mid x, r = 1) \;=\; \frac{\pi_{\text{old}}(y \mid x)\,r(x, y)}{V(x)}.
$$

With a binary reward, $`\pi^{\ast}`$ is easy to picture: sample completions from $`\pi_{\text{old}}`$, throw away every wrong answer, and the distribution of the survivors is $`\pi^{\ast}`$. Because a pass/fail bit cannot rank one correct derivation ahead of another, $`\pi^{\ast}`$ keeps the exact relative weights of $`\pi_{\text{old}}`$ over winning solutions. In the standard KL-regularized RLHF objective (Dayan & Hinton, 1997; Levine, 2018; Korbak et al., 2022), maximizing $`\mathbb{E}_\pi[r] - \beta D_{\mathrm{KL}}(\pi \Vert \pi_{\text{old}})`$ yields the optimal policy $`\pi_\beta^{\ast}(y \mid x) \propto \pi_{\text{old}}(y \mid x) \exp(r(x, y)/\beta)`$, which converges to $`\pi^{\ast}`$ as $`\beta \to 0^+`$ whenever $`V(x) \gt 0`$. Viewed as Expectation–Maximization, each RLVR step forms $`\pi^{\ast}`$ (the E-step) and fits $`\pi_\theta`$ to $`\pi^{\ast}`$ by forward KL (the M-step). The KL direction matters: regularizing against $`\pi_{\text{old}}`$ uses reverse KL, whereas fitting $`\pi_\theta`$ to sampled winners uses forward KL, which puts mass across all sampled winners inside one step.

Under binary rewards, that forward-KL fit reduces to standard maximum likelihood on verified winners:

$$
\max_\theta \; \mathbb{E}_{y \sim \pi^{\ast}}[\log \pi_\theta(y \mid x)] \;=\; \max_\theta \; \mathbb{E}_{y \sim \pi_{\text{old}} \,\mid\, r = 1}[\log \pi_\theta(y \mid x)],
$$

which is verbatim STaR (Zelikman et al., 2022) and vanilla RAFT. On-policy REINFORCE computes the same expected gradient scaled by $V(x)$:

$$
\mathbb{E}_{y \sim \pi_{\text{old}}}\!\big[r(x, y)\,\nabla_\theta \log \pi_\theta(y \mid x)\big] \;=\; V(x)\,\mathbb{E}_{y \sim \pi^{\ast}}\!\big[\nabla_\theta \log \pi_\theta(y \mid x)\big].
$$

Subtracting any prompt baseline $b(x)$ that does not depend on $y$, such as RLOO's leave-one-out mean, adds zero in expectation at $`\pi_\theta = \pi_{\text{old}}`$. Standard GRPO computes $`A_i = (r_i - \text{mean}(\mathbf{r})) / \text{std}(\mathbf{r})`$ across a group of $G$ rollouts, which departs from exact $V(x)$ scaling in three ways. Its group mean includes $`r_i`$, shrinking the unbiased expectation by $`(G - 1)/G`$. Dividing by group standard deviation replaces the $V(x)$ prompt weight with roughly $`\sqrt{V(x)/(1 - V(x))}`$ while dropping all-pass and all-fail groups. And per-sequence length averaging weights shorter completions more heavily. Even with those rescalings, on any single prompt with equal lengths, GRPO's expected gradient stays aligned with maximum likelihood on $`\pi^{\ast}`$.

That also explains why GRPO still beats vanilla RAFT (56.3% vs. 52.3%) in Xiong et al.'s experiments. Pure positive SFT collapses policy entropy quickly over repeated iterations. GRPO's edge over vanilla RAFT comes mainly from implicitly filtering out all-fail and all-pass prompt groups (which Xiong et al. isolate as Reinforce-Rej), sustaining entropy via negative rollouts, and stabilizing multi-step updates with clipping. Adding importance sampling and clipping to winners alone (RAFT++) already closes the gap to 56.1%.

### Factoring the winning distribution token by token

Because language models update one next-token distribution at a time, extend the pass rate from prompts to arbitrary prefixes: let $`V(x, y_{\lt t}) := P_{\pi_{\text{old}}}(r = 1 \mid x, y_{\lt t}) \in [0, 1]`$ be the probability that a completion continuing from prefix $`y_{\lt t}`$ under $`\pi_{\text{old}}`$ will end up right, with $`V = 1`$ at verified winners and $`V = 0`$ at failures. By the law of total expectation, $`V(x, y_{\lt t}) = \mathbb{E}_{y_t \sim \pi_{\text{old}}}[V(x, y_{\le t})]`$. As Levine (2018) notes in variational RL, when estimating $V$ from sampled continuations you should average sibling pass rates by expectation rather than taking a max or soft-max, which pretends the policy controls future randomness it does not control.

On any prefix that can still succeed ($`V(x, y_{\lt t}) \gt 0`$), applying Bayes' rule one token at a time gives the exact next-token winning distribution:

$$
\pi^{\ast}(y_t \mid x, y_{\lt t}) \;=\; P_{\pi_{\text{old}}}(y_t \mid x, y_{\lt t}, r = 1) \;=\; \pi_{\text{old}}(y_t \mid x, y_{\lt t})\,\frac{V(x, y_{\le t})}{V(x, y_{\lt t})}.
$$

This same Bayes factorization appears across several lines of RL literature—as the hindsight distribution in Hindsight Credit Assignment (HCA; Harutyunyan et al., 2019), the optimal twist in twisted sequential Monte Carlo for language models (Zhao et al., 2024), and Proposition 1 of HSD (Li et al., 2026). Notice one boundary condition: the moment a rollout makes an unrecoverable mistake ($`V(x, y_{\lt t}) = 0`$), $`\pi^{\ast}(\cdot \mid x, y_{\lt t})`$ stops existing because no continuation can succeed. Forward-KL fitting onto $`\pi^{\ast}`$ pulls only toward winning branches; pushing probability away from mistakes must happen before $V$ hits zero.

The log-probability shift that turns $`\pi_{\text{old}}`$ into $`\pi^{\ast}`$ defines the ideal per-token credit on recoverable prefixes:

$$
\Delta_t^{\ast} \;=\; \log \frac{\pi^{\ast}(y_t \mid x, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})} \;=\; \log V(x, y_{\le t}) - \log V(x, y_{\lt t}).
$$

In plain words, a token's exact credit is the log-change in eventual pass rate caused by emitting it. A decisive reasoning step makes $`\Delta_t^{\ast}`$ positive, routine phrasing leaves it near zero, and an arithmetic blunder makes it negative. Equivalently, $`\Delta_t^{\ast}`$ is the pointwise mutual information between token $`y_t`$ and eventual success given the prefix, and it is HCA's log hindsight ratio (making self-conditioned scorers zero-shot approximations of HCA).

Three properties of $`\Delta_t^{\ast}`$ drive everything that happens in experiments.

First, credit telescopes across the response. Summing $`\log V(x, y_{\le t}) - \log V(x, y_{\lt t})`$ cancels every intermediate prefix: on any winning rollout, $`\sum_{t=1}^T \Delta_t^{\ast} = -\log V(x)`$, a fixed positive credit budget set solely by how hard the prompt is. On a losing rollout, the sum telescopes up to the fatal step where $V$ drops to zero, at which point $`\Delta_t^{\ast}`$ plunges to $`-\infty`$ and is undefined afterward.

Second, next-token entropy bounds expected credit. Whenever $`\pi_{\text{old}}`$ is deterministic on a token ($`\pi_{\text{old}}(y_t^\star \mid x, y_{\lt t}) = 1`$), $`V(x, y_{\le t}) = V(x, y_{\lt t})`$ and $`\Delta_t^{\ast} = 0`$. More generally, across any next-token distribution,

$$
V(x, y_{\lt t})\, D_{\mathrm{KL}}\big(\pi^{\ast}(\cdot \mid x, y_{\lt t})\,\Vert\,\pi_{\text{old}}(\cdot \mid x, y_{\lt t})\big) \;=\; V(x, y_{\lt t})\,\mathbb{E}_{y_t \sim \pi^{\ast}}[\Delta_t^{\ast}] \;\le\; I(Y_t; r \mid x, y_{\lt t}) \;\le\; H\big(\pi_{\text{old}}(\cdot \mid x, y_{\lt t})\big).
$$

Low-entropy tokens have small expected capacity to carry credit, which is the idea behind HAPO (He et al., 2026). That inequality comes with a practical caveat: it bounds *expected* credit under $`\pi_{\text{old}}`$, not the credit of an individual token. On a two-token fork where a rare breakthrough token has $`\pi_{\text{old}}(y_t^\star \mid x, y_{\lt t}) = 0.01`$ and guarantees success ($`V(x, y_{\le t}) = 1`$, so $`V(x, y_{\lt t}) = 0.01`$), next-token entropy is tiny ($`H \approx 0.056`$ nats), yet sampling $`y_t^\star`$ gives a realized credit spike of $`\Delta_t^{\ast} = +4.6`$ nats. Masking out low-entropy positions can therefore suppress rare breakthroughs on winning traces, while high entropy alone never pinpoints pivotal tokens because a model can be uncertain across many equivalent phrasings.

Third, final-answer tokens naturally earn credit under $`\Delta_t^{\ast}`$. Emitting the first correct digit of the final answer genuinely jumps $`V(x, y_{\le t})`$ toward 1. Exact $`\Delta_t^{\ast}`$ therefore rewards both early reasoning choices and answer-finalizing digits, so any benchmark trying to isolate reasoning credit alone must mask out the answer span explicitly.

### Why even exact token credit moves mostly variance, and when horizon changes that

Suppose an oracle handed us exact $`V(x, y_{\lt t})`$ at every prefix. Rewriting the M-step gradient via importance sampling from $`\pi_{\text{old}}`$ gives

$$
\nabla_\theta\,\mathbb{E}_{y \sim \pi^{\ast}}[\log \pi_\theta(y \mid x)] \;=\; \frac{1}{V(x)}\,\mathbb{E}_{y \sim \pi_{\text{old}}}\!\left[r(x, y) \sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right].
$$

Without dividing by a finite-batch pass-rate estimate, the numerator is unnormalized uniform REINFORCE (unbiased for the $V(x)$-scaled M-step); self-normalizing by the batch pass rate gives STaR/RAFT (consistent, with standard finite-sample ratio bias).

Two exact ways of inserting $V$ bracket how token credit can reshape that sum. Conditioning the $t$-th token's gradient on the prefix $`y_{\le t}`$ (exact Rao-Blackwellization) replaces the terminal outcome $`r(x, y)`$ with its conditional expectation $`\mathbb{E}[r \mid x, y_{\le t}] = V(x, y_{\le t})`$, giving prefix-value weights $`V(x, y_{\le t})/V(x) = \exp(\sum_{t' \le t} \Delta_{t'}^{\ast})`$. Because this takes a conditional expectation of the original gradient, it lowers variance without changing the expected direction or fixed point. Alternatively, fitting each recoverable next-token distribution $`\pi^{\ast}(\cdot \mid x, y_{\lt t})`$ under rollout prefix occupancy $`y_{\lt t} \sim \pi_{\text{old}}`$ gives local advantage-weighted regression (AWR; Peng et al., 2019) weights $`\exp(\Delta_t^{\ast}) = V(x, y_{\le t})/V(x, y_{\lt t})`$, which have mean 1 under $`\pi_{\text{old}}(\cdot \mid x, y_{\lt t})`$.

Those two weights are linked by the ratio of winning-prefix to rollout-prefix probability, $`P_{\pi^{\ast}}(y_{\lt t} \mid x) / P_{\pi_{\text{old}}}(y_{\lt t} \mid x) = V(x, y_{\lt t})/V(x)`$. Over recoverable prefixes ($`V(x, y_{\lt t}) \gt 0`$, since dead prefixes contribute zero to $`\pi^{\ast}`$), multiplying the local AWR update by that prefix ratio cancels $`V(x, y_{\lt t})`$ and recovers the prefix-value M-step:

$$
\mathbb{E}_{y_{\lt t} \sim \pi^{\ast}}\mathbb{E}_{y_t \sim \pi^{\ast}}[\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})] \;=\; \mathbb{E}_{y_{\lt t} \sim \pi_{\text{old}}}\!\left[\frac{V(x, y_{\lt t})}{V(x)}\,\mathbb{E}_{y_t \sim \pi_{\text{old}}}\!\left[\frac{V(x, y_{\le t})}{V(x, y_{\lt t})}\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right]\right] \;=\; \mathbb{E}_{y_{\le t} \sim \pi_{\text{old}}}\!\left[\frac{V(x, y_{\le t})}{V(x)}\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right].
$$

A quick two-step example makes the difference concrete. Suppose a rollout clears its only hard decision early, so its pass rate jumps $`V: 0.05 \to 1.0 \to 1.0`$. Prefix-value weights assign $`20, 20`$, while local AWR assigns $`20, 1`$. At $`\pi_\theta = \pi_{\text{old}}`$, putting weight $20$ on the flat trailing token adds zero bias because $`\pi^{\ast} = \pi_{\text{old}}`$ once the rollout is decided, yet it inflates single-rollout gradient variance on that token by $`20^2 = 400\times`$.

In real RLVR trainers, three practical details bend pure variance-only invariance. Local AWR drops the $`V(x, y_{\lt t})/V(x)`$ state reweighting, which shifts the optimum when neural network weights are shared across prefixes. PPO and GRPO clip per-token probability ratios nonlinearly as a function of each token's advantage. And normalizing token masks to mean one per sequence adds finite-length self-normalization bias. Token credit therefore acts mainly on gradient variance and convergence speed, with real bias terms in clipped local trainers. That also exposes a common evaluation blind spot: measuring offline correlation with terminal reward $r$ tests whether a scorer locates pivotal tokens, whereas the actual training payoff is faster convergence, which only training runs can measure.

How much variance reduction is even on the table depends on the effective horizon $`T_{\text{eff}}`$ (the number of independent, outcome-changing choices in a trajectory), not the raw token count $T$. A 400-token math solution can have $`T_{\text{eff}} \approx 1`$ when 395 tokens are routine algebra and prose following one strategic commitment. A 400-token coding agent issuing twenty shell commands has large $`T_{\text{eff}}`$ because each tool output injects fresh state and opens a new branch. When $`T_{\text{eff}} \approx 1`$, the fixed positive credit budget $`-\log V(x)`$ sits on roughly one fork, so uniform sequence credit already hands that budget to the decisive choice and token credit can only trim noise from value-flat tokens. When $`T_{\text{eff}}`$ is large, uniform broadcast punishes twenty-five sound tool calls for one bad edit, and fine-grained credit becomes first-order.

## 3. Watching self-hinted credit and our Monte Carlo oracle break

With exact token credit $`\Delta_t^{\ast} = \log V(x, y_{\le t}) - \log V(x, y_{\lt t})`$ defined, we can look at what happened when we tried to estimate it. One global scope caveat applies to every empirical result in Sections 3 through 5. All experiments ran on a single model family (Qwen2.5-Instruct, 0.5B to 7B, which has documented spurious-reward quirks; Shao et al., 2025), on GSM8K plus a synthetic branch-arithmetic task, using single seeds on an 8GB local GPU or a single L4.

GSM8K is near ceiling (~98%) for 7B and saturating (~73.2% unconstrained greedy) for 1.5B, and small held-out sets of 10–12 prompts carry ±0.10–0.15 binomial noise. Only the Monte Carlo fidelity test has archived raw per-token logs, while the other diagnostic checks survive as recorded summary metrics. Offline sampling bounds over 50–120 prompts hold up well under these limits; short training checks of 30–50 steps are directional only.

### The self-hinted mask and what it targets

Our starting idea was straightforward. Given a prompt $x$, $`n_h`$ verified solutions $`\lbrace h_k\rbrace`$ already found by the model, and $`n_0`$ content-free format nulls $`\lbrace h_m^0\rbrace`$, teacher-force an on-policy rollout $y$ under each prefix and compute the average log-probability difference:

$$
\hat{\Delta}_t \;=\; \frac{1}{n_h}\sum_{k=1}^{n_h} \log \pi_{\text{old}}(y_t \mid x, h_k, y_{\lt t}) \;-\; \frac{1}{n_0}\sum_{m=1}^{n_0} \log \pi_{\text{old}}(y_t \mid x, h_m^0, y_{\lt t}).
$$

If putting a solution in context adds a constant prompting shift that depends only on format and not on which solution is shown, then the unhinted log-probability $`\log \pi_{\text{old}}(y_t \mid x, y_{\lt t})`$ cancels out and $`\hat{\Delta}_t`$ estimates $`\Delta_t^{\ast}`$. Notice also how this relates to self-distillation: for a single frozen hint $h$ without a null, using *exponentiated* likelihood-ratio weights $`w_t = \pi_{\text{old}}(y_t \mid x, h, y_{\lt t}) / \pi_{\text{old}}(y_t \mid x, y_{\lt t})`$ with no clipping or normalization (and matching support) gives

$$
\mathbb{E}_{y_t \sim \pi_{\text{old}}}\!\left[\frac{\pi_{\text{old}}(y_t \mid x, h, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})}\,\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right] \;=\; -\nabla_\theta D_{\mathrm{KL}}\big(\pi_{\text{old}}(\cdot \mid x, h, y_{\lt t})\,\Vert\,\pi_\theta(\cdot \mid x, y_{\lt t})\big).
$$

Exponentiated likelihood-ratio weighting is thus single-sample importance-weighted forward-KL self-distillation on the support of $`\pi_{\text{old}}`$, distinct from linear log-ratio masks (RLSD, RLCSD) and from SC-GRPO's unsigned full-vocabulary KL weight.

### A controlled toy task exposes prompting artifacts and shifting targets

Before testing GSM8K, we built a small branch-arithmetic task where ground-truth $`\Delta_t^{\ast}`$ can be enumerated exactly. Each prompt gives two numbers $`(a, b)`$ governed by a hidden rule: output `SUM` if $`a \gt b`$ and `PROD` otherwise, so the model must infer the rule. On Qwen2.5-1.5B-Instruct, we teacher-forced fixed correct completions under token-ID alignment in two formats. In `reason_first`, the rule word comes before the answer (measured vocabulary entropy 1.32 nats at the decision token, with exact binary-choice credit $`\ln 2 = 0.693`$ nats). In `answer_first`, the answer digit comes before the justification, giving that digit 0.83 nats of entropy.

An early bug taught us a useful lesson before any real benchmark ran: our first draft at 0.5B accidentally stated the rule inside the prompt. With the answer mechanically fixed, next-token entropy vanished, every hint mask shrank to 0.0–0.2 nats, and an unrelated hint reproduced nearly all of the signal on filler tokens. A task without a high-entropy fork cannot separate credit from style because deterministic tokens have no capacity to carry credit.

Moving to the inferred-rule toy and real GSM8K revealed three concrete failures before we even touched scoring cost or Monte Carlo validation.

First, prompting artifacts do not cancel when subtracting a format null. We scored each rollout under a *mismatched real hint*—a verified solution copied from an unrelated problem that carries zero causal information about the current rollout. Measuring the decision-token contamination ratio $`\lvert \text{mismatch} - \text{format null} \rvert / \lvert \text{real hint} - \text{format null} \rvert`$ gave 0.76 on the toy at 0.5B, 0.34 on the toy at 1.5B, and 0.53 on real GSM8K problems ($`n \approx 16`$ causal tokens).

The sample count on real GSM8K causal tokens is modest, and on the toy part of the style artifact stems from the fixed prompt template itself (exact contamination fractions vary with template phrasing and whether measured on the decision token alone or across filler tokens). Even with soft exact fractions, the real-GSM8K ratio near one-half is hard to miss: placing any worked math solution in context shifts the model's register, pacing, and confidence in ways a blank format scaffold never matches. Pan et al. (2026) independently reported this same effect on real reasoning benchmarks, finding that raw hinted log-ratios concentrate on style tokens instead of reasoning tokens.

Second, answer-containing hints leak onto answer digits, and switching to a stronger wrong-hint null changes what the contrast actually measures. On `answer_first` completions, hints containing the final answer pushed +2.79 nats at 0.5B and +2.06 nats at 1.5B onto the answer digit. Subtracting the format null removed that spike at 0.5B but failed at 1.5B, showing that explicit answer-span exclusion is required to stop verbatim copying (leaving answer-only designs like RLSD exposed, though part of the spike reflects the answer-token credit built into $`\Delta_t^{\ast}`$).

Subtracting a *wrong* worked solution (RLCSD's move) puts real math prose on both sides of the contrast. Testing all three nulls on the 1.5B exact-enumeration toy (true $`\Delta_t^{\ast}`$: decision token 0.693 nats, filler 0, answer token 0.341 nats) shows that the choice of null alters the target itself:

| Readout (1.5B exact toy) | No null | Format null | Wrong-hint null |
|---|---|---|---|
| Decision token (nats) | 0.588 | 0.588 | 0.000 |
| Style contamination on filler tokens (ratio) | 0.955 | 0.582 | 0.000 |
| Answer token (nats) | 0.178 | 0.178 | 0.421 |
| Spearman correlation vs. true $`\Delta_t^{\ast}`$ | +0.672 | +0.803 | −0.394 |

Under a valid null, the mask preserves token ranking even while shrinking magnitudes (0.588 vs. 0.693 nats on the decision token, 0.178 vs. 0.341 on the answer), which means credit masks should be checked by rank correlation before raw scale. The format null cuts filler-token style contamination by 39% without eliminating it. The wrong-hint null zeroes style completely, yet also collapses the decision token to 0.000, inflates the answer token to 0.421, and flips Spearman correlation with true $`\Delta_t^{\ast}`$ to −0.394. Subtracting an opposite-rule solution turns solution-influence scoring into a correctness contrast.

Third, even without prompting artifacts, conditioning on a single hint pins one solution strategy. In an analytic two-mode illustration where two derivations are equally valid, a hint matching the rollout's strategy scores mode-defining tokens +1.2, a valid hint from the other strategy scores them −1.2, and uniform averaging across both hints cancels them to 0. Weighting hints sequentially by how well each explains the prefix so far—an online posterior $`\alpha_k(y_{\lt t}) \propto \exp(\gamma \sum_{t' \lt t} \log \pi_{\text{old}}(y_{t'} \mid x, h_k, y_{\lt t'}))`$ requiring no extra forward passes—recovers +1.0 (converging to weights 11/12 and 1/12). Shan et al. (2026) encountered a related multi-path issue in SC-GRPO, showing that directly distilling a weighted average of distinct valid paths produces an infeasible target.

### You cannot dodge the 3× scoring cost with a cheap linear probe

Self-hinted scoring pays extra teacher-forced forward passes over hint-lengthened contexts: one hinted pass and one null pass per rollout. We tested whether a leave-instances-out linear ridge probe on already-computed unhinted last-layer states (Qwen2.5-1.5B-Instruct) could predict the contrastive mask directly and remove the extra passes.

Pearson correlation with the contrastive mask reached 0.81 within the toy, collapsed to 0.08 on real GSM8K (14 problems, 1,866 tokens, self-verified hints), and inverted to −0.38 transferring from GSM8K back to the toy (−0.03 in the reverse direction).

A shuffled-hint-embedding placebo on the toy caught the reason before GSM8K even ran. Destroying hint content while keeping its marginal statistics scored 0.709 against 0.711 for the full probe and 0.709 for hidden states alone on the easier toy split. The harder split showed the same tie: 0.809 against 0.810 and 0.810, compared with 0.005 and 0.086 for token entropy alone. The linear head had memorized fixed token positions in the toy template instead of reading the hint. On real math problems, hints carry information absent from frozen linear states, so a linear probe cannot replace the extra forward passes (nonlinear or fine-tuned heads were not tested).

Shortening the hint on the toy did not offer a safe shortcut either. Compressing a 29-token worked hint into a 7-token rule summary kept overall Spearman correlation with the full mask high (+0.762 easy, +0.773 hard), yet flipped decision-token Spearman on hard instances to −0.25 because the dropped tokens carried the decision credit. (This compression check ran only on the toy and was not repeated on GSM8K.)

### The Monte Carlo check broke our own yardstick

Notice why the extra forward passes put self-hinting in a bind from the start. Forming an explicit hinted distribution creates the 3× scoring cost, whereas a single-pass value head fit to verified outcomes targets the same $`\Delta_t^{\ast}`$ without extra passes. Because the Bayes-optimal predictor of $r$ given the prefix is $`\mathbb{E}[r \mid x, y_{\lt t}]`$, outcome supervision is also immune by construction to prompting style unrelated to correctness (only correctness-correlated shortcuts can leak). Self-hinting could justify its cost and contamination only by outperforming outcome supervision against an interventional Monte Carlo credit oracle.

We ran that check on GSM8K across Qwen2.5-1.5B ($`n = 36`$ probed positions), 3B ($`n = 60`$), 7B ($`n = 48`$), and an early-fork 1.5B rerun. Prefix values were estimated by suffix resampling, $`\widehat{V}(x, y_{\lt t}) = \frac{1}{C}\sum_{c=1}^C r(x, y_{\lt t} \oplus \tilde{y}^{(c)})`$, with $`\mathrm{Beta}(0.5, 0.5)`$ smoothing before logs under a modest continuation budget $C$. Spearman correlation between the self-hinted mask and Monte Carlo $`\Delta_t^{\ast}`$ wandered around zero: +0.42 at 1.5B, −0.22 at 3B, +0.12 at 7B, and −0.06 on the early-fork rerun.

Checking the oracle itself showed why even the initial +0.42 could not be trusted. Along actively climbing winning prefixes, committing the next correct token should usually raise resampled pass probability. Yet across our first three runs, the fraction of strictly positive $`\Delta \log \widehat{V}`$ steps came in at 0.15, 0.19, and 0.27, swamped by zero-hit failures and flat-tail ties under small $C$. The fourth early-fork rerun lifted that positive fraction to 0.61 (close to a healthy climbing trace) and still yielded Spearman −0.06. Building a trustworthy Monte Carlo credit oracle takes roughly 64 to 128 continuations per position on moderate-difficulty prompts ($`V \in [0.3, 0.7]`$), focused on early value-climbing tokens and paired with a surface n-gram overlap check to catch mid-sequence copying missed by answer-span masks.

Self-hinted credit was therefore both contaminated and unfalsifiable at modest compute. Across the cheap token-credit papers we surveyed from 2025–2026 (self-conditioned, entropy-gated, and implicit-PRM methods), we found none that validated its token mask against an interventional Monte Carlo oracle. There is a simple statistical reason why dense per-token credit is so hard to measure.

## 4. Why cheap credit hits a wall

Two structural constraints explain why our Monte Carlo oracle broke on interior tokens, why cheap credit probes stall near the same ceiling, and why sequence-level baselines stay hard to beat.

### Weighing the ship's captain: levels versus differences

An old statistical riddle warns against weighing a ship's captain by weighing the ship with him aboard, weighing it without him, and subtracting two noisy scales. That exact variance asymmetry governs RLVR estimation.

Estimating a prefix's success probability *level* $`\widehat{V}(x, y_{\lt t})`$ from $C$ independent continuations has variance $`V(1 - V) / C`$, so modest $C$ measures a pass rate accurately. Estimating token credit by subtracting two independent adjacent levels, $`\Delta \widehat{V} = \widehat{V}(x, y_{\le t}) - \widehat{V}(x, y_{\lt t})`$, has variance roughly $`2 V(1 - V) / C`$ regardless of how small the true jump $`\Delta V`$ is. Its signal-to-noise ratio,

$$
\mathrm{SNR}(\Delta \widehat{V}) \;\approx\; \frac{\lvert \Delta V \rvert}{\sqrt{2 V(1 - V) / C}},
$$

collapses as $`\lvert \Delta V \rvert \to 0`$. In log-probability space ($`\Delta_t^{\ast} = \Delta \log V`$), delta-method variance scales as $`2(1 - V)/(CV)`$, blowing up additionally whenever $`V \to 0`$.

At sparse forks where $`\lvert \Delta V \rvert`$ is large, signal-to-noise stays healthy at modest $C$. Across the flat tail of an already-decided rollout where $`\Delta V \approx 0`$, dense differencing amplifies binomial noise, even though zero credit in the tail is the right answer. That single variance law accounts for four persistent empirical patterns: why our Monte Carlo oracle broke on interior GSM8K tokens, why GRPO and RLOO work reliably (consuming a level, the prompt pass rate), why learned PPO critics fell out of favor in math RLVR (differencing a noisy critic injects error into every token), and why dense process-credit methods show smaller, more seed-sensitive gains.

### One receipt, $T$ unknowns: why terminal outcomes leave token credit ambiguous

Before sampling noise even enters, assigning credit from a single final outcome is an under-determined problem. Handed a 100-dollar restaurant receipt and asked who ordered the expensive dish, staring harder at the total never recovers the split; you either watch people order (resample intermediate prefixes) or assume a rule.

For a single isolated trajectory with deterministic transitions and prompt baseline $`b(x) = V(x)`$, additive return redistribution (or 1-step value increments $`\delta_t = V(x, y_{\le t}) - V(x, y_{\lt t})`$) constrains $T$ free per-token terms through one linear equation:

$$
\sum_{t=1}^T A_t \;=\; r(x, y) - b(x).
$$

One equation cannot uniquely determine $T$ unknowns, so no sparsity assumption on an isolated rollout can recover causal credit by itself. Learned value heads such as PRIME and Synthetic Returns pool $N$ rollouts sharing prefixes and hidden features (creating an $`N \times d`$ regression problem instead of a single equation), yet still run into heavy feature correlation across adjacent tokens and the low-SNR differencing wall above.

Practical credit estimators therefore trade off across three axes: bias with respect to maximizing expected reward $`\mathbb{E}[r]`$, gradient variance, and whether the estimate actually locates the right tokens. Two distinct notions of unbiasedness are often blurred here. Under Ng, Harada & Russell's (1999) potential-based reward shaping for undiscounted episodic tasks, adding $`F_t = \Phi(x, y_{\le t}) - \Phi(x, y_{\lt t})`$ with terminal potential $`\Phi(x, y) = 0`$ shifts the return-to-go to $`r(x, y) - \Phi(x, y_{\lt t})`$, preserving optimal policies and expected policy gradients simply as a prefix baseline.

Using a 1-step difference $`A_t = \Phi(x, y_{\le t}) - \Phi(x, y_{\lt t})`$ directly as per-token credit is unbiased for $`\nabla \mathbb{E}[r]`$ only when $`\Phi = V`$ (return redistribution $`\Delta V`$). Setting $`A_t = \Delta \log V_\epsilon`$ is *not* unbiased for $`\nabla \mathbb{E}[r]`$ even with smoothed failures $`r_\epsilon \in \lbrace\epsilon, 1\rbrace`$: while $`\mathbb{E}[\log r_\epsilon \mid x, y_{\le t}]`$ is affine in binary $r$, Jensen's inequality gives $`\log \mathbb{E}[r_\epsilon \mid x, y_{\le t}] \neq \mathbb{E}[\log r_\epsilon \mid x, y_{\le t}]`$. Exact $`\Delta_t^{\ast} = \Delta \log V`$ enters the unbiased M-step multiplicatively via $`\exp(\sum_{t' \le t} \Delta_{t'}^{\ast}) = V(x, y_{\le t})/V(x)`$.

Because $V$ must be estimated in practice, RLVR methods settle into three corners:

| What the method gives up | Representative methods | Extra compute per step | Practical profile |
|---|---|---|---|
| Token localization | GRPO, RLOO, DAPO, ReMax, Optimal Reward Baselines, James–Stein shrinkage, CCA | None | Cheap and stable, near its variance floor |
| Low per-step rollout cost | VinePPO, Monte Carlo $`\Delta_t^{\ast}`$, resampling HCA | Many resampled rollouts | Unbiased token values (VinePPO cuts updates up to 9× vs. PPO) |
| Unbiased target | HAPO, PEPO, PRIME, GRPO-VPS, RLSD, SC-GRPO, RLCSD, HSD, Synthetic Returns | 0–5+ teacher-forced passes | Dense, low-variance proxy scores |

Within the third row, teacher-forced overhead ranges from zero extra passes for entropy gates (HAPO, PEPO) and one to two passes for SC-GRPO and PRIME up to roughly five passes for RLCSD (one correct hint plus wrong siblings) and per-segment answer probes for GRPO-VPS (Wang et al., 2026). In the second row, although Monte Carlo branching raises per-step generation cost, VinePPO still cuts wall-clock time up to 3× compared with PPO using a learned critic.

This table is a practical map of the trade-offs, not an impossibility theorem. By Section 2, token-level localization is an extra property useful for debugging errors and budgeting search, while the sequence M-step is already unbiased without it. Plain REINFORCE has high variance and no localization, while self-hinted credit as a multiplicative weight suffers both prompting bias and noisy localization.

### Measuring the cheap ceiling on Qwen2.5-1.5B

To see how tightly cheap estimators are capped on GSM8K, we first computed the maximum correlation *any* prefix value predictor can achieve with a single held-out binary outcome $`r \sim \mathrm{Bernoulli}(V(x, y_{\lt t}))`$. Even an exact oracle $V$ cannot correlate 1.0 with binary coin flips; its upper bound on Pearson correlation is

$$
\rho_{\max} \;=\; \operatorname{corr}(V, r) \;=\; \sqrt{\frac{\mathrm{Var}[V]}{\bar{p}(1 - \bar{p})}},
$$

where $`\bar{p} = \mathbb{E}[V]`$. With $C$ Monte Carlo continuations per prefix, an unbiased plug-in estimates $`\mathrm{Var}[V]`$ by subtracting $`\mathbb{E}[\widehat{V}(1 - \widehat{V})]/(C - 1)`$. Across $`N = 80`$ GSM8K prompts with $`C = 14`$, our logged curve used the slightly optimistic `/C` denominator (subtracting only $13/14$ of the binomial noise) and rose from 0.546 at the prompt start ($`f = 0`$, pure prompt difficulty already owned by group baselines) to 0.747, 0.804, and 0.912 at prefix fractions 0.25, 0.50, and 0.75. At $`N = 80`$, point estimates are noisy: the empirical $`\operatorname{corr}(\widehat{V}, r)`$ read 0.439 at $`f = 0`$ and slightly overshot its own upper bound at $`f = 0.75`$ (0.920 vs. 0.912). Only the rising within-trajectory increment from mid-rollout onward is reliable.

Against that Monte Carlo ceiling, we screened frozen value probes, zero-training signals, structural composition models, and two classical Deep-RL mechanisms on Qwen2.5-1.5B / GSM8K (using Pearson correlation with held-out $r$ unless noted):

| Estimator or signal | Sample | Held-out score | Monte Carlo ceiling | Main limitation |
|---|---|---|---|---|
| Frozen last-layer value probes | $`\le 460`$ examples | Pearson 0.26–0.36 | ~0.79 | Frozen 1.5B last layer, train/prefix shift |
| Zero-training reads (rating, $`P(\text{Yes})`$, entropy) | $`\le 460`$ examples | Pearson ~0, 0.15, 0.20 | ~0.79 | Weak across all zero-training readouts |
| Continuous Monte Carlo supervision | $`\le 460`$ examples | Pearson 0.35 (vs. 0.17 binary) | ~0.79 | Doubles binary baseline, still representation-limited |
| SIXO contrastive twist (rank / reg / cls) | 480 tuples | Pearson 0.284 / 0.324 / 0.268 | 0.844 | Frozen 1.5B states (LoRA and 7B untested) |
| Token entropy (vs. hint mask) | GSM8K rollouts | Spearman −0.33 to +0.25 | — | High-entropy tokens sit in flat tails |
| Answer-to-prefix attention (vs. resample sensitivity) | 45 rollouts | Spearman −0.234 | — | Confounded by sequence position |
| Additive log-odds vs. min-form (matched BCE) | 652 rollouts | Pearson 0.447 vs. 0.316 | ~0.79 | Matches PRIME's form (±0.13 test noise) |
| Within-trajectory hindsight (CCA vs. RLOO) | 652 rollouts | $`R^2`$ = 2–4% vs. 10.5% | — | Prompt difficulty dominates single-turn GSM8K |
| Synthetic Returns (overall vs. flat tail) | 703 rollouts | Pearson 0.331 (tail 0.263) | ~0.79 | Tail head can read saturated prefix level $V$ |

Three patterns emerge from this screen. First, every frozen 1.5B linear readout—last-token, mean-pooled, and concatenated value probes, verbalized 0–10 ratings ($-0.06$ to $+0.08$), continuous Monte Carlo targets (lifting a single-feature binary baseline from 0.17 to 0.35), SIXO contrastive twists (Lawson et al., 2022, evaluated against a 0.844 counted group ceiling on those 480 tuples), and structural models—bunched between 0.26 and 0.45, far below the ~0.79–0.84 interventional ceiling. Fine-tuned LoRA heads, intermediate layer sweeps, and 7B backbones were not tested here and remain open, especially since our frozen value probes were trained on full rollouts and evaluated on partial prefixes.

Free observables fared no better as token pointers. Global token entropy correlated weakly with the hint mask (Spearman −0.33 to +0.25) because high-entropy tokens sit deep in flat tails, a flaw that recent work like PEPO addresses by normalizing entropy locally against neighboring tokens (Kim & Kwak, 2026). Answer-to-prefix attention correlated negatively with resample sensitivity (Spearman −0.234, with top-attended positions scoring 0.147 vs. 0.225 for a random token) because attention rises with sequence position while resample sensitivity falls.

Second, matching the loss function on structural composition priors (462 train, 190 test balanced rollouts on frozen features) exposed a subtle trap. An initial unmatched run made weakest-link minimum-form composition ($`\min_t c_t`$) under binary cross-entropy (0.445) look far stronger than additive composition ($`\sum_t c_t`$) under mean squared error (0.215). Switching both to BCE on a controlled split reversed the verdict: additive credit in log-odds space reached 0.447 against 0.316 for minimum-form BCE, which places 99.9% of attribution mass onto the top 10% of tokens by construction at the cost of fit.

Additive credit in log-odds space under BCE is the exact functional form of PRIME's implicit process reward model (Cui et al., 2025). Nothing beat PRIME's functional form on offline frozen-feature screens, though PRIME itself trains a full fine-tuned reward backbone instead of a frozen linear head. Like $`\Delta_t^{\ast}`$, PRIME averages across all valid continuations from a prefix (avoiding single-hint path pinning), yet it differs structurally from $`\Delta_t^{\ast} = \Delta \log V`$ by operating in log-odds: $`\log \frac{V}{1 - V} = \log V - \log(1 - V)`$ diverges as $`V \to 1`$, tracking $`\Delta \log V`$ closely when $V$ is small and distorting in saturated tails.

Third, the two classical Deep-RL probes separate task effects from estimator structure. Published RLVR variance baselines—GRPO, RLOO, ReMax (Li et al., 2023), Optimal Reward Baselines (Hao et al., 2025), and James–Stein shrinkage (Zeng et al., 2025)—all cancel luck *across* rollouts. Testing within-trajectory hindsight via Counterfactual Credit Assignment (CCA; Mesnard et al., 2020) across the 652 balanced rollouts ($`\mathrm{Var}[r] = 0.2496`$, lookahead gaps of 4, 16, and 40 tokens) explained only 2–4% of outcome variance compared with 10.5% for standalone RLOO, and gave negative marginal $`R^2`$ (−0.02 to −0.14) when added on top of RLOO because between-prompt difficulty dominates GSM8K. That null is a property of single-turn GSM8K rather than long-horizon tasks where within-trajectory variance is large.

By contrast, Synthetic Returns (Raposo et al., 2021; 498 train, 205 test balanced rollouts) overfit heavily (0.989 train, 0.331 test) and showed almost zero correlation with $`\Delta V`$ (+0.043), while keeping +0.263 correlation with $r$ inside flat tails ($`\lvert \Delta V \rvert \lt 0.02`$). Even granting that an additive head $`c(x, y_{\lt t})`$ in a decided tail can leak the saturated level $`V(x, y_{\lt t})`$ instead of measuring marginal token credit, additive and differenced estimators clearly carry different blind spots. Stacking credit estimators fails to pay off on single-turn math because $`T_{\text{eff}} \approx 1`$, not because every estimator computes the same signal.

## 5. Measuring GSM8K directly: sparse forks, search headroom, and asymmetric failures

If cheap token credit stalls near a low ceiling while Section 2 predicts that $`T_{\text{eff}} \approx 1`$ shifts leverage to search and diversity, we should measure both quantities directly on GSM8K at 1.5B.

### Search headroom and effective horizon

Sampling $`B = 24`$ completions per prompt at temperature 1.0 across $`N = 100`$ GSM8K prompts lifted unbiased accuracy on Qwen2.5-1.5B from pass@1 = 0.248 to pass@24 = 0.850, a 3.4× coverage jump. An important protocol confound sits behind that 0.248 figure: we capped generation at 200 tokens, which truncates longer chains of thought and turns slow correct traces into failures compared with Qwen2.5-1.5B-Instruct's ~73% unconstrained greedy GSM8K accuracy (while last-number fallback parsing credits some lucky guesses). Because truncation inflates the gap between single draws and best-of-24, we treat our local jump—including 74% recovery within 24 draws across the 57 hard prompts with pass@1 < 0.25—as a directional check alongside Yue et al.'s (2025) full-length evaluations.

On a separate batch of $`N = 120`$ prompts at group size $`G = 8`$, roughly 24% of GRPO groups carried zero gradient (23% all-fail and 2% all-pass after integer rounding). Dropping those 24% zero-gradient groups recovers about 1.32× active gradient steps, mirroring DAPO's dynamic sampling (Yu et al., 2025), at the cost of ~1.32× rollout oversampling unless historical prompt pass rates are reused across epochs.

To measure $`T_{\text{eff}}`$ directly, we probed Monte Carlo $`V(x, y_{\lt t})`$ across $`N = 50`$ rollouts at nine prefix fractions with $`C = 10`$ continuations per prefix. Only 25.1% of prefix positions lay in the unsaturated band $`V \in (0.15, 0.85)`$; three-quarters of a typical rollout is already decided near 0 or 1. Rollouts averaged 1.04 large transitions ($`\lvert \Delta V \rvert \gt 0.25`$), with 86% showing two or fewer. Because $`C = 10`$ has binomial-difference standard error $`\sqrt{2 \times 0.25 / 10} \approx 0.22`$ at $`V = 0.5`$, the 25.1% unsaturated-fraction figure is the cleaner indicator; an independent 60-prompt probe similarly read 0.62 large jumps per rollout. Even allowing for the 200-token cap's influence on late drops, most prefixes on GSM8K at 1.5B spend very little time undecided.

### Why wins and losses need different updates

Most token-credit algorithms multiply a signed sequence advantage by a single shared token mask, treating winning and losing rollouts symmetrically. In binary verifiable reasoning, wins and losses pose different problems.

On a winning trajectory, individual forks still carry non-uniform $`\Delta_t^{\ast}`$, yet uniform positive weighting across the full completion is already an unbiased estimator of the M-step target $`\pi^{\ast}`$: the policy needs to reproduce the entire winning derivation, including the routine steps that kept it on track. On a losing trajectory, uniform negative gradients actively punish sound reasoning prefixes written before the first fatal mistake. Localized failure credit should protect the good prefix and focus penalty around the value drop, while separating sequence-level scaling from within-sequence mask normalization (since re-normalizing a gated mask to mean one restores full penalty mass onto already-doomed trajectories).

To test how often failures actually show a sharp single break, we ran a consolidated 60-prompt group-structure probe ($`G = 12`$ rollouts, $`C = 8`$ continuations, analyzing one rollout per prompt). Trajectories partitioned into three regimes: 13% winners (uniform imitation), 67% recoverable losers (where siblings or branches still succeed), and 20% dead prompts (zero winners in budget, where grinding on-policy RL applies pure overtraining pressure).

Inside that 67% recoverable slice, 45% of failed rollouts (18 of 40) showed a single value drop of at least 0.15. The remaining 55% either drifted downhill across multiple slips or started on hard prompts with $`V(x) \lt 0.15`$ where a single drop of 0.15 is mathematically impossible. When a sharp drop appeared, resampling from before the steepest drop recovered the right answer at 0.403, versus 0.278 from an independent random prefix and 0.090 from after the drop—a 4.5× before-versus-after cliff and a 1.45× margin over random, given an oracle Monte Carlo value at coarse ±20% positional resolution.

On the 20% dead prompts, in-policy branching off failed prefixes rescued only 0.156 at the best prefix and 0.073 on average, compared with 0.362 on the recoverable control. That translates to roughly 6–7 branches per rescued gradient even if an oracle picks the best prefix (and ~14 at an average prefix), making curriculum routing or external scaffolding competitive with in-policy branching.

### Branching winners clones correlated suffixes

While measuring prefix values ($`N = 30`$ prompts), one result looked deceptively good: continuing from a *winning* rollout's prefix at fractions $`f = 0.3, 0.5,`$ and $0.7$ succeeded at 0.481, 0.628, and 0.731—two to three times a fresh draw, and 3.6× to 10.3× a losing prefix (0.133, 0.061, and 0.075). Briefly, branching off winners looked like a cheap way to pack more successes into every batch.

Checking whether branched winners were genuinely independent samples reversed that conclusion ($`n = 24`$ prompts). Full-text distinct-signature ratio (the fraction of unique equation/answer traces) dropped from 0.921 for independent draws to 0.760, 0.641, and 0.510 with branch depth, though shared prefixes mechanically depress full-text diversity. Switching to pairwise *suffix* diversity (mean pairwise token dissimilarity across continuations alone) still showed a clear drop from 0.86–0.88 for independent draws down to 0.751, 0.667, and 0.648 at $`f = 0.3, 0.5,`$ and $0.7$. Amplifying winners inside already-live groups reinforces correlated copies and adds mode-collapse pressure. Scaling results in the literature mark the exact boundary: prefix conditioning helps when rescuing dead or starved prompts (Setlur et al., 2026; Zhang et al., 2025), whereas inflating already-live groups trades away diversity.

### Overtraining and policy collapse across model scales

Separate from offline branching correlation, short single-seed GRPO runs highlighted how multi-step policy collapse behaves across model capability. On hard 0.5B prompts (16 train, 10 held-out, 32 steps), plain GRPO drove rollout diversity (mean pairwise completion dissimilarity) down from 0.83 to 0.10. Multi-sample held-out pass@k fell from 0.70 to 0.30 (7/10 to 3/10, Fisher $`p = 0.18`$), with no detectable pass@1 gain (0.16 to 0.20, inside ±0.15 noise). Adding an entropy floor ($`\beta_{\text{ent}} = 0.02`$) kept diversity at 0.97 and held-out pass@k at 0.80 (8/10 vs. 3/10, Fisher $`p = 0.07`$).

On learnable hard 1.5B prompts (24 train, 12 held-out, pass@1 $`\in [0.03, 0.20]`$, 50 steps; only the baseline GRPO arm completed), the trajectory looked very different. Pass@1 climbed from 0.181 to 0.500, unbiased pass@4 rose from 0.504 to 0.937, pass@12 moved from 0.833 to 1.000, and diversity remained near ceiling (1.000 to 0.958), ending just as prompts entered saturation.

Read alongside longer 300-step studies, those two snapshots fit one consistent picture. *The Reasoning Boundary Paradox* (Nguyen et al., 2025), *Understanding Diversity Collapse in RLVR via the Lens of Overtraining* (Yuan et al., 2026), and *RL-PLUS* (Dong et al., 2025) show that collapse severity tracks the fraction of updates spent overtraining: severe capability mismatch drives that fraction toward 100% from step one (fast collapse at 0.5B), whereas capable models stay healthy while actively learning and degrade once prompts saturate.

Two recent mechanistic studies sharpen where and how that collapse unfolds. Zhou & Li (2026) find that per-token likelihood shifts under RLVR are 11× to 16× larger *before* the first major reasoning step than downstream; supplying an unselected opening prefix jumps completion rates on low-access paths from 0.018 to 0.212, confirming our early-fork picture. Yu & Dieng (2026) show directly that sound strategies disappear whenever they start rare, because binary RLVR rewards initial frequency over strategy quality.

## 6. Mapping the field through late 2026, structural escapes, and open questions

Stepping back to the full 2025–2026 literature, the probabilistic collapse of Section 2 and the measurements of Sections 3–5 sort the field without much guesswork.

### The single-turn credit landscape and the six assumptions that bound it

Most single-turn token-credit methods fall into three groups based on how they estimate prefix value $V$:

- *Re-scoring with a verified solution* (SC-GRPO, RLCSD, RLSD): teacher-force rollouts under a verified hint, trading extra scoring passes against style drift (SC-GRPO's unsigned KL weight), shifting targets (RLCSD's wrong-hint contrast), or answer copying (RLSD's answer-only hint).
- *Estimating prefix pass rates and taking differences* (PRIME, GRPO-VPS, VinePPO): span implicit log-odds heads (PRIME), segment-level answer-confidence probes (GRPO-VPS; Wang et al., 2026), and Monte Carlo rollouts (VinePPO).
- *Finding where a failed rollout breaks away* (HSD, SCPO, VPPO, SRPO): localize where a failed trace diverges from a reference solution, drops under a process reward model, or triggers a self-localized counterfactual reset (SRPO; Samanta et al., 2026), while SCPO's cross-encoder plugin targets multi-step LLM agents and reports a null on math reasoning (Xu et al., 2026).

Standing outside all three, HAPO and PEPO estimate no value and gate solely on global or context-relative next-token entropy.

Across single-turn binary math, every major mechanism is now heavily occupied. Persistent group-free empirical-Bayes prompt baselines appear in SPO (Xu & Ding, 2025). Re-spending the $G$-rollout budget as a branching tree where empirical subtree pass rates count prefix value without a learned head is published as TreeRL (Hou et al., 2025), entropy-gated FR3E (Zheng et al., 2025), pivot-gated DEEP (Guo et al., 2026), and rollout-tree Monte Carlo RTMC (Wang et al., 2026). Failure-side prefix protection and reset credit appear in ELPO (Liang et al., 2026), VPPO (Liu et al., 2026), and SRPO (Samanta et al., 2026), alongside older Deep-RL credit ideas such as RUDDER (Arjona-Medina et al., 2019), Shapley masking, and gradient-saliency methods.

Because Section 2's collapse argument is easy to over-apply, the table below sets all six of its assumptions beside the real practices where each breaks:

| Assumption | What breaks it in practice | What changes when it breaks | Active work |
|---|---|---|---|
| Binary pass/fail reward $r$ | Unit-test pass rates, rubrics, soft graders | Winning traces can be ranked against each other | Code test suites, rubric pipelines |
| Single frozen EM step | Multi-step online training | Faster-distilling winners steer future mode coverage | Curriculum and faithfulness filtering |
| On-policy sampling | Replay buffers and stale rollouts | Token importance ratios and staleness controls matter | AR3PO, ExGRPO, DyJR |
| Expectation-level updates | Variable lengths, std scaling, PPO clipping | Length and clip terms shift effective token weights | Dr.GRPO, DAPO |
| Short effective horizon ($`T_{\text{eff}} \approx 1`$) | Multi-turn tool use and coding agents | Within-trajectory variance makes step credit first-order | RTMC, ELPO, CVT-RL, Self-Credit |
| Verifier equals true goal | Answer checkers as proxies for valid reasoning | Down-weighting shortcuts changes the training target | Measurement-gap audits (Wu et al., 2025b) |

The fourth row explains why 2025's most reliable training improvements (Dr.GRPO and DAPO) came from length normalization and clipping rather than token credit. The fifth row explains why credit assignment kept migrating toward multi-turn agentic benchmarks throughout 2026: RTMC reports +3.2 percentage points pass@1 on SWE-bench Verified, ELPO targets tool-integrated reasoning, CVT-RL introduces step-level counterfactual credit for long-horizon agents (Meng, 2026), and Self-Credit adds intra-group turn-level rescaling for long-horizon agentic RL (Yin et al., 2026). Where effective horizon is large, uniform sequence broadcast genuinely breaks down and step-level credit becomes first-order.

### Three mechanisms that break out of the single-turn binary box

Outside long-horizon agents, two mathematical mechanisms escape the binary collapse directly, and a third operates strictly off-policy.

#### Hint-guided proposals, tiny importance weights, and avoiding hint dependence

Because on-policy policy gradients put zero reward gradient on unsampled trajectories, tabular policies strictly sharpen and keep large-$k$ pass@k bounded by the base model (Yue et al., 2025). Neural networks can still shift mass onto unseen completions via parametric generalization, the mechanism behind prolonged KL-reset training (ProRL; Liu et al., 2025), two-stage dense-to-binary grokking transitions (DELTA-Code; Sun et al., 2025), and Bayesian Boundary Gating away from saturated prompts (Yuan et al., 2026)—which is why Wu et al. (2025a) titled their analysis *"The Invisible Leash: Why RLVR May or May Not Escape Its Origin."*

Reaching rare solutions deliberately requires sampling from a proposal distribution $q$ outside $`\pi_{\text{old}}`$, such as higher temperature, external tools, or a hint prefix. Consider a proposal $`q_h`$ that forces prefix $`h_{1:m}`$ and samples the rest of the completion on-policy from $`\pi_{\text{old}}`$. Because $`q_h`$ alone never generates completions outside that prefix, unbiased importance sampling over $`\pi_{\text{old}}`$ mixes hinted and unhinted rollouts, $`q = (1 - \alpha)\pi_{\text{old}} + \alpha q_h`$, or randomizes across covering prefixes.

On any forced-prefix completion, every continuation token cancels out of the pure ratio $`\pi_{\text{old}}(y \mid x)/q_h(y \mid x) = \pi_{\text{old}}(h_{1:m} \mid x)`$. That cancellation creates an immediate bottleneck: a genuinely useful hint that $`\pi_{\text{old}}`$ would rarely generate (surprisal $`S = -\log \pi_{\text{old}}(h_{1:m} \mid x)`$ nats) carries exponential importance weight $`e^{-S}`$. Mixed alongside unhinted draws, rare hinted winners get exponentially crushed weight ($`\sim e^{-S}/\alpha`$). Across heterogeneous hints with different surprisals $`S_i`$, the least surprising hints dominate and collapse the effective sample size $`\mathrm{ESS} = (\sum_i w_i)^2 / \sum_i w_i^2 \to 1`$.

Sequential Monte Carlo resampling repairs ESS while preserving consistency. In twisted SMC (Zhao et al., 2024), incremental weights

$$
w_t \;=\; \frac{\pi_{\text{old}}(y_t \mid x, y_{\lt t})}{q(y_t \mid x, y_{\lt t})}\,\frac{\widehat{\psi}(x, y_{\le t})}{\widehat{\psi}(x, y_{\lt t})}
$$

keep the estimator consistent for *any* strictly positive intermediate guidance function $`\widehat{\psi}`$ (given exact terminal indicator $`\widehat{\psi}(x, y) = r(x, y)`$ and covering proposal support): weak guidance lowers ESS instead of biasing the target. Proposal-side search therefore needs only a useful ranking signal instead of a calibrated regression head, explaining why Section 4's frozen value-probe ceiling closes cheap credit heads without closing proposal-side search. (In our own dead-prompt twisted-SMC check using the weak 0.33 frozen BCE head as guidance, healthy ESS ~5/10 simply tied plain sampling because the guidance was too weak to steer; exact self-hint proposal weighting was never run in training.)

Changing the hint's role also dissolves prompting contamination. Used as a multiplicative token weight, prompting artifacts bias the gradient directly. Used as a future-conditioned CCA baseline or an importance-weighted proposal, contamination degrades only variance reduction or ESS while leaving the target unbiased. The practical obstacle in the proposal role is teaching the model to solve problems without the hint, instead of depending on the hint or imitating shortcut rationales—the exact problem tackled by Scaf-GRPO (Zhang et al., 2025), PrefixRL (Setlur et al., 2026), HHD (Wang et al., 2026, reporting +8% on SWE-bench Verified via scaffolded self-distillation), and HiLL (Xia et al., 2026).

#### Why KL penalties don't balance multiple solutions, and what FlowRL changes

KL penalties against $`\pi_{\text{old}}`$ stay inside the exponential tilt family $`\pi_\tau(y \mid x) \propto \pi_{\text{old}}(y \mid x)\,\exp(r(x, y)/\tau)`$. Conditioning on binary winners ($`r = 1`$) cancels the constant factor $`e^{1/\tau}`$:

$$
\pi_\tau(y \mid x, r = 1) \;=\; \frac{\pi_{\text{old}}(y \mid x)\,e^{1/\tau}}{\sum_{y': r(x, y') = 1}\pi_{\text{old}}(y' \mid x)\,e^{1/\tau}} \;=\; \pi_{\text{old}}(y \mid x \mid r = 1).
$$

For every temperature $`\tau \gt 0`$, KL regularization slows collapse yet preserves the exact rich-get-richer imbalance of $`\pi_{\text{old}}`$ among winners. A raw token-level entropy bonus ($`\mathbb{E}_\pi[r] + \alpha H(\pi)`$) leaves that tilt family in principle, yet fails in practice for a different reason: over all $`\lvert \mathcal{V} \rvert^T`$ strings, a large entropy weight pushes mass onto nonsensical or wrong continuations, while a small weight leaves the KL and trust-region anchor in charge.

GFlowNet trajectory balance (Malkin et al., 2022; FlowRL, Zhu et al., 2025) tackles this directly by dropping $`\pi_{\text{old}}`$ and fitting the normalized target $`\pi_{\text{GFN}}(y \mid x) \propto \exp(\eta\,r(x, y))`$ with inverse temperature $`\eta \gt 0`$ (adding $1/T$ length normalization in FlowRL so long strings remain tractable over vocabulary space). Conditioned on winning, $`\pi_{\text{GFN}}`$ is uniform over binary winners and balances distinct solutions directly; FlowRL reports roughly +10% over GRPO on 32B math benchmarks with ~2× diversity.

Dropping $`\pi_{\text{old}}`$ creates a sharp estimation barrier. Keeping $`\pi_{\text{old}}`$ in the target ($`\propto \pi_{\text{old}} f(r)`$) lets GRPO's on-policy group mean $`\widehat{Z}(x) = \frac{1}{G}\sum_i f(r_i)`$ estimate the normalizing constant cheaply at low variance, yet forfeits mode balancing. Dropping $`\pi_{\text{old}}`$ turns $`Z(x) = \sum_y \exp(\eta\,r(x, y))`$ into a sum over vocabulary space instead of an expectation under $`\pi_{\text{old}}`$. Raw group importance sampling, $`\log \widehat{Z} = \operatorname{logsumexp}_i(\eta r_i - \log q(y^{(i)} \mid x)) - \log G`$, then suffers extreme $1/q$ variance on long chains of thought, explaining why FlowRL trains a partition network $`Z_\phi(x)`$ instead of reusing group pass rates.

That estimation barrier also motivated recent alternatives such as $`\beta`$-Bregman Policy Optimization (Hou et al., 2026), which preserves diversity via information projection instead of uniform vocabulary balancing. Meanwhile, the broader debate over coverage-shaped objectives remains open (compare Pass@k Training in Chen et al., 2025 with Yu's vanishing-signal critique, 2025).

#### Off-policy replay and doubly-robust estimation

Off-policy experience replay (AR3PO, ExGRPO, DyJR) opens a third statistical niche. In on-policy policy gradients, a direct action-value model acts only as an action-dependent control variate whose analytical gradient and sample term cancel in expectation. Strictly off-policy, doubly-robust estimation combines a direct value model with importance-weighted residuals to curb ratio variance while staying unbiased whenever either factor is accurate. While step-level off-policy counterfactual credit has entered long-horizon agents (CVT-RL; Meng, 2026), token-level doubly-robust fusion with a process-reward direct model remains an unimported estimator family requiring training-scale replay to evaluate.

### A falsifiable prediction and two open measurement questions

One empirical tension remains and deserves a direct accounting. Our analysis predicts that on strictly binary, single-turn, short-horizon math RLVR ($`T_{\text{eff}} \approx 1`$), per-token credit acts mostly on variance and convergence speed, yielding modest, setup-sensitive margins over strong sequence baselines like GRPO and RLOO. Yet prominent credit papers report sizable headline gains: PRIME reports +6.9% math performance and 2.5× sample efficiency over outcome-only RLOO (+15.1% average benchmark gain over SFT), and SC-GRPO reports roughly +8.1% over GRPO averaged across five benchmarks spanning math, code, and agentic tasks. (VinePPO's up to 9× fewer gradient steps is measured against PPO with a learned critic, which Section 4 already predicts will struggle under noisy differencing.)

Two explanations divide that space. Single-turn binary math margins may shrink under matched forward-pass budgets, multiple seeds, and saturation controls (the matched-compute evaluation protocol advocated by Wu et al., 2025b). Or durable gains may concentrate inside the rows of our Section 6 table where the binary collapse breaks: code and agentic horizons, fractional test suites, off-policy reuse, or clipping structure. That yields a clear falsifiable prediction. Under binary terminal rewards on single-turn math with matched compute and multi-seed controls, large single-turn token-credit gains over GRPO and RLOO will not survive replication, while durable credit gains will persist wherever horizon length, reward granularity, or off-policy structure breaks the collapse.

Two open measurement questions stand out as worth running at modest compute.

First, nobody has placed sequence baselines, PRIME-form heads, trainable level-supervised PRIME heads (trained directly on counted group pass rates to test whether a trainable backbone clears our 0.45 frozen ceiling without extra deployment passes), Synthetic Returns, Monte Carlo estimators across $C$, and uncertainty-shrunk blends onto one shared rollout corpus. Every cheap credit method in the current literature consumes point estimates as if noise-free; even HAPO gates by how uncertain the model is about the next token instead of how noisy the credit estimate itself is ($`\sigma_t^2`$). Given a prior variance $`\sigma_0^2`$ over true token credit, shrinking a cheap log-ratio estimate $`\hat{\Delta}_t`$ toward zero via $`\bar{\Delta}_t = \frac{\sigma_0^2}{\sigma_0^2 + \sigma_t^2}\,\hat{\Delta}_t`$ (using disagreement between two cheap credit estimators as a free variance proxy for multiplicative weights $`\exp(\bar{\Delta}_t)`$) would let high-agreement forks deviate while collapsing flat-tail noise back to uniform credit. Charting bias, variance, and oracle agreement across that whole frontier on one dataset would settle which estimator corner actually pays at fixed compute.

Second, and deeper, we still do not know which ingredient causes RL to build genuinely new reasoning paths beyond the base model's pass@k. Every published support-expansion result (ProRL, DELTA-Code, Bayesian Boundary Gating) bundles four or five modifications on 7B+ models where true support mass cannot be measured directly, while recent theory (*On the Emergence of Implicit Curriculum in RLVR*; Huang et al., 2026) studies finite-group composition with atomic skills held fixed.

A from-scratch 10M–50M transformer trained on a constructed two-skill composition task where both atomic skills exist in pretraining yet initial composition probability is negligible ($`P_{\pi_{\text{old}}}(\text{composed}) \approx 0`$, so $`\mathrm{pass@}B \approx 0`$ at practical budgets $B$) would turn sharpening versus support expansion into an exact experiment. Running a multi-seed $`2 \times 2`$ factorial over experience replay and dense stage rewards while tracking exact probability mass on valid compositions alongside exact $V$, $`\pi^{\ast}`$, and $`\Delta_t^{\ast}`$ would trade 7B transfer certainty for direct observability. That experiment would finally show which mechanisms move probability mass onto new reasoning paths instead of sharpening the ones already inside the base distribution.

## References

- P. Dayan & G. E. Hinton. Using EM for reinforcement learning. *Neural Computation*, 1997.
- A. Y. Ng, D. Harada, & S. Russell. Policy invariance under reward transformations. *ICML*, 1999.
- S. Levine. Reinforcement learning and control as probabilistic inference. arXiv:1805.00909.
- J. A. Arjona-Medina et al. RUDDER: Return decomposition for delayed rewards. arXiv:1806.07857.
- X. B. Peng et al. Advantage-weighted regression (AWR). arXiv:1910.00177.
- A. Harutyunyan et al. Hindsight credit assignment (HCA). arXiv:1912.02503.
- T. Mesnard et al. Counterfactual credit assignment (CCA). arXiv:2011.09464.
- D. Raposo et al. Synthetic returns for long-term credit assignment. arXiv:2102.12425.
- E. Zelikman et al. STaR: Bootstrapping reasoning with reasoning. arXiv:2203.14465.
- T. Korbak, E. Perez, & C. L. Buckley. RL with KL penalties is better viewed as Bayesian inference. arXiv:2205.11275.
- D. Lawson et al. SIXO: Smoothing inference with twisted objectives. arXiv:2206.05952.
- N. Malkin et al. Trajectory balance: Improved credit assignment in GFlowNets. arXiv:2210.00580.
- Z. Li et al. ReMax: A simple, effective, and efficient reinforcement learning method for aligning large language models. arXiv:2310.10505.
- Z. Shao et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models (GRPO). arXiv:2402.03300.
- A. Ahmadian et al. Back to basics: Revisiting REINFORCE style optimization for learning from human feedback in LLMs (RLOO). arXiv:2402.14740.
- S. Zhao et al. Probabilistic inference in language models via twisted sequential Monte Carlo. arXiv:2404.17546.
- A. Kazemnejad et al. VinePPO: Refining credit assignment in RL training of LLMs. arXiv:2410.01679.
- G. Cui et al. PRIME: Process reinforcement through implicit rewards. arXiv:2502.01456.
- Q. Yu et al. DAPO: An open-source LLM reinforcement learning system at scale. arXiv:2503.14476.
- Z. Liu et al. Understanding R1-Zero-like training: A critical perspective (Dr.GRPO). arXiv:2503.20783.
- W. Xiong et al. A minimalist approach to LLM reasoning: From rejection sampling to Reinforce (RAFT++). arXiv:2504.11343.
- Y. Yue et al. Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model? arXiv:2504.13837.
- Y. Hao et al. On-policy RL with optimal reward baseline. arXiv:2505.23585.
- M. Liu et al. ProRL: Prolonged reinforcement learning expands reasoning boundaries in LLMs. arXiv:2505.24864.
- R. Shao et al. Spurious rewards: Rethinking training signals in RLVR. arXiv:2506.10947.
- Z. Hou et al. TreeRL: LLM reinforcement learning with on-policy tree search. arXiv:2506.11902.
- T. Zheng et al. FR3E: First return, entropy-eliciting explore. arXiv:2507.07017.
- F. Wu et al. The invisible leash: Why RLVR may or may not escape its origin. arXiv:2507.14843 (2025a).
- Y. Dong et al. RL-PLUS: Countering capability boundary collapse of LLMs in reinforcement learning with hybrid-policy optimization. arXiv:2508.00222.
- Z. Chen et al. Pass@k training for adaptively balancing exploration and exploitation of large reasoning models. arXiv:2508.10751.
- Z. Xu & Z. Ding. Single-stream policy optimization (SPO). arXiv:2509.13232.
- X. Zhu et al. FlowRL: Matching reward distributions for LLM reasoning. arXiv:2509.15207.
- Y. Sun et al. RL grokking recipe: How does RL unlock and transfer new algorithms in LLMs? (DELTA-Code). arXiv:2509.21016.
- F. Wu et al. Position: The hidden costs and measurement gaps of reinforcement learning with verifiable rewards. arXiv:2509.21882 (2025b).
- Y. Zhang et al. AR3PO: Improving sampling efficiency in RLVR through adaptive rollout and response reuse. arXiv:2509.25808.
- P. M. Nguyen et al. The reasoning boundary paradox: How reinforcement learning constrains language models. arXiv:2510.02230.
- R. Zhan et al. ExGRPO: Learning to reason from experience. arXiv:2510.02245.
- A. Karan & Y. Du. Reasoning with sampling: Your base model is smarter than you think. arXiv:2510.14901.
- X. Zhang et al. Scaf-GRPO: Scaffolded group relative policy optimization for enhancing LLM reasoning. arXiv:2510.19807.
- G. Zeng et al. Shrinking the variance: Shrinkage baselines for reinforcement learning with verifiable rewards. arXiv:2511.03710.
- Y. Yu. Pass@k metric for RLVR: A diagnostic tool of exploration, but not an objective. arXiv:2511.16231.
- A. Setlur et al. Reuse your FLOPs: Scaling RL on hard problems by conditioning on very off-policy prefixes (PrefixRL). arXiv:2601.18795.
- H. Liu et al. Save the good prefix: Precise error penalization via process-supervised RL to enhance LLM reasoning (VPPO). arXiv:2601.18984.
- X. Ji et al. Scalable power sampling: Unlocking efficient, training-free reasoning for LLMs via distribution sharpening. arXiv:2601.21590.
- Q. Liang et al. Learning from the irrecoverable: Error-localized policy optimization for tool-integrated LLM reasoning (ELPO). arXiv:2602.09598.
- Y. Guo et al. Deep dense exploration for LLM reinforcement learning via pivot-driven resampling (DEEP). arXiv:2602.14169.
- Y. Huang et al. On the emergence of implicit curriculum in RLVR learning dynamics. arXiv:2602.14872.
- L. Li et al. DyJR: Preserving diversity in reinforcement learning with verifiable rewards via dynamic Jensen-Shannon replay. arXiv:2603.16157.
- Y. Xia et al. Learning to hint for reinforcement learning (HiLL). arXiv:2604.00698.
- C. Yang et al. Self-distilled RLVR (RLSD). arXiv:2604.03128.
- T. Wang, S. Zheng, & X. Xu. RTMC: Step-level credit assignment via rollout trees. arXiv:2604.11037.
- Y. He et al. Where hindsight credit can reside: A signed-capacity view of token updates in RLVR (HAPO). arXiv:2604.11056.
- J. Wang et al. GRPO-VPS: Enhancing group relative policy optimization with verifiable process supervision for effective reasoning. arXiv:2604.20659.
- S. Wang et al. Hindsight hint distillation: Scaffolded reasoning for SWE agents from CoT-free answers (HHD). arXiv:2605.11556.
- A. Samanta et al. Credit assignment with resets in language model reasoning (SRPO). arXiv:2605.25507.
- R. Meng. Policy-conditioned counterfactual credit for verifiable reinforcement learning of long-horizon language agents (CVT-RL). arXiv:2606.05263.
- L. Pan et al. RLCSD: Reinforcement learning with contrastive on-policy self-distillation. arXiv:2606.11709.
- S. Yuan et al. Understanding diversity collapse in RLVR via the lens of overtraining. arXiv:2606.15455.
- Y. Li, S. Hong, & T. Lan. Localizing credit at the divergence: Path-conditioned self-distillation for LLM reasoning (HSD). arXiv:2606.15576.
- Y. Shan et al. Learning from own solutions: Self-conditioned credit assignment for reinforcement learning with verifiable rewards (SC-GRPO). arXiv:2606.18810.
- P. Xu et al. Semantic consistency policy optimization for reinforcement learning of LLM agents (SCPO). arXiv:2606.25852.
- Q. Zhou & R. Li. Locked at the entrance, open inside: Where RLVR narrows the solution space. arXiv:2608.29188.
- Y. Kim & N. Kwak. Advancing entropy-level credit assignment in RLVR via proximal entropy policy optimization (PEPO). arXiv:2609.39402.
- F. Yin et al. Self-Credit: Credit assignment for long-horizon agentic RL via intra-group rescaling. arXiv:2610.28388.
- S. X. Yu & A. B. Dieng. Diversity collapse in RLVR: Even good strategies die if they start rare. *OpenReview*, 2026.
- Y. Hou et al. Diversity-preserving RLVR via information projection ($`\beta`$-Bregman policy optimization). arXiv:2612.38168.
