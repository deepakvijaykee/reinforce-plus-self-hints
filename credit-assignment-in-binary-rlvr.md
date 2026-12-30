# Credit Where Credit Isn't Due: Binary RLVR as Search and Distill

## 1. A puzzle in reasoning RL

In a standard step of reinforcement learning with verifiable rewards (RLVR), a language model receives a math prompt, samples a group of candidate solutions, and checks each final answer with a binary verifier. Algorithms like GRPO (Shao et al., 2024) and RLOO (Ahmadian et al., 2024) turn those pass/fail scores into one scalar advantage per completion and broadcast that same number to every token in the response.

Anyone reading a chain-of-thought rollout immediately senses something crude about that update. Out of three hundred tokens, most are boilerplate formatting, connective wording, or mechanical algebra forced by earlier lines. Only a handful of decisions determine whether the solution succeeds or fails. Letting $x$ denote the prompt, $y = (y_1, \dots, y_T)$ a completion sampled from the current policy $\pi_{\text{old}}$, and $A(x, y)$ its sequence-level advantage, the on-policy gradient at $\pi_\theta = \pi_{\text{old}}$ reads

$$
\nabla_\theta J(\theta) = \mathbb E_{x, y \sim \pi_{\text{old}}}\left[\sum_{t=1}^T A_t \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right], \qquad A_t \equiv A(x, y),
$$

where $J(\theta) = \mathbb E_{x, y \sim \pi_\theta}[r(x, y)]$ is expected binary reward and $y_{\lt 1}$ is the empty prefix. Spreading a single sequence bit uniformly across every token looks like an obvious defect waiting for per-token credit assignment.

Through 2025 and 2026, that intuition drove four distinct families of token-credit methods. Implicit process reward models such as PRIME infer dense token scores from binary outcome labels (Cui et al., 2025). Rollout-branching methods such as VinePPO resample continuations from intermediate reasoning steps to estimate step values by Monte Carlo (Kazemnejad et al., 2024). Entropy-gating methods such as HAPO and PEPO concentrate updates on high-uncertainty tokens (He et al., 2026; Kim & Kwak, 2026). Finally, self-conditioned methods such as RLSD, RLCSD, SC-GRPO, and HSD place a verified solution in context and use the model itself to score which tokens mattered (Yang et al., 2026; Pan et al., 2026; Shan et al., 2026; Li et al., 2026).

Right beside all of that machinery sit two stubborn empirical results. Xiong et al. (2025) benchmarked minimal rejection-sampling baselines on Qwen2.5-Math-7B-base, starting from 23.6% base accuracy (average@16). Plain supervised fine-tuning on verified winners (vanilla RAFT) reaches 52.3% before stalling from entropy collapse. Adding importance sampling and PPO clipping on positive samples alone (RAFT++), while discarding every failed rollout and keeping uniform token weights, jumps to 56.1%. Full GRPO reaches 56.3%, and PPO with a learned critic reaches 52.5%. Even more strikingly, training-free power sampling from the base model's own likelihoods matches GRPO's single-sample math and code accuracy with no verifier and no parameter updates (Karan & Du, 2025; Ji et al., 2026).

If uniform imitation of your own winners nearly ties GRPO, what work is per-token credit actually doing?

We did not enter this investigation as skeptics. We set out to build another self-conditioned credit allocator: place a verified solution in context, re-score the model's own rollout, and subtract a format-matched blank hint so prompting style would cancel out. Before writing a trainer, we checked whether our hinted token weights actually matched counterfactual Monte Carlo credit on a controlled toy task and on GSM8K. That diagnostic broke our method, broke our Monte Carlo yardstick along with it, and sent us back to basic probability to work out what binary RLVR actually optimizes.

## 2. What token credit is, and why binary rewards collapse the update

Most of the confusion around token credit clears up once we write a single RLVR update as conditioning a rollout policy on success.

### Conditioning on binary success reduces the target to STaR

Let $\pi_{\text{old}}(y \mid x)$ be the frozen rollout policy, $\pi_\theta$ the trainable policy, and $r(x, y) \in \lbrace 0, 1 \rbrace$ the binary verifier score. Let $V(x) = \mathbb E_{y \sim \pi_{\text{old}}}[r(x, y)]$ be the prompt's pass rate under $\pi_{\text{old}}$. Whenever $V(x) \gt 0$, conditioning $\pi_{\text{old}}$ on getting the answer right defines the winning distribution

$$
\pi^{\ast}(y \mid x) = P_{\pi_{\text{old}}}(y \mid x, r = 1) = \frac{\pi_{\text{old}}(y \mid x) r(x, y)}{V(x)}.
$$

With a binary reward, $\pi^{\ast}$ is concrete and simple. Sample completions from $\pi_{\text{old}}$, throw away every wrong answer, and the distribution of the survivors is $\pi^{\ast}$. Because a pass/fail bit cannot rank one correct derivation ahead of another, $\pi^{\ast}$ preserves the exact relative probabilities of $\pi_{\text{old}}$ across winning solutions.

This same target emerges from standard KL-regularized RL (Levine, 2018; Korbak et al., 2022). Maximizing $\mathbb E_\pi[r] - \tau D_{\mathrm{KL}}(\pi \Vert \pi_{\text{old}})$ with KL temperature $\tau \gt 0$ yields the exponentially tilted optimum

$$
\pi_\tau^{\ast}(y \mid x) \propto \pi_{\text{old}}(y \mid x) \exp\big(r(x, y) / \tau\big),
$$

which converges to $\pi^{\ast}$ as $\tau \to 0^+$ whenever $V(x) \gt 0$. Framed as Expectation–Maximization (Dayan & Hinton, 1997), each RLVR step constructs $\pi^{\ast}$ in the E-step and projects $\pi_\theta$ onto $\pi^{\ast}$ by forward KL in the M-step. The KL direction matters. Regularizing against $\pi_{\text{old}}$ uses reverse KL, which is mode-seeking, whereas fitting $\pi_\theta$ to sampled winners uses forward KL, which spreads mass across all sampled winners within a step.

Because $\pi^{\ast}$ is simply $\pi_{\text{old}}$ conditioned on $r(x, y) = 1$, minimizing forward KL reduces verbatim to maximum likelihood on verified winners:

$$
\arg\min_\theta D_{\mathrm{KL}}\big(\pi^{\ast}(\cdot \mid x) \Vert \pi_\theta(\cdot \mid x)\big) = \arg\max_\theta \mathbb E_{y \sim \pi_{\text{old}}}\big[\log \pi_\theta(y \mid x) \mid r(x, y) = 1\big].
$$

That objective is STaR (Zelikman et al., 2022) and vanilla RAFT. On-policy REINFORCE produces the exact same gradient scaled by the prompt pass rate $V(x)$:

$$
\mathbb E_{y \sim \pi_{\text{old}}}\big[r(x, y) \nabla_\theta \log \pi_\theta(y \mid x)\big] = V(x) \mathbb E_{y \sim \pi^{\ast}}\big[\nabla_\theta \log \pi_\theta(y \mid x)\big].
$$

Notice a subtle distinction across prompts. Maximizing the average log-likelihood $\mathbb E_x[\log V_\theta(x)]$ weights every solvable prompt equally, whereas maximizing expected reward $\mathbb E_x[V_\theta(x)]$ via REINFORCE or pooled-winner STaR weights each prompt by $V(x)$. Subtracting any deterministic prompt baseline $b(x)$—or RLOO's leave-one-out group mean, which is independent of $y^{(i)}$ given $x$—adds zero in expectation at $\pi_\theta = \pi_{\text{old}}$.

Standard GRPO samples a group of $G$ rollouts with rewards $r_1, \dots, r_G$ and sets

$$
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}.
$$

That formula departs from exact $V(x)$ scaling in three ways. First, mean-centering alone includes $r_i$ in the average and shrinks the expected prompt weight by $(G - 1)/G$. Second, dividing by group standard deviation drops all-pass and all-fail groups and shifts the prompt weight toward $\sqrt{V(x)/(1 - V(x))}$ at large $G$. At finite $G$, that weight stays bounded by $\sqrt{G - 1}$ as $V(x) \to 1$, and Bessel-corrected sample standard deviation adds a $\sqrt{(G - 1)/G}$ factor. Third, per-sequence length averaging weights tokens in shorter completions more heavily. Even with those rescalings, on any single prompt with equal completion lengths, $0 \lt V(x) \lt 1$, and no clipping or reference KL penalty, GRPO's on-policy expected gradient at $\pi_\theta = \pi_{\text{old}}$ remains strictly aligned with maximum likelihood on $\pi^{\ast}$.

That alignment explains why GRPO beats vanilla RAFT (56.3% vs. 52.3%) in Xiong et al.'s experiments without needing token credit. Pure positive SFT collapses policy entropy rapidly over repeated iterations. GRPO's advantage comes from implicitly filtering all-fail and all-pass groups (which Xiong et al. isolate as Reinforce-Rej), sustaining entropy via negative rollouts, and stabilizing multi-step updates with clipping. Adding importance sampling and clipping to winners alone (RAFT++) already closes the gap to 56.1%.

### What exact per-token credit actually is

If uniform imitation of winners already targets $\pi^{\ast}$, what is the ideal per-token credit that token-level methods try to estimate? To see it, extend the prompt pass rate to arbitrary prefixes $y_{\lt t}$:

$$
V(x, y_{\lt t}) = P_{\pi_{\text{old}}}(r = 1 \mid x, y_{\lt t}) = \mathbb E_{y_t \sim \pi_{\text{old}}}\big[V(x, y_{\le t})\big],
$$

with $V(x, y) = r(x, y) \in \lbrace 0, 1 \rbrace$ at completed responses. When estimating $V$ from sampled continuations, we must average sibling pass rates by expectation under $\pi_{\text{old}}$ rather than taking a maximum. In deterministic single-turn text generation, the Bellman maximum is trivially 1 on every prefix that still has at least one valid continuation, whereas Bayes conditioning requires the on-policy pass rate $V$. Once stochastic environment or tool outputs enter, taking a maximum also introduces Levine's (2018) optimism bias by pretending the policy controls future randomness.

On any reachable prefix that can still succeed ($V(x, y_{\lt t}) \gt 0$), Bayes' rule factors $\pi^{\ast}$ one token at a time:

$$
\pi^{\ast}(y_t \mid x, y_{\lt t}) = P_{\pi_{\text{old}}}(y_t \mid x, y_{\lt t}, r = 1) = \pi_{\text{old}}(y_t \mid x, y_{\lt t}) \frac{V(x, y_{\le t})}{V(x, y_{\lt t})}.
$$

This exact Bayes factorization appears across several lines of RL research. It is the hindsight distribution at $r = 1$ in Hindsight Credit Assignment (Harutyunyan et al., 2019), the optimal twist in twisted sequential Monte Carlo for language models (Zhao et al., 2024), and Proposition 1 of HSD (Li et al., 2026). Notice its hard boundary: the moment a rollout makes an unrecoverable mistake ($V(x, y_{\lt t}) = 0$), $\pi^{\ast}(\cdot \mid x, y_{\lt t})$ ceases to exist because no continuation can win. Forward-KL fitting onto $\pi^{\ast}$ pulls probability strictly toward winning branches. Pushing mass away from mistakes must happen before $V$ hits zero.

The log-probability shift turning $\pi_{\text{old}}$ into $\pi^{\ast}$ defines exact per-token credit on any recoverable prefix where $\pi_{\text{old}}(y_t \mid x, y_{\lt t}) \gt 0$:

$$
\Delta_t^{\ast} = \log \frac{\pi^{\ast}(y_t \mid x, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})} = \log V(x, y_{\le t}) - \log V(x, y_{\lt t}),
$$

where all logarithms are natural (base $e$). In plain English, a token's exact credit is the log-change in eventual pass probability caused by emitting it. A decisive reasoning step makes $\Delta_t^{\ast}$ positive, routine wording leaves it near zero, and a blunder makes it negative. Equivalently, $\Delta_t^{\ast}$ is the pointwise mutual information between emitting token $y_t$ and winning given the prefix. Self-conditioned credit scorers are thus zero-shot approximations of Hindsight Credit Assignment at $r = 1$.

Three structural properties of $\Delta_t^{\ast}$ govern everything that follows.

First, credit telescopes across the sequence. Summing $\Delta_t^{\ast}$ cancels every intermediate prefix. On any winning rollout, $\sum_{t=1}^T \Delta_t^{\ast} = -\log V(x)$, a fixed non-negative credit budget determined purely by prompt difficulty. On a losing rollout, the sum telescopes until the fatal token where $V(x, y_{\le t})$ drops to zero, where $\Delta_t^{\ast}$ plunges to $-\infty$ and is undefined thereafter.

Second, next-token entropy bounds expected credit, but not individual breakthroughs. Whenever $\pi_{\text{old}}$ places probability 1 on a single token $v$, emitting $v$ cannot change $V$, so $\Delta_t^{\ast} = 0$. Across any next-token distribution, conditional mutual information between token $y_t$ and binary outcome $r$ obeys

$$
V(x, y_{\lt t}) D_{\mathrm{KL}}\big(\pi^{\ast}(\cdot \mid x, y_{\lt t}) \Vert \pi_{\text{old}}(\cdot \mid x, y_{\lt t})\big) = V(x, y_{\lt t}) \mathbb E_{y_t \sim \pi^{\ast}}[\Delta_t^{\ast}] \le I(y_t; r \mid x, y_{\lt t}) \le H\big(\pi_{\text{old}}(\cdot \mid x, y_{\lt t})\big),
$$

with $I(y_t; r \mid x, y_{\lt t})$ also capped by the binary entropy of $V(x, y_{\lt t})$ (at most $\log 2$ nats). Low-entropy positions therefore have small expected capacity to carry credit, the observation behind HAPO (He et al., 2026). Yet that bound governs *expected* credit, not rare realizations. Imagine a two-token fork where a rare breakthrough token $v$ has probability 0.01 and guarantees a correct answer while the other token guarantees failure. Next-token entropy is tiny at 0.056 nats, yet hitting $v$ delivers a realized credit spike of $\Delta_t^{\ast} = \log 100 \approx +4.6$ nats. Masking out low-entropy positions can suppress rare breakthroughs on winning traces, while high entropy alone never pinpoints pivotal tokens because a model can be uncertain across many equivalent phrasings.

Third, final-answer tokens earn real credit under $\Delta_t^{\ast}$. Emitting the first correct digit of the final answer genuinely pushes $V(x, y_{\le t})$ toward 1. Exact $\Delta_t^{\ast}$ therefore rewards both early reasoning decisions and answer-finalizing digits, which means any benchmark trying to isolate reasoning credit alone must mask out the answer span explicitly.

### Why oracle credit mainly moves variance, and when horizon changes that

Suppose an oracle handed us exact $V(x, y_{\lt t})$ at every prefix. Treating completions as padded after end-of-sequence with zero score gradient so fixed index $t$ is well-defined, we can rewrite the M-step gradient via importance sampling from $\pi_{\text{old}}$:

$$
\nabla_\theta \mathbb E_{y \sim \pi^{\ast}}[\log \pi_\theta(y \mid x)] = \frac{1}{V(x)} \mathbb E_{y \sim \pi_{\text{old}}}\left[r(x, y) \sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right].
$$

Without dividing by a finite-batch pass-rate estimate, the numerator is unnormalized uniform REINFORCE, which is unbiased for the $V(x)$-scaled M-step. Self-normalizing by the batch pass rate produces STaR/RAFT, which is consistent with standard finite-sample ratio bias.

Three exact ways of inserting $V$ clarify what oracle token credit can actually change. Conditioning the $t$-th token's term on the prefix $y_{\le t}$ (Rao-Blackwellization) replaces $r(x, y)$ with its conditional expectation $V(x, y_{\le t})$, assigning prefix-value weights $V(x, y_{\le t}) / V(x)$ (equal to $\exp(\sum_{s \le t} \Delta_s^{\ast})$ on recoverable prefixes and 0 after failure). That substitution lowers per-token variance without altering the expected gradient or fixed point. Subtracting the prefix baseline $V(x, y_{\lt t}) / V(x)$ goes one step further: the advantage weight $\big(V(x, y_{\le t}) - V(x, y_{\lt t})\big) / V(x)$ remains strictly unbiased for the exact M-step at $\pi_\theta = \pi_{\text{old}}$ while zeroing out value-flat tokens completely.

By contrast, fitting each recoverable next-token distribution $\pi^{\ast}(\cdot \mid x, y_{\lt t})$ under rollout prefix occupancy $y_{\lt t} \sim \pi_{\text{old}}$ produces local advantage-weighted regression (AWR; Peng et al., 2019) weights $\exp(\Delta_t^{\ast}) = V(x, y_{\le t}) / V(x, y_{\lt t})$, which average to 1 under $\pi_{\text{old}}(\cdot \mid x, y_{\lt t})$. Those local weights differ from the exact M-step by the prefix occupancy ratio $P_{\pi^{\ast}}(y_{\lt t} \mid x) / P_{\pi_{\text{old}}}(y_{\lt t} \mid x) = V(x, y_{\lt t}) / V(x)$. Multiplying the local AWR update on recoverable prefixes by that prefix ratio cancels $V(x, y_{\lt t})$ and recovers the prefix-value M-step:

$$
\mathbb E_{y_{\lt t} \sim \pi^{\ast}}\mathbb E_{y_t \sim \pi^{\ast}}\big[\nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\big] = \mathbb E_{y_{\lt t} \sim \pi_{\text{old}}}\left[\mathbf 1_{V(x, y_{\lt t}) \gt 0} \frac{V(x, y_{\lt t})}{V(x)} \mathbb E_{y_t \sim \pi_{\text{old}}}\left[\frac{V(x, y_{\le t})}{V(x, y_{\lt t})} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right]\right],
$$

which simplifies immediately to

$$
\mathbb E_{y_{\le t} \sim \pi_{\text{old}}}\left[\frac{V(x, y_{\le t})}{V(x)} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right].
$$

A two-step example makes the contrast concrete. Suppose a rollout clears its only hard choice on step 1, so its pass rate jumps $V: 0.05 \to 1.0 \to 1.0$. Prefix-value weights assign 20 and 20. Local AWR assigns 20 and 1 on that winning trace (and 0 on dead prefixes), though dropping the prefix ratio shifts the objective whenever step 2 still has non-trivial decisions. Subtracting the prefix baseline $V(x, y_{\lt t}) / V(x)$ stays strictly unbiased for the exact M-step and assigns 19 and 0. On the flat trailing token, prefix-value weight 20 adds zero bias at $\pi_\theta = \pi_{\text{old}}$ because $\pi^{\ast} = \pi_{\text{old}}$ once the outcome is settled, yet inflates variance by 400× compared to local weight 1, whereas the prefix-baseline advantage drives trailing variance all the way to zero.

Real RLVR trainers bend pure variance-only invariance in three ways. Dropping the $V(x, y_{\lt t}) / V(x)$ prefix weight shifts the optimum whenever neural parameters are shared across prefixes. PPO and GRPO clip per-token probability ratios nonlinearly as a function of each token's advantage. And normalizing token masks to mean 1 per sequence adds finite-length self-normalization bias. Token credit therefore acts primarily on gradient variance and convergence speed, with secondary bias terms in clipped local trainers. That also reveals an evaluation blind spot: checking offline correlation with terminal reward $r$ tests whether a scorer locates pivotal tokens, whereas the real payoff in training is faster convergence, which only training runs can measure.

How much variance reduction is even available depends on the effective horizon $T_{\text{eff}}$—the number of independent, outcome-changing decisions in a trajectory—rather than raw token count $T$. A 400-token math solution can have $T_{\text{eff}} \approx 1$ when 395 tokens are routine algebra following one early strategic choice. A 400-token coding agent issuing twenty tool calls has large $T_{\text{eff}}$ because each tool response injects fresh state and opens a new fork. When $T_{\text{eff}} \approx 1$, the fixed credit budget $-\log V(x)$ sits on roughly one choice, so uniform broadcast already hands that budget to the decisive fork and token credit can only trim noise from flat tokens. When $T_{\text{eff}}$ is large, uniform broadcast punishes nineteen sound tool calls for one bad edit, and step-level credit becomes first-order.

With exact token credit $\Delta_t^{\ast}$ in hand, we can now examine what happened when we tried to estimate it in practice.

## 3. How self-hinted credit and our Monte Carlo oracle broke

One upfront scope note covers all local experiments in Sections 3 through 5. Every run used Qwen2.5-Instruct models from 0.5B to 7B on GSM8K plus one synthetic branch-arithmetic task, with single seeds on an 8GB GPU or a single L4. That model family carries known spurious-reward quirks (Shao et al., 2025), and GSM8K sits near ceiling (~98%) for 7B and saturating (~73.2% unconstrained greedy) for 1.5B. Our small held-out GRPO splits (10 to 12 prompts) carry ±0.10 to ±0.15 standard error. Only the Monte Carlo fidelity sweep retains archived raw per-token logs, while earlier diagnostic probes survive as recorded summary metrics. Offline sampling bounds over 50 to 120 prompts hold up cleanly under these limits, whereas our short 30-to-50-step training runs are directional only.

### The self-hinted mask and three immediate failures

Our starting idea was simple. Given a prompt $x$, $n_h$ verified solutions $\lbrace h_k \rbrace$ already produced by the model, and $n_0$ content-free format nulls $\lbrace h_j^0 \rbrace$, teacher-force an on-policy rollout $y$ under each context and subtract the average log-probabilities:

$$
\widehat\Delta_t = \frac{1}{n_h}\sum_{k=1}^{n_h} \log \pi_{\text{old}}(y_t \mid x, h_k, y_{\lt t}) - \frac{1}{n_0}\sum_{j=1}^{n_0} \log \pi_{\text{old}}(y_t \mid x, h_j^0, y_{\lt t}).
$$

If placing any worked solution in context adds a constant prompting shift that depends only on format and not on which solution is shown, then subtracting the format null cancels both that format shift and the unhinted baseline $\log \pi_{\text{old}}(y_t \mid x, y_{\lt t})$, leaving $\widehat\Delta_t$ to estimate $\Delta_t^{\ast}$. Notice one structural distinction from self-distillation. Weighting tokens by the *exponentiated* likelihood ratio $\pi_{\text{old}}(y_t \mid x, h, y_{\lt t}) / \pi_{\text{old}}(y_t \mid x, y_{\lt t})$ for a single frozen hint $h$ (on matching support, with no clipping or null) gives exact token-level forward-KL self-distillation at prefix $y_{\lt t}$:

$$
\mathbb E_{y_t \sim \pi_{\text{old}}}\left[\frac{\pi_{\text{old}}(y_t \mid x, h, y_{\lt t})}{\pi_{\text{old}}(y_t \mid x, y_{\lt t})} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{\lt t})\right] = -\nabla_\theta D_{\mathrm{KL}}\big(\pi_{\text{old}}(\cdot \mid x, h, y_{\lt t}) \Vert \pi_\theta(\cdot \mid x, y_{\lt t})\big).
$$

Linear log-ratio masks (RLSD, RLCSD, and our $\widehat\Delta_t$) and unsigned KL weights (SC-GRPO) operate differently, and averaging log-probabilities across multiple hints in $\widehat\Delta_t$ takes a geometric mean rather than a mixture posterior.

Before running GSM8K, we built an exact-enumeration branch-arithmetic toy where ground-truth $\Delta_t^{\ast}$ is known. Each prompt supplies two integers $(a, b)$ under a hidden rule: output `SUM` if $a \gt b$ and `PROD` otherwise, forcing the model to infer the rule. On Qwen2.5-1.5B-Instruct, we teacher-forced fixed correct completions under strict token-ID alignment in two formats. Under `reason_first`, the rule word precedes the answer, with full-vocabulary entropy 1.32 nats at the decision token and exact 50/50 rule-choice credit $\log 2 = 0.693$ nats. Under `answer_first`, the answer digit comes first, giving that digit 0.83 nats of entropy.

An early bug taught a sharp lesson before any benchmark ran. Our first draft at 0.5B accidentally stated the rule in the prompt. With the choice mechanically fixed, next-token entropy collapsed, every hint mask shrank to 0.0–0.2 nats, and an unrelated hint reproduced nearly all of the filler signal. A task without a genuine high-entropy fork cannot separate credit from style because deterministic tokens have no capacity to carry credit.

Moving to the inferred-rule toy and real GSM8K exposed three concrete failures right away.

First, prompting artifacts survive format-null subtraction. We scored each rollout under a *mismatched real hint*—a verified solution copied from an unrelated problem that carries zero causal information about the current rollout. Measuring the fraction of decision-token signal reproduced by the mismatched hint, $\lvert \text{mismatch} - \text{null} \rvert / \lvert \text{real hint} - \text{null} \rvert$, gave 0.76 on the 0.5B toy, 0.34 on the 1.5B toy, and 0.53 on real GSM8K problems ($n \approx 16$ causal tokens). Exact contamination fractions shift with prompt phrasing and sample size, yet the real-GSM8K ratio near one-half is unmistakable. Placing any worked math solution in context shifts register, pacing, and confidence in ways a blank format scaffold never replicates. Pan et al. (2026) independently observed the same failure on reasoning benchmarks, finding that raw hinted log-ratios concentrate on style tokens rather than reasoning tokens.

Second, answer-containing hints leak verbatim onto answer digits, and switching to a stronger wrong-hint null changes what the estimator measures. Under `answer_first`, answer-containing hints pushed +2.79 nats at 0.5B and +2.06 nats at 1.5B onto the answer digit. Subtracting the format null removed that spike at 0.5B but failed at 1.5B, proving that explicit answer-span masking is required to prevent verbatim copying. Answer-only designs like RLSD remain exposed to this channel, even though part of the spike reflects real answer-token credit inside $\Delta_t^{\ast}$.

Subtracting a *wrong* worked solution (RLCSD's move) puts real math prose on both sides of the contrast. Testing all three nulls on the 1.5B `reason_first` exact-enumeration toy shows that changing the null alters the target itself:

| Readout (1.5B `reason_first` toy) | True $\Delta_t^{\ast}$ | No null | Format null | Wrong-hint null |
|---|---|---|---|---|
| Decision token (nats) | 0.693 | 0.588 | 0.588 | 0.000 |
| Filler-token style contamination | 0.000 | 0.955 | 0.582 | 0.000 |
| Answer token (nats) | 0.341 | 0.178 | 0.178 | 0.421 |
| Spearman correlation vs. true $\Delta_t^{\ast}$ | +1.000 | +0.672 | +0.803 | −0.394 |

Valid nulls preserve token rank even while compressing raw magnitude, which means credit masks should be validated by rank correlation before scale. The format null cuts filler-token style contamination by 39% yet leaves more than half intact. The wrong-hint null eliminates style completely only by collapsing decision credit to zero, inflating the answer token, and flipping Spearman correlation to −0.394. Subtracting an opposite-rule solution converts solution-influence scoring into a correctness contrast.

Third, conditioning on a single hint pins one solution strategy. Consider an analytic two-mode illustration where two derivations are equally valid: a hint matching the rollout's strategy scores mode-defining tokens +1.2, a valid hint from the other strategy scores them −1.2, and uniform averaging cancels them to 0. Weighting hints sequentially by their online prefix likelihood $\omega_k(y_{\lt t}) \propto \pi_{\text{old}}(y_{\lt t} \mid x, h_k)$ requires no extra forward passes. After one mode-defining token reveals the strategy (log-likelihood gap 2.4 nats), the posterior shifts to 0.917 vs. 0.083 (roughly 11/12 and 1/12), recovering +1.0 on subsequent mode tokens (and converging toward 1 and 0 as evidence accumulates). Shan et al. (2026) encountered a related multi-path issue in SC-GRPO, showing that directly distilling a weighted average of distinct valid derivations produces an infeasible target.

### Why the extra scoring cost traps self-hinting

Extra teacher-forced forward passes put self-hinting in a structural bind from the start. Even with one hint and one null ($n_h = n_0 = 1$), scoring pays at least 3× forward passes (and more in wall-clock because hints lengthen the context, scaling as $1 + n_h + n_0$). A single-pass value head trained on binary outcomes targets the exact same $\Delta_t^{\ast}$ with no extra deployment passes and no prompting-style shift, because the Bayes-optimal predictor of $r$ given the prefix is $V(x, y_{\lt t})$.

We tested whether a cheap leave-instances-out linear ridge probe on already-computed unhinted last-layer states (Qwen2.5-1.5B-Instruct) could predict $\widehat\Delta_t$ directly and eliminate the extra passes. Pearson correlation reached 0.81 on the toy, collapsed to 0.08 on real GSM8K (14 problems, 1,866 tokens), and inverted to −0.38 transferring from GSM8K back to the toy (−0.03 in reverse).

A shuffled-hint-embedding placebo on the toy caught the mechanism before GSM8K even ran. Destroying hint content while preserving its marginal statistics scored 0.709 against 0.711 for the full probe and 0.709 for hidden states alone on the easier split (compared with 0.005 for token entropy). The harder split tied identically at 0.809 vs. 0.810 and 0.810 (against 0.086 for entropy). The linear probe had memorized fixed template positions instead of reading the hint. On real math problems, hints carry information absent from frozen linear states, so a linear probe cannot dodge the extra passes. Nonlinear or fine-tuned heads were not tested. Shortening the 29-token toy hint to a 7-token rule summary did not rescue cost either: overall rank stayed high (+0.762 easy, +0.773 hard), yet decision-token Spearman on hard toy instances flipped to −0.25 because the dropped tokens carried the decision credit.

### The Monte Carlo check broke our own yardstick

Self-hinting could justify its cost and contamination only by outperforming outcome supervision against an interventional Monte Carlo credit oracle. We ran suffix resampling on GSM8K across Qwen2.5-1.5B ($n = 36$ probed positions), 3B ($n = 60$), 7B ($n = 48$), and an early-fork 1.5B rerun. For each probed prefix $y_{\lt t}$, we sampled $C$ independent continuations $z^{(1)}, \dots, z^{(C)}$ from $\pi_{\text{old}}(\cdot \mid x, y_{\lt t})$ and applied $\mathrm{Beta}(0.5, 0.5)$ smoothing before taking logs:

$$
\widehat V(x, y_{\lt t}) = \frac{0.5 + \sum_{c=1}^C r(x, y_{\lt t} z^{(c)})}{C + 1}.
$$

Spearman correlation between our self-hinted mask and Monte Carlo $\Delta_t^{\ast}$ wandered around zero: +0.42 at 1.5B, −0.22 at 3B, +0.12 at 7B, and −0.06 on the early-fork rerun.

Auditing the oracle itself revealed why even the initial +0.42 meant nothing. Along actively climbing winning prefixes, committing the next correct token should usually raise resampled pass probability. Yet across our first three runs, only 15%, 19%, and 27% of steps had strictly positive $\log \widehat V(x, y_{\le t}) - \log \widehat V(x, y_{\lt t})$—the oracle was swamped by zero-hit failures and flat-tail ties under small $C$. Focusing the fourth rerun on early forks lifted that positive fraction to 61% and still produced Spearman −0.06. Building a trustworthy Monte Carlo credit oracle requires roughly 64 to 128 continuations per position on moderate-difficulty prompts ($V \in [0.3, 0.7]$), concentrated on early value-climbing tokens and paired with an n-gram overlap check to catch mid-sequence copying.

Self-hinted credit proved both contaminated and unfalsifiable at modest compute. Across the 2025–2026 cheap token-credit literature we surveyed, none validated its token mask against an interventional Monte Carlo oracle. That failure was not an accident of our script: two elementary statistical constraints explain why dense per-token credit is far harder to estimate than sequence pass rates.

## 4. Why cheap credit hits a wall

Two structural laws govern credit estimation under binary terminal rewards. One is a variance law about subtracting noisy estimates. The other is an identifiability law about attributing one outcome across $T$ tokens.

### Weighing the ship's captain: levels versus differences

An old statistical riddle warns against weighing a ship's captain by weighing the ship with him aboard, weighing it without him, and subtracting two noisy scales. That exact asymmetry separates sequence baselines from token-level credit.

Estimating a prefix pass-rate *level* $\widehat V(x, y_{\lt t})$ from $C$ independent continuations has binomial variance $V(1 - V) / C$, so modest $C$ measures a pass rate reliably. Estimating the probability-space token increment $\delta_t = V(x, y_{\le t}) - V(x, y_{\lt t})$ by subtracting two independent adjacent levels, $\widehat\delta_t = \widehat V(x, y_{\le t}) - \widehat V(x, y_{\lt t})$, doubles the variance to roughly $2 V(1 - V) / C$ for small $\lvert \delta_t \rvert$ around $V$. Its signal-to-noise ratio,

$$
\mathrm{SNR}(\widehat\delta_t) \approx \frac{\lvert \delta_t \rvert}{\sqrt{2 V(1 - V) / C}},
$$

collapses as $\lvert \delta_t \rvert \to 0$. In log-probability space, where $\Delta_t^{\ast} = \log V(x, y_{\le t}) - \log V(x, y_{\lt t})$, asymptotic delta-method variance after smoothing scales as $2(1 - V) / (C V)$ and blows up additionally whenever $V \to 0$. Coupled rollout trees that reuse child continuations inside the parent estimate can reduce this difference variance on high-probability tokens, whereas independent resampling pays the full penalty.

At sparse forks where $\lvert \delta_t \rvert$ is large, signal-to-noise stays healthy at modest $C$. Across the flat tail of an already-decided rollout where $\delta_t \approx 0$, dense differencing amplifies binomial noise into pure jitter even though zero credit is the right answer. That single variance law accounts for four persistent empirical patterns in reasoning RL:

- Why our Monte Carlo oracle broke on interior GSM8K tokens.
- Why GRPO and RLOO stay stable across runs (they consume a *level*, the prompt pass rate).
- Why learned PPO critics fell out of favor in math RLVR (differencing a noisy critic injects error into every token).
- Why dense process-credit gains tend to be smaller and more seed-sensitive than headline papers imply.

### One receipt, $T$ unknowns, and three corners of RLVR credit

Before sampling noise even enters, assigning credit from a single final outcome is under-determined. Handed a 100-dollar restaurant receipt and asked who ordered the expensive dish, staring harder at the total never recovers the split. You either watch people order by resampling intermediate prefixes, or you impose a modeling assumption.

For a single isolated trajectory with deterministic transitions and prompt baseline $b(x) = V(x)$, additive return redistribution (Arjona-Medina et al., 2019)—including 1-step value increments $\delta_t = V(x, y_{\le t}) - V(x, y_{\lt t})$—constrains $T$ free per-token credits $a_1, \dots, a_T$ through one linear equation:

$$
\sum_{t=1}^T a_t = r(x, y) - b(x).
$$

One equation cannot identify $T$ unknowns, so no sparsity rule on an isolated rollout can recover causal credit alone. Learned value heads such as PRIME and Synthetic Returns pool $N$ rollouts sharing prefixes and hidden representations, converting one equation into an $N$-sample regression over $d$ features, yet still confront heavy feature correlation across adjacent tokens and the low-SNR differencing wall above.

Two distinct notions of unbiasedness also tend to get blurred here. Under Ng, Harada & Russell's (1999) potential-based reward shaping for undiscounted episodic tasks, adding $F_t = \Phi(x, y_{\le t}) - \Phi(x, y_{\lt t})$ with terminal potential $\Phi(x, y) = 0$ shifts the return-to-go to $r(x, y) - \Phi(x, y_{\lt t})$. That preserves optimal policies and expected policy gradients purely as an unbiased prefix baseline. Using 1-step value differences $a_t = V(x, y_{\le t}) - V(x, y_{\lt t})$ directly as per-token credit is also unbiased for $\nabla \mathbb E[r]$ on-policy. By contrast, exact $\Delta_t^{\ast} = \log V(x, y_{\le t}) - \log V(x, y_{\lt t})$ is nonlinear in $V$: even with smoothed failures $r_\epsilon \in \lbrace \epsilon, 1 \rbrace$ where $\log r_\epsilon$ is affine in binary $r$, strict concavity of $\log$ distorts relative weights across different $V$ levels. Exact $\Delta_t^{\ast}$ enters the unbiased M-step *multiplicatively* through $\exp(\sum_{s \le t} \Delta_s^{\ast}) = V(x, y_{\le t}) / V(x)$ on recoverable prefixes, not additively.

Because $V$ must be estimated in practice, RLVR methods settle into three corners depending on what they are willing to trade away:

| What the method gives up | Representative methods | Extra passes per step | Practical profile |
|---|---|---|---|
| Token localization | GRPO, RLOO, DAPO, ReMax, Optimal Baselines, James–Stein, CCA | None | Cheap, stable, near its variance floor |
| Low per-step rollout cost | VinePPO, TreeRL, FR3E, DEEP, RTMC, Monte Carlo $\Delta_t^{\ast}$ | Many resampled branches | Unbiased step values at higher generation cost |
| Unbiased target | HAPO, PEPO, PRIME, GRPO-VPS, RLSD, SC-GRPO, RLCSD, HSD, Synthetic Returns | 0 to 5+ teacher-forced passes | Dense, low-variance proxy scores |

Within the third row, teacher-forced overhead spans zero extra passes for entropy gates (HAPO, PEPO), one to two passes for SC-GRPO and PRIME, and up to roughly five passes for RLCSD (one correct hint plus wrong siblings) or per-segment answer probes in GRPO-VPS (Wang et al., 2026). In the second row, branching trees such as TreeRL (Hou et al., 2025), FR3E (Zheng et al., 2025), and DEEP (Guo et al., 2026) re-spend the rollout budget to count subtree pass rates without a learned head, and VinePPO still cuts gradient updates up to 9× and wall-clock time up to 3× compared with PPO using a learned critic (Kazemnejad et al., 2024).

This table is a design map rather than an impossibility theorem. By Section 2, token-level localization is an extra property useful for error analysis and search budgeting, while the sequence M-step is already unbiased without it. Plain REINFORCE gives up both low variance and localization, while self-hinting as a multiplicative weight suffers both prompting bias and noisy localization.

### Measuring the cheap ceiling on Qwen2.5-1.5B

Theory predicts that cheap credit estimators will struggle. How far below an interventional oracle do they actually sit on real GSM8K rollouts? First, we computed the maximum Pearson correlation *any* prefix value predictor can achieve with a single held-out binary outcome $r \sim \mathrm{Bernoulli}(V(x, y_{\lt t}))$. Even an exact oracle $V$ cannot correlate 1.0 with binary coin flips. Letting $\bar V = \mathbb E[V]$, its exact upper bound is

$$
\rho_{\max} = \operatorname{corr}(V, r) = \sqrt{\frac{\mathrm{Var}[V]}{\bar V(1 - \bar V)}}.
$$

With $C$ independent continuations per prefix, an unbiased plug-in estimates $\mathrm{Var}[V]$ from the sample variance of $\widehat V$ across prefixes as

$$
\widehat{\mathrm{Var}}[V] = \mathrm{Var}[\widehat V] - \frac{\mathbb E[\widehat V(1 - \widehat V)]}{C - 1}.
$$

Across 80 GSM8K prompts with $C = 14$, our logged curve used the slightly optimistic denominator `C` instead of `C - 1`, subtracting 13/14 of the binomial noise. That ceiling rose from 0.546 at the prompt start ($f = 0$, reflecting prompt difficulty already captured by group baselines) to 0.747, 0.804, and 0.912 across the three interior prefix quarters. At 80 prompts, individual point estimates are noisy: empirical $\operatorname{corr}(\widehat V, r)$ read 0.439 at $f = 0$ and slightly overshot its own ceiling at $f = 0.75$ (0.920 vs. 0.912). The reliable finding is the sharp within-trajectory rise from mid-rollout onward, with a pooled mid-rollout ceiling near 0.79.

Against that interventional ceiling, we screened frozen value probes, zero-training signals, structural composition models, and two classical Deep-RL credit mechanisms on Qwen2.5-1.5B / GSM8K:

| Estimator or signal | Sample | Metric and target | Held-out score | Reference ceiling |
|---|---|---|---|---|
| Frozen last-layer value probes | $\le 460$ examples | Pearson vs. held-out $r$ | 0.26 to 0.36 | ~0.79 |
| Zero-training reads (rating, $P(\text{Yes})$, entropy) | $\le 460$ examples | Pearson vs. held-out $r$ | ~0, 0.15, 0.20 | ~0.79 |
| Continuous Monte Carlo targets | $\le 460$ examples | Pearson vs. held-out $r$ | 0.35 (vs. 0.17 single-feature binary) | ~0.79 |
| SIXO contrastive twist (rank / reg / cls) | 480 tuples | Pearson vs. held-out $r$ | 0.284 / 0.324 / 0.268 | 0.844 |
| Additive log-odds vs. min-form (matched BCE) | 652 rollouts | Pearson vs. held-out $r$ | 0.447 vs. 0.316 (±0.13) | ~0.79 |
| Synthetic Returns (overall / flat tail) | 703 rollouts | Pearson vs. held-out $r$ | 0.331 / 0.263 | ~0.79 |
| Global token entropy | GSM8K rollouts | Spearman vs. hint mask | −0.33 to +0.25 | — |
| Answer-to-prefix attention | 45 rollouts | Spearman vs. resample sensitivity | −0.234 | — |
| Within-trajectory hindsight (CCA vs. RLOO) | 652 rollouts | Outcome $R^2$ | 2–4% vs. 10.5% | — |

Three clear lessons emerge from this screen without needing to walk every row.

First, every frozen 1.5B linear readout clustered between 0.26 and 0.45, roughly half the interventional ceiling. That band covers last-token, mean-pooled, and concatenated value probes, verbalized 0–10 ratings (−0.06 to +0.08), continuous Monte Carlo targets, SIXO contrastive twists (Lawson et al., 2022, measured against a 0.844 counted ceiling on 480 tuples), and structural models. Continuous Monte Carlo supervision lifted a single-feature binary baseline from 0.17 to 0.35, yet only tied the 0.36 full-feature binary probe. Fine-tuned LoRA heads, intermediate layer sweeps, and 7B backbones were not tested here and remain open, especially since our frozen value probes trained on full rollouts and evaluated on partial prefixes. Free observables failed even harder as token pointers. Global entropy correlated poorly with the hint mask because high-entropy tokens sit in value-flat tails, a flaw PEPO addresses by normalizing entropy locally against neighboring tokens (Kim & Kwak, 2026). Answer-to-prefix attention correlated negatively with resample sensitivity (−0.234, with top-attended tokens scoring 0.147 vs. 0.225 for a random token) because attention rises with position while resample sensitivity falls.

Second, matching the loss function on structural composition priors (462 train, 190 test balanced rollouts) caught a subtle experimental trap. An initial unmatched run made weakest-link minimum-form composition ($\min_t s_t$) under binary cross-entropy look much stronger (0.445) than additive composition ($\sum_t s_t$) under mean squared error (0.215). Putting both under matched BCE reversed the verdict: additive credit in log-odds space reached 0.447 against 0.316 for minimum-form BCE, which concentrates 99.9% of attribution mass onto the top 10% of tokens at the expense of predictive fit.

That additive log-odds BCE form mirrors the sequence-level cross-entropy loss of PRIME's implicit process reward model (Cui et al., 2025), though PRIME trains a full autoregressive LM backbone whose partial sums represent soft Q-values rather than frozen linear features. Both average across all valid continuations from a prefix, avoiding single-hint path pinning. Note one structural caveat for any prefix-calibrated BCE log-odds head: its 1-step increment is

$$
\Delta \log \frac{V}{1 - V} = \Delta \log V - \Delta \log(1 - V),
$$

which tracks $\Delta_t^{\ast} = \Delta \log V$ closely when $V$ is small but diverges in saturated tails as $V \to 1$.

Third, classical Deep-RL mechanisms separate task geometry from estimator flaws. Published RLVR variance baselines—GRPO, RLOO, ReMax (Li et al., 2023), Optimal Reward Baselines (Hao et al., 2025), and James–Stein shrinkage (Zeng et al., 2025)—all cancel luck *across* rollouts. To test within-trajectory hindsight, we ran Counterfactual Credit Assignment (Mesnard et al., 2020) across the 652 balanced rollouts ($\mathrm{Var}[r] = 0.2496$, lookahead gaps of 4, 16, and 40 tokens). CCA explained only 2–4% of outcome variance against 10.5% for standalone RLOO, and yielded negative marginal $R^2$ (−2% to −14%) on top of RLOO. Between-prompt difficulty dominates single-turn GSM8K, whereas CCA is built for long-horizon tasks where within-trajectory variance is large. Synthetic Returns (Raposo et al., 2021), fit on 498 training and 205 test rollouts, failed in the opposite way. It overfit heavily (0.989 train, 0.331 test), correlated near zero with $\delta_t$ (+0.043), and still kept +0.263 correlation with $r$ inside flat tails ($\lvert \delta_t \rvert \lt 0.02$). An additive head $s(x, y_{\le t})$ in a decided tail can leak the saturated level $V(x, y_{\le t})$ instead of measuring marginal token credit.

All of these cheap-credit screens point back to Section 2's core hypothesis: on single-turn math, $T_{\text{eff}}$ is close to 1. Let us measure the geometry of GSM8K directly.

## 5. The geometry of single-turn math: sparse forks, asymmetric failures, and collapse

If cheap token credit stalls near a low ceiling while Section 2 predicts that $T_{\text{eff}} \approx 1$ shifts leverage toward search and diversity, we should measure effective horizon, search headroom, failure localization, and collapse directly on GSM8K at 1.5B.

### Short effective horizon and wide search headroom

To measure $T_{\text{eff}}$ directly, we probed Monte Carlo $V(x, y_{\lt t})$ across 50 rollouts at nine prefix fractions with $C = 10$ continuations per prefix. Only 25.1% of prefix positions lay in the unsaturated band $V \in (0.15, 0.85)$. Three-quarters of a typical rollout is already decided near 0 or 1. Rollouts averaged 1.04 large jumps ($\lvert \delta_t \rvert \gt 0.25$), with 86% showing two or fewer. Because $C = 10$ carries a binomial-difference standard error of about 0.22 at $V = 0.5$, the 25.1% unsaturated fraction is the cleaner measure, and a separate 60-prompt probe similarly found 0.62 large jumps per rollout. On another batch of 120 prompts at group size $G = 8$, about 24% of GRPO groups produced zero gradient (almost all of them all-fail, with roughly 2% all-pass). Filtering those dead groups recovers about 1.32× active gradient steps, mirroring DAPO's dynamic sampling (Yu et al., 2025), at the cost of roughly 1.32× rollout oversampling unless historical prompt pass rates are cached across epochs.

Search headroom is wide on the same model. Sampling $B = 24$ completions per prompt at temperature 1.0 across 100 GSM8K prompts lifted unbiased accuracy on Qwen2.5-1.5B from pass@1 = 0.248 to pass@24 = 0.850, a 3.4× coverage jump, with 74% recovery within 24 draws across the 57 hard prompts below pass@1 = 0.25. One major confound sits behind that 0.248 baseline: we capped generation at 200 tokens, which truncates longer chains of thought and turns slow valid traces into failures compared with Qwen2.5-1.5B-Instruct's ~73% unconstrained greedy accuracy (while last-number fallback parsing credits some lucky guesses). We therefore treat our local jump as a directional check aligned with Yue et al.'s (2025) full-length evaluations.

### Why wins and losses need asymmetric credit

Most token-credit algorithms multiply a signed sequence advantage by a single shared token mask, treating winning and losing rollouts symmetrically. In binary verifiable reasoning, wins and losses pose different problems.

On a winning trajectory, individual forks still carry non-uniform $\Delta_t^{\ast}$, yet uniform positive weighting across the full completion is already an unbiased estimator of the M-step target $\pi^{\ast}$. The policy needs to reproduce the entire winning derivation, including the routine steps that kept it on track. On a losing trajectory, uniform negative gradients actively punish sound reasoning prefixes written before the first fatal mistake. Localized failure credit should protect the sound prefix and focus penalty around the value drop, while keeping sequence-level scaling separate from within-sequence mask normalization. Re-normalizing a gated mask to mean 1 simply dumps full penalty mass onto already-doomed trajectories.

To test how often failures show a sharp single break, we ran a consolidated 60-prompt group-structure probe ($G = 12$ rollouts, $C = 8$ continuations, analyzing one rollout per prompt on a harder prompt subset than the 100-prompt pass@1 pool). Trajectories split into three regimes: 13% winners (8 of 60), 67% recoverable losers where siblings or branches still succeed (40 of 60), and 20% dead prompts with zero winners in budget (12 of 60).

Inside that recoverable slice, 45% of failed rollouts (18 of 40) showed a single value drop of at least 0.15. The remaining 55% either drifted downhill across smaller slips or stayed below a peak prefix value of 0.15 throughout the rollout. When a sharp drop appeared, resampling from before the steepest drop recovered the right answer at 0.403, versus 0.278 from an independent random prefix and 0.090 from after the drop. That is a 4.5× before-versus-after cliff and a 1.45× margin over random, measured with an oracle Monte Carlo value at coarse ±20% positional resolution.

On the 20% dead prompts, in-policy branching off failed prefixes rescued only 0.156 at the best prefix and 0.073 on average, versus 0.362 on the recoverable control. That works out to roughly 6 to 7 branches per rescued gradient even if an oracle picks the best prefix, and roughly 14 at an average prefix. Curriculum routing or external scaffolding is far more competitive than in-policy branching once a prompt goes dead.

### The diversity trap: branching winners and overtraining collapse

If branching off failed prefixes struggles on dead prompts, what about branching off *winning* prefixes to pack more successes into live batches? Across 30 prompts, continuing from a winning rollout's prefix at fractions $f = 0.3$, 0.5, and 0.7 succeeded at 0.481, 0.628, and 0.731—two to three times a fresh draw, and 3.6× to 10.3× a losing prefix (0.133, 0.061, and 0.075).

Checking whether those branched winners were genuinely independent reversed the conclusion across 24 prompts. Full-text distinct-signature ratio dropped from 0.921 for independent draws to 0.760, 0.641, and 0.510 with branch depth. Shared prefixes mechanically depress full-text diversity, so we checked pairwise *suffix* diversity (mean token dissimilarity across continuations alone). Suffix diversity still fell from 0.86–0.88 for independent draws down to 0.751, 0.667, and 0.648 at $f = 0.3$, 0.5, and 0.7. Branching winners inside already-live groups reinforces correlated copies and adds mode-collapse pressure. Scaling results mark the exact boundary: prefix conditioning helps rescue dead or starved prompts (Setlur et al., 2026; Zhang et al., 2025), whereas inflating live groups trades away diversity.

That same rich-get-richer amplification plays out across training steps whenever RLVR spends updates overtraining. Short single-seed GRPO runs highlighted the split across model capability. On hard 0.5B prompts (16 train, 10 held-out, 32 steps), plain GRPO drove rollout diversity from 0.83 down to 0.10 and cut held-out multi-sample pass@k from 0.70 to 0.30 (7/10 to 3/10, Fisher $p = 0.18$). Single-sample pass@1 stayed flat at 0.16 to 0.20, inside ±0.15 standard error. Adding an entropy floor ($\lambda_{\text{ent}} = 0.02$) held diversity at 0.97 and kept held-out pass@k at 0.80 (8/10 vs. 3/10, Fisher $p = 0.07$). On learnable hard 1.5B prompts (24 train, 12 held-out, pass@1 between 0.03 and 0.20, 50 steps), only the baseline GRPO arm completed. Pass@1 climbed from 0.181 to 0.500, unbiased pass@4 rose from 0.504 to 0.937, and pass@12 reached 1.000, while diversity stayed near ceiling (1.000 to 0.958) until prompts entered saturation.

Read alongside longer 300-step scaling studies, those two directional snapshots fit one coherent picture. Nguyen et al. (2025), Yuan et al. (2026), and Dong et al. (2025) show that collapse severity tracks the fraction of updates spent overtraining. Severe capability mismatch pushes that fraction toward 100% from step one (fast collapse at 0.5B), whereas capable models stay healthy while actively learning and degrade once prompts saturate. Two mechanistic studies sharpen how that narrowing happens. Zhou & Li (2026) find that per-token likelihood shifts under RLVR are 11× to 16× larger *before* the first major reasoning fork than downstream. Supplying an unselected opening prefix lifts completion rates on low-access paths from 0.018 to 0.212, directly corroborating our early-fork geometry. Yu & Dieng (2026) show that valid strategies die whenever they start rare, because binary RLVR rewards initial frequency over strategy quality.

## 6. Breaking out of the binary box, and what remains open

Stepping back to the 2025–2026 literature, the probabilistic collapse of Section 2 and the measurements of Sections 3 through 5 organize the field cleanly.

### Six assumptions that bound binary collapse

Because Section 2's collapse argument is easy to over-apply, the table below maps all six of its assumptions beside the real settings where each breaks:

| Assumption | What breaks it in practice | What changes when it breaks | Active work |
|---|---|---|---|
| Binary pass/fail reward $r$ | Unit-test pass rates, rubrics, soft graders | Winning traces can be ranked against each other | Code test suites, rubric pipelines |
| Single frozen EM step | Multi-step online training | Faster-distilling winners steer future mode coverage | Curriculum and faithfulness filtering |
| On-policy sampling | Replay buffers and stale rollouts | Importance ratios and staleness controls matter | AR3PO, ExGRPO, DyJR |
| Expectation-level updates | Variable lengths, std scaling, PPO clipping | Length and clip terms shift effective token weights | Dr.GRPO, DAPO |
| Short effective horizon ($T_{\text{eff}} \approx 1$) | Multi-turn tool use and coding agents | Within-trajectory variance makes step credit first-order | RTMC, ELPO, CVT-RL, Self-Credit |
| Verifier equals true goal | Answer checkers as proxies for valid reasoning | Down-weighting shortcuts changes the training target | Measurement-gap audits (Wu et al., 2025b) |

Rows 4 and 5 explain two major shifts across 2025 and 2026. First, 2025's most reliable training gains came from fixing length normalization and clipping in Dr.GRPO (Liu et al., 2025) and DAPO (Yu et al., 2025) rather than adding token credit. Second, token-credit work migrated steadily toward multi-turn agentic tasks where $T_{\text{eff}}$ is large. RTMC reports +3.2 percentage points pass@1 on SWE-bench Verified (Wang et al., 2026), ELPO targets tool-integrated reasoning (Liang et al., 2026), CVT-RL adds step-level counterfactual credit for long-horizon agents (Meng, 2026), and Self-Credit introduces intra-group turn-level rescaling (Yin et al., 2026). Single-turn failure localization and prefix resets—VPPO (Liu et al., 2026), SRPO (Samanta et al., 2026), and SPO's group-free baselines (Xu & Ding, 2025)—and multi-step cross-encoder plugins like SCPO (Xu et al., 2026), which reports a null on math reasoning, map cleanly onto the boundaries of this table.

### Three mechanisms that escape single-turn binary collapse

Outside long-horizon agents, three mechanisms escape the single-turn binary box.

**1. Proposals outside $\pi_{\text{old}}$ and the importance-weight trap.** Because on-policy policy gradients put zero reward gradient on unsampled trajectories, tabular policies strictly sharpen and keep large-k pass@k bounded by the base model (Yue et al., 2025). Neural networks can still shift mass onto unseen completions via parametric generalization, the mechanism behind prolonged KL-reset training in ProRL (Liu et al., 2025), two-stage grokking in DELTA-Code (Sun et al., 2025), and Bayesian Boundary Gating away from saturated prompts (Yuan et al., 2026). Wu et al. (2025a) capture that exact tension in *"The Invisible Leash: Why RLVR May or May Not Escape Its Origin."*

Reaching rare solutions deliberately requires sampling from a proposal $q$ outside $\pi_{\text{old}}$, such as higher temperature, external tools, or a forced prefix. Consider a proposal $q_u$ that forces response prefix $u_{1:m}$ and samples the continuation on-policy from $\pi_{\text{old}}$. Because $q_u$ never generates completions outside $u_{1:m}$, covering importance sampling over $\pi_{\text{old}}$ mixes unhinted and hinted draws, $q = (1 - \alpha)\pi_{\text{old}} + \alpha q_u$, or randomizes over covering prefixes. On any forced-prefix completion, every continuation token cancels from the pure ratio:

$$
\frac{\pi_{\text{old}}(y \mid x)}{q_u(y \mid x)} = \pi_{\text{old}}(u_{1:m} \mid x) = e^{-S},
$$

where $S = -\log \pi_{\text{old}}(u_{1:m} \mid x)$ is the prefix's surprisal in nats. That cancellation creates a severe bottleneck. A genuinely useful prefix that $\pi_{\text{old}}$ would rarely generate receives exponentially crushed weight ($\sim e^{-S} / \alpha$ in the mixture whenever $e^{-S} \ll \alpha$). Across hints of different surprisals $S_i$, the least surprising hint dominates the trajectory weights $W_i$ and collapses the effective sample size $\mathrm{ESS} = (\sum_i W_i)^2 / \sum_i W_i^2$ toward 1.

Twisted sequential Monte Carlo (Zhao et al., 2024) offers a cleaner proposal-side role for weak value estimators. Setting $\widehat\psi(x, y_{\lt 1}) = 1$ and exact terminal indicator $\widehat\psi(x, y) = r(x, y)$, incremental particle weights

$$
w_t = \frac{\pi_{\text{old}}(y_t \mid x, y_{\lt t})}{q(y_t \mid x, y_{\lt t})} \frac{\widehat\psi(x, y_{\le t})}{\widehat\psi(x, y_{\lt t})}
$$

preserve consistency of self-normalized SMC for *any* strictly positive intermediate guidance function $\widehat\psi$ under covering proposal support. Twisted SMC cannot rescue a forced-prefix $q_u$ whose $e^{-S}$ sits far below $V(x)$, because even the optimal twist ratio $V(x, u_{1:m}) / V(x) \le 1 / V(x)$ cannot cancel $e^{-S}$. Instead, it improves ESS when sampling *incrementally* under locally twisted proposals or resampling on-policy particles step by step. Crucially, weak guidance degrades ESS rather than biasing the asymptotic target. Moving a hint or weak head from a multiplicative token weight into a proposal or CCA baseline therefore dissolves prompting bias. In our own dead-prompt twisted-SMC test with the weak 0.33 frozen BCE head, healthy ESS near 5/10 simply tied plain sampling because the guidance was too weak to steer, and we did not run self-hint proposal training. In practice, the real obstacle on the proposal side is teaching the model to internalize hinted solutions without remaining hint-dependent. That is the exact problem tackled by Scaf-GRPO (Zhang et al., 2025), PrefixRL (Setlur et al., 2026), HiLL (Xia et al., 2026), and HHD (Wang et al., 2026), which reports +8% on SWE-bench Verified via scaffolded self-distillation.

**2. Objectives beyond exponential tilting.** KL penalties against $\pi_{\text{old}}$ remain inside the exponential tilt family $\pi_\tau^{\ast}(y \mid x) \propto \pi_{\text{old}}(y \mid x) \exp(r(x, y)/\tau)$. Assuming $V(x) \gt 0$, conditioning on binary winners ($r = 1$) cancels the constant factor $e^{1/\tau}$ for every completion $y$:

$$
\pi_\tau^{\ast}(y \mid x, r = 1) = \frac{\pi_{\text{old}}(y \mid x) r(x, y) e^{1/\tau}}{\sum_{z: r(x, z) = 1} \pi_{\text{old}}(z \mid x) e^{1/\tau}} = P_{\pi_{\text{old}}}(y \mid x, r = 1) = \pi^{\ast}(y \mid x).
$$

For every KL temperature $\tau \gt 0$, KL regularization slows collapse yet preserves the exact rich-get-richer imbalance of $\pi_{\text{old}}$ among winners.

Leaving that tilt family requires dropping $\pi_{\text{old}}$ from the target distribution. On a bounded-length sequence space ($T \le T_{\max}$ over vocabulary $\Sigma$), both maximum-entropy RL, which maximizes $\mathbb E_\pi[r] + \lambda_{\text{ent}} H(\pi)$, and pure GFlowNet trajectory balance (Malkin et al., 2022) share the same Gibbs optimum $\pi_{\text{GFN}}(y \mid x) \propto \exp(\eta r(x, y))$ with $\eta = 1 / \lambda_{\text{ent}}$. Conditioned on winning, that ideal target is uniform across all binary winners regardless of initial frequency under $\pi_{\text{old}}$. Yet optimizing it directly is hard because the partition function $Z(x) = \sum_{y: \lvert y \rvert \le T_{\max}} \exp(\eta r(x, y))$ sums over vocabulary space ($\ge \lvert \Sigma \rvert^{T_{\max}}$ strings) rather than averaging under $\pi_{\text{old}}$. In standard KL-anchored policy gradient, a large raw token-entropy bonus dumps probability onto nonsensical failing strings while a small bonus leaves the KL anchor in charge. Meanwhile, estimating $Z(x)$ via raw group importance sampling from a proposal $q$,

$$
\widehat Z(x) = \frac{1}{G} \sum_{i=1}^G \frac{\exp(\eta r_i)}{q(y^{(i)} \mid x)},
$$

suffers catastrophic $1/q$ variance on long chains of thought, unlike targets $\propto \pi_{\text{old}} g(r)$ whose normalizing constant is a cheap on-policy expectation $\frac{1}{G}\sum_i g(r_i)$.

FlowRL (Zhu et al., 2025) makes reward-distribution matching workable for LLMs by learning a lightweight partition network $Z_\phi(x)$, normalizing log-probabilities by completion length $\frac{1}{T}\log \pi_\theta(y \mid x)$, and applying clipped importance weights. Length normalization stabilizes gradients on long chains of thought (at the cost of departing from exact length-unweighted uniformity across variable-length winners) and reports roughly +10% over GRPO on 32B math benchmarks with ~2× diversity. That same partition-function barrier has motivated alternatives such as $\beta$-Bregman Policy Optimization (Hou et al., 2026), which preserves diversity through information projection rather than vocabulary-wide uniform balancing, alongside an active debate over coverage-shaped objectives (Chen et al., 2025; Yu, 2025).

**3. Off-policy replay and doubly-robust credit.** Experience replay buffers such as AR3PO, ExGRPO, and DyJR (Zhang et al., 2025; Zhan et al., 2025; Li et al., 2026) open a third niche. On-policy, a direct value model enters only as a control variate whose analytical gradient and sample term cancel in expectation. Strictly off-policy, doubly-robust estimators combine a direct value model with importance-weighted residuals to curb ratio variance while staying unbiased for the single-step update under the replay prefix distribution whenever either the direct model or the step ratio is accurate (full multi-step on-policy unbiasedness still requires prefix ratios). Step-level counterfactual credit has reached long-horizon agents in CVT-RL (Meng, 2026), whereas token-level doubly-robust fusion with a process-reward model remains untested at training scale.

### Reconciling the headline gains, and two decisive open experiments

One empirical tension deserves a candid accounting. Our analysis predicts that on strictly binary, single-turn, short-horizon math RLVR ($T_{\text{eff}} \approx 1$), per-token credit acts mostly on variance and convergence speed, yielding modest, setup-sensitive margins over strong sequence baselines. Yet prominent papers report large headline gains: PRIME reports +6.9% math accuracy and 2.5× sample efficiency over outcome-only RLOO (+15.1% average over SFT), and SC-GRPO reports roughly +8.1% over GRPO averaged across five benchmarks spanning math, code, and agentic tasks.

Two explanations divide that gap. Single-turn binary math margins may shrink under matched forward-pass budgets, multiple seeds, and saturation controls—the evaluation discipline argued for by Wu et al. (2025b). Or durable gains may live inside the rows of our Section 6 table where binary collapse breaks: code and agentic horizons, fractional test suites, off-policy reuse, or clipping structure. That yields a sharp falsifiable prediction. Under strictly binary terminal rewards on single-turn math with matched compute and multi-seed controls, large token-credit margins over GRPO and RLOO will shrink, while durable gains will persist wherever horizon length, reward granularity, or off-policy structure breaks the collapse.

Two targeted experiments would resolve the biggest remaining unknowns at modest compute.

First, nobody has benchmarked sequence baselines, PRIME's implicit PRM, trainable level-supervised heads, Synthetic Returns, and Monte Carlo estimators across $C$ on one shared rollout corpus. Level-supervised heads fit directly to counted group pass rates would test whether a fine-tuned backbone clears our 0.45 frozen ceiling without extra deployment passes. Every cheap credit method today also consumes noisy point estimates as if they were noise-free. Even HAPO gates on next-token model uncertainty rather than estimator uncertainty $\sigma_t^2$. A natural variance-damping hypothesis is empirical shrinkage toward uniform credit,

$$
\bar\Delta_t = \frac{\sigma_0^2}{\sigma_0^2 + \sigma_t^2} \widehat\Delta_t,
$$

where $\sigma_0^2$ sets the shrinkage scale and disagreement between two cheap estimators proxies $\sigma_t^2$. That heuristic is not exact Bayes. True $\Delta_t^{\ast}$ is not zero-mean, shared estimator bias can hide behind low disagreement, and shrinking multiplicative weights toward 1 makes sense only on positive updates. Still, charting bias, variance, and oracle agreement across the full frontier on one corpus would finally settle which estimator corner earns its compute.

Second, and deeper, we still do not know which mechanism causes RL to construct genuinely new reasoning paths beyond the base model's pass@k. Published support-expansion results (ProRL, DELTA-Code, Bayesian Boundary Gating) bundle four or five modifications on 7B+ models where true support mass cannot be measured directly, while recent theory analyzes finite-group composition with atomic skills held fixed (Huang et al., 2026). Training a small 10M–50M transformer from scratch on a two-skill composition task—where both atomic skills exist in pretraining yet initial composition probability is near zero (so pass@B is negligible at practical budgets)—would turn sharpening versus support expansion into an exact measurement. Running a multi-seed 2×2 factorial over experience replay and dense stage rewards while tracking exact probability mass on valid compositions alongside exact $V$, $\pi^{\ast}$, and $\Delta_t^{\ast}$ would trade 7B transfer certainty for complete observability.

### The takeaway

On short-horizon binary tasks, RLVR is mostly *search and distill*: find winning solutions under the current policy and imitate them without collapsing diversity. Uniform sequence credit looks naive on a 300-token math trace, yet once you write down what a pass/fail bit actually specifies, most of the mystery disappears. Per-token credit is not obsolete—it becomes genuinely first-order the moment effective horizon grows, rewards become richer than a single bit, or training moves off-policy. On single-turn binary math, though, the leverage sits elsewhere: better proposals to reach rare solutions, objectives that preserve multiple valid modes, and knowing when a policy is still searching versus overtraining.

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
- Y. Hou et al. Diversity-preserving RLVR via information projection (β-Bregman policy optimization). arXiv:2612.38168.
