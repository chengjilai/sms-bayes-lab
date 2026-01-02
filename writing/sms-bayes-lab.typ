#show link: underline
#set text(font: ("New Computer Modern", "DejaVu Serif"))
#show math.equation: set text(font: ("New Computer Modern Math", "DejaVu Math TeX Gyre"))
#show table.cell.where(y: 0): strong
#show table: set align(center)
#set table(
  stroke: (x, y) => if y == 0 {
    (bottom: 0.7pt + black)
  },
  align: (x, y) => (
    if x > 0 { center }
    else { left }
  ),
)
#show title: set text(size: 17pt)
#show title: set align(center)
#set page(
  header: align(
    right + horizon,
    context document.title,
  ),
  footer: align(
    center,
    context counter(page).display(),
  ),
)

#title[SMS Spam Detection with Bayes’ Rule: \ From Probabilistic Modeling to Statistical Inference]

#align(center)[
    Jilai Cheng \
    #link("mailto:chengjilai@sjtu.edu.cn")
  ]

#let report = json("tables/metrics.json")
#let metrics = report.at("metrics")
#let ci95 = report.at("ci_95")
#let conf = report.at("confusion")
#let ds = report.at("dataset")
#let settings = report.at("settings")
#let f4(x) = calc.round(x * 10000) / 10000
#let data = json("tables/data_summary.json")
#let comp = json("tables/model_comparison.json")
#let sweep = json("tables/alpha_sweep.json")
#let vocab = json("tables/vocab_sweep.json")
#let pr = json("tables/pr_curve.json")
#let spam_n = data.at("label_counts").at("spam")
#let ham_n = data.at("label_counts").at("ham")
#let total_n = spam_n + ham_n
#let spam_rate = f4(spam_n / total_n)


#align(center)[
  #set par(justify: false)
  *Abstract*\
  This project uses the UCI SMS Spam Collection dataset and builds a Naive Bayes spam classifier under a bag-of-words representation. Starting from Bayes’ rule, we derive the likelihood decomposition under the conditional-independence assumption and estimate parameters with Laplace smoothing. With a fixed random seed and a fixed train/test split, we report standard classification metrics and quantify uncertainty via bootstrap resampling by constructing 95% confidence intervals for Accuracy and F1. We also discuss key modeling assumptions and limitations.
]

= Introduction

SMS spam detection is a standard binary classification problem. Given a message text $X$, the goal is to predict the label $Y in {"spam", "ham"}$. From a probabilistic perspective, we estimate the posterior probability $P(Y = "spam" | X)$ and make a decision based on that posterior.

Naive Bayes is simple to implement, interpretable, and often strong on text data. It is therefore a good fit for a probability and statistics course project: it demonstrates Bayes’ rule and conditional probability clearly, while also allowing basic statistical inference (confidence intervals) in evaluation.

Multinomial Naive Bayes is a classic baseline for text classification; see the comparison of event models by McCallum and Nigam @mccallum1998event and later analyses of its assumptions @rennie2003tackling. The SMS Spam Collection used here has also been studied in the context of SMS spam filtering @almeida2011sms.

= Data

The dataset is the UCI SMS Spam Collection @uci_sms_spam. Each line contains a label (spam/ham) and a message.

Dataset sizes (auto-loaded from program output):

- Total: #ds.at("n_total")
- Train: #ds.at("n_train")
- Test: #ds.at("n_test")

For reproducibility, we fix the random seed $"seed" = #settings.at("seed")$ and use a fixed train/test split ratio $"test_ratio" = #settings.at("test_ratio")$.

== Class distribution

#figure(
  table(
    columns: 2,
    table.header([label], [count]),
    [spam], [#data.at("label_counts").at("spam")],
    [ham], [#data.at("label_counts").at("ham")],
  ),
  caption: [Class distribution (spam vs ham).],
)

The dataset is class-imbalanced: the spam rate is approximately #spam_rate. Therefore, Accuracy alone can be misleading; we also report Precision/Recall/F1.

== Message length

We summarize message lengths (in characters and tokens) to provide intuition about scale and distribution. This section reports descriptive statistics.

Character length (chars):

#let lc = data.at("length_chars")
#figure(
  table(
    columns: 5,
    table.header([subset], [mean], [median], [p25], [p75]),
    [all], [#f4(lc.at("all").at("mean"))], [#f4(lc.at("all").at("median"))], [#f4(lc.at("all").at("p25"))], [#f4(lc.at("all").at("p75"))],
    [spam], [#f4(lc.at("spam").at("mean"))], [#f4(lc.at("spam").at("median"))], [#f4(lc.at("spam").at("p25"))], [#f4(lc.at("spam").at("p75"))],
    [ham], [#f4(lc.at("ham").at("mean"))], [#f4(lc.at("ham").at("median"))], [#f4(lc.at("ham").at("p25"))], [#f4(lc.at("ham").at("p75"))],
  ),
  caption: [Character length descriptive statistics.],
)

Token length (tokens):

#let lt = data.at("length_tokens")
#figure(
  table(
    columns: 5,
    table.header([subset], [mean], [median], [p25], [p75]),
    [all], [#f4(lt.at("all").at("mean"))], [#f4(lt.at("all").at("median"))], [#f4(lt.at("all").at("p25"))], [#f4(lt.at("all").at("p75"))],
    [spam], [#f4(lt.at("spam").at("mean"))], [#f4(lt.at("spam").at("median"))], [#f4(lt.at("spam").at("p25"))], [#f4(lt.at("spam").at("p75"))],
    [ham], [#f4(lt.at("ham").at("mean"))], [#f4(lt.at("ham").at("median"))], [#f4(lt.at("ham").at("p25"))], [#f4(lt.at("ham").at("p75"))],
  ),
  caption: [Token length descriptive statistics.],
)

Token-length histogram (spam vs ham, auto-generated):

#figure(
  image("figures/token_length_hist.svg", width: 100%),
  caption: [Token length histogram (spam vs ham).],
)

= Method

== Bayes’ rule and the decision rule

For features $X$ and label $Y$, Bayes’ rule is:

$ P(Y | X) = (P(X | Y) P(Y)) / P(X) $.

For binary classification we use the maximum-a-posteriori (MAP) decision rule: choose the class that maximizes $P(y | X)$. Since $P(X)$ does not depend on the class, this is equivalent to comparing $P(X | y) P(y)$.

To make the notation explicit, let the class prior be

$ pi_y = P(Y = y) $,

and let the message be represented by a bag-of-words count vector $x = (x_w)_(w in V)$ over a vocabulary $V$.

== Naive Bayes

We represent a message as bag-of-words features $X=(X_1, ..., X_d)$ where each $X_i$ is the count of token $i$. The key assumption is conditional independence: features are (approximately) independent given $Y$, so the likelihood factorizes into a product of token-wise conditional probabilities.

In the multinomial Naive Bayes model, we introduce per-class token probabilities

$ theta_(y, w) = P(W = w | Y = y) $,

and define the likelihood for a message with total token count $n = sum_(w in V) x_w$ as

$ P(X = x | Y = y) = (n! / product_(w in V) x_w!) product_(w in V) theta_(y, w)^(x_w) $.

The multinomial coefficient does not depend on $y$, so the MAP decision can be written in log-space as

$ hat(y)(x) = op("argmax", limits: #true)_y (ln pi_y + sum_(w in V) x_w ln theta_(y, w)) $.

To avoid numerical underflow from multiplying many probabilities, we compute in log space: products become sums, and token counts act as weights.

== Log-odds form and linear score

For two classes $y in {"spam", "ham"}$, the MAP decision is equivalent to comparing a *log-odds* score.

Define the log-posterior ratio

$
Lambda(x)
= ln((P(Y="spam" | x)) / (P(Y="ham" | x))).
$

Using Bayes’ rule and cancelling the class-independent terms, we obtain

For readability, write $pi_("spam") = P(Y="spam")$ and $pi_("ham") = P(Y="ham")$. Also define class-conditional token probability functions

$ theta_("spam")(w) = P(W=w | Y="spam") $, and $ theta_("ham")(w) = P(W=w | Y="ham") $.

$ Lambda(x) = ln(pi_("spam") / pi_("ham")) + sum_(w in V) x_w (ln theta_("spam")(w) - ln theta_("ham")(w)) $.

Thus the classifier is a linear scoring rule in the feature vector $x$ (in log space): predict "spam" if $Lambda(x) > 0$ and "ham" otherwise.

This form makes the roles of the prior term $ln(pi_("spam") / pi_("ham"))$ and the per-token log-likelihood ratios explicit.

== Parameter estimation and smoothing

We estimate the prior $P(Y)$ using empirical frequencies in the training set. For conditional probabilities, we use Laplace (add-$alpha$) smoothing to avoid zero probability for unseen tokens.

Let $N_y$ be the total number of tokens observed in class $y$ in the training set, and let $N_(y, w)$ be the number of times token $w$ appears in class $y$. The maximum-likelihood estimate is

$ hat(theta)_(y, w) = N_(y, w) / N_y $.

To reduce variance and avoid zeros, we apply add-$alpha$ smoothing:

$ hat(theta)_(y, w) = (N_(y, w) + alpha) / (N_y + alpha |V|) $.

From a Bayesian viewpoint, this corresponds to a symmetric Dirichlet prior

$ theta_y ~ "Dirichlet"(alpha, ..., alpha) $,

which yields the above posterior mean estimate under the multinomial model.

Let $c$ be the count of a token in class $y$, $n$ the total token count in class $y$, and $|V|$ the vocabulary size. With smoothing:

$ p = (c + alpha) / (n + alpha |V|) $, where $alpha > 0$.

We use $alpha = #settings.at("alpha")$.

Two limiting cases help interpret $alpha$:

$ lim_(alpha -> 0^+) hat(theta)_(y, w) = N_(y, w) / N_y $,

and as $alpha$ becomes very large, $hat(theta)_(y, w) approx 1 / |V|$.

So larger $alpha$ pushes class-conditional distributions toward uniform, reducing sensitivity to rare tokens.

= Experiments and results

== Metrics

Treating spam as the positive class, we compute Accuracy, Precision, Recall, and F1 from the confusion matrix (TP/FP/TN/FN).

Formally, letting $"TP", "FP", "TN", "FN"$ denote the usual confusion-matrix counts, define

$ P = "TP" / ("TP" + "FP") $,

$ R = "TP" / ("TP" + "FN") $,

and

$ "Acc" = ("TP" + "TN") / ("TP" + "FP" + "TN" + "FN") $.

The general $F_beta$ score (with Greek $beta$) is

$ F_beta = (1 + beta^2) (P · R) / (beta^2 P + R) $,

and $F_1$ is the special case $beta = 1$.

== Baseline results (count features)

All values in this section are auto-loaded from the program output.

Unless noted otherwise, the baseline model uses bag-of-words counts with multinomial Naive Bayes on the fixed train/test split, using add-$alpha$ smoothing with $alpha = #settings.at("alpha")$.

Confusion matrix (test set):

#figure(
  table(
    columns: 3,
    table.header([ ], [pred spam], [pred ham]),
    [true spam], [#conf.at("tp")], [#conf.at("fn")],
    [true ham],  [#conf.at("fp")], [#conf.at("tn")],
  ),
  caption: [Confusion matrix on the test set.],
)

Main metrics:

#figure(
  table(
    columns: 2,
    table.header([metric], [value]),
    [Accuracy], [#f4(metrics.at("accuracy"))],
    [Precision], [#f4(metrics.at("precision"))],
    [Recall], [#f4(metrics.at("recall"))],
    [F1], [#f4(metrics.at("f1"))],
  ),
  caption: [Classification metrics on the test set.],
)

== Ablation: binary vs count features

To isolate the effect of the feature mapping while keeping the split and learning rule fixed, we compare two variants:

- count: bag-of-words counts (baseline above)
- binary: binary presence/absence (0/1), i.e., $x_w -> I(x_w > 0)$

#let mc = comp.at("mcnemar")
#let pt = comp.at("permutation_f1")
#figure(
  table(
    columns: 5,
    table.header([model], [acc], [prec], [rec], [f1]),
    [count],
      [#f4(comp.at("count").at("metrics").at("accuracy"))],
      [#f4(comp.at("count").at("metrics").at("precision"))],
      [#f4(comp.at("count").at("metrics").at("recall"))],
      [#f4(comp.at("count").at("metrics").at("f1"))],
    [binary],
      [#f4(comp.at("binary").at("metrics").at("accuracy"))],
      [#f4(comp.at("binary").at("metrics").at("precision"))],
      [#f4(comp.at("binary").at("metrics").at("recall"))],
      [#f4(comp.at("binary").at("metrics").at("f1"))],
  ),
  caption: [Comparison of count vs binary features on the test set.],
)

For a paired comparison on the same test set, we can apply McNemar’s exact test. The discordant pairs are:

- $b$ (count correct, binary wrong): #mc.at("b")
- $c$ (count wrong, binary correct): #mc.at("c")

The two-sided p-value is #f4(mc.at("p_value")). This test answers whether there is a systematic difference in correctness (it does not measure effect size).

For the original paired-proportions test and discussion, see @mcnemar1947note.

Mathematically, if $b$ is the number of examples where model A is correct and model B is wrong, and $c$ is the reverse, then under the null hypothesis of equal error rates we have

$ b ~ "Binomial"(n, 1/2),  n = b + c $,

and a common exact two-sided p-value is

$ p = min(1, 2 · sum_(i=0)^(min(b, c)) binom(n, i) (1/2)^n ) $.

We also run a paired permutation test on the test set for the F1 difference, using the statistic

$ Delta = F_1^(A) - F_1^(B) $,

where $A$ is the count model and $B$ is the binary model. Under the null hypothesis that the two predictors are exchangeable per example, we generate a permutation by independently swapping $(hat(y)_(A, i), hat(y)_(B, i))$ for each test item $i$ with probability $1/2$, recompute $Delta^*$, and use a two-sided p-value.

With $B$ permutations, a standard (+1) estimate is

$ p = (1 + sum_(b=1)^B I(|Delta_b^*| >= |Delta_"obs"|)) / (B + 1) $.

General references for permutation testing include @good2005permutation.

- Observed $Delta$: #f4(pt.at("delta_obs"))
- Permutations: #pt.at("n_permutations")
- Two-sided p-value: #f4(pt.at("p_value"))

== Decision analysis (threshold trade-off)

The classifier outputs a posterior score $s(x) = P(Y = "spam" | x)$. The default MAP decision rule corresponds to predicting spam when $s(x) > 1/2$.

More generally, we can choose a threshold $t \in [0, 1]$ and predict spam when $s(x) \ge t$. Sweeping $t$ traces a precision–recall curve, which summarizes the trade-off between false positives and false negatives on an imbalanced dataset.

Formally, define the thresholded decision rule by predicting spam if the score exceeds the threshold:

- $hat(y)_t(x) = "spam"$ if $s(x) \ge t$
- $hat(y)_t(x) = "ham"$ otherwise.

Let $"TP"(t), "FP"(t), "FN"(t)$ be the confusion-matrix counts induced by $hat(y)_t$ on the test set. Then

$ "Precision"(t) = "TP"(t) / ("TP"(t) + "FP"(t)) $,

$ "Recall"(t) = "TP"(t) / ("TP"(t) + "FN"(t)) $.

The precision–recall curve plots $("Recall"(t), "Precision"(t))$ as $t$ varies.

#figure(
  image("figures/pr_curve.svg", width: 100%),
  caption: [Precision–recall curve on the test set (count vs binary features).],
)

We also report average precision (AP), which summarizes the PR curve by averaging precision at the points where recall increases. For a ranked list of test items sorted by $s(x)$, a standard definition is

$ "AP" = (1 / N_+) sum_(k=1)^n I(y_k = 1) "Precision"(k) $,

where $N_+$ is the number of positive (spam) items, $y_k$ is the label of the $k$-th ranked item, and $"Precision"(k)$ is precision among the top-$k$ items.

#figure(
  image("figures/f1_threshold.svg", width: 100%),
  caption: [F1 as a function of the decision threshold $t$ on the test set.],
)

The second plot shows $F_1(t)$, computed from $"Precision"(t)$ and $"Recall"(t)$ as

$ F_1(t) = 2 · "Precision"(t) · "Recall"(t) / ("Precision"(t) + "Recall"(t)) $.

Maximizing $F_1(t)$ over $t$ yields an operating point that balances precision and recall under equal weight.

#let pr_count = pr.at("count")
#let pr_bin = pr.at("binary")

#figure(
  table(
    columns: 4,
    table.header([model], [AP], [best-F1 threshold $t$], [best F1]),
    [count], [#f4(pr_count.at("average_precision"))], [#f4(pr_count.at("best_by_f1").at("threshold"))], [#f4(pr_count.at("best_by_f1").at("f1"))],
    [binary], [#f4(pr_bin.at("average_precision"))], [#f4(pr_bin.at("best_by_f1").at("threshold"))], [#f4(pr_bin.at("best_by_f1").at("f1"))],
  ),
  caption: [Decision-focused summary: average precision (AP) and the best-F1 operating point (test set).],
)

== Robustness checks (sensitivity analyses)

After the baseline and the ablation above, we run two small robustness checks on the *same* fixed train/test split. These are not intended as a full model-selection procedure (they reuse the test set), but they help interpret sensitivity to common design choices.

=== Smoothing strength (alpha sweep)

To study the effect of Laplace smoothing, we run an $alpha$ sweep on the *same* train/test split and evaluate on the same test set. This is not a full hyperparameter search (we are reusing the test set), but it provides intuition about sensitivity.

Note that the smoothed estimate depends on $|V|$ through the denominator $N_y + alpha |V|$. Therefore, sweeping $alpha$ changes the relative weight of the prior pseudo-counts compared to observed token counts.

#let best = sweep.at("best_by_f1")

Best (by F1 for the count model): $alpha = #best.at("alpha")$, F1 = #f4(best.at("f1")), Accuracy = #f4(best.at("accuracy")).

#figure(
  image("figures/alpha_sweep_f1.svg", width: 100%),
  caption: [Alpha sweep on the test set (F1).],
)

#figure(
  table(
    columns: 5,
    table.header([alpha], [F1 (count)], [F1 (binary)], [Acc (count)], [Acc (binary)]),
    ..range(0, sweep.at("alphas").len()).map(i => (
      [#sweep.at("alphas").at(i)],
      [#f4(sweep.at("count").at("f1").at(i))],
      [#f4(sweep.at("binary").at("f1").at(i))],
      [#f4(sweep.at("count").at("accuracy").at(i))],
      [#f4(sweep.at("binary").at("accuracy").at(i))],
    )).flatten(),
  ),
  caption: [Alpha sweep results (F1 and Accuracy).],
)

=== Feature set size (vocabulary sweep)

We run a vocabulary sweep. To measure sensitivity to the number of features, we build a training vocabulary from the top-$K$ most frequent tokens in the training split and then restrict all bag-of-words vectors to that vocabulary.

Formally, let $V_K$ denote the set of the top-$K$ tokens by training frequency (so $V_K$ is a subset of $V$). Define a projection (restriction) operator by

- $(op("proj")_(V_K)(x))_w = x_w$ if $w in V_K$
- $(op("proj")_(V_K)(x))_w = 0$ otherwise.

We then train and evaluate using $x^(K) = op("proj")_(V_K)(x)$.

Binary features correspond to the mapping $x_w -> I(x_w > 0)$, i.e., presence/absence: $x^("bin")_w = I(x_w > 0)$.

Because $|V|$ in the smoothing denominator changes with $K$, this sweep also indirectly changes the amount of smoothing applied per token when $alpha$ is held fixed.

#let vbest = vocab.at("best_by_f1")

Best (by F1 for the count model): $K = #vbest.at("vocab_size")$, F1 = #f4(vbest.at("f1")), Accuracy = #f4(vbest.at("accuracy")).

#figure(
  image("figures/vocab_sweep_f1.svg", width: 100%),
  caption: [Vocabulary size sweep on the test set (F1).],
)

#figure(
  image("figures/vocab_sweep_acc.svg", width: 100%),
  caption: [Vocabulary size sweep on the test set (Accuracy).],
)

#figure(
  table(
    columns: 5,
    table.header([vocab size $K$], [F1 (count)], [F1 (binary)], [Acc (count)], [Acc (binary)]),
    ..range(0, vocab.at("vocab_sizes").len()).map(i => (
      [#vocab.at("vocab_sizes").at(i)],
      [#f4(vocab.at("count").at("f1").at(i))],
      [#f4(vocab.at("binary").at("f1").at(i))],
      [#f4(vocab.at("count").at("accuracy").at(i))],
      [#f4(vocab.at("binary").at("accuracy").at(i))],
    )).flatten(),
  ),
  caption: [Vocabulary size sweep results (F1 and Accuracy).],
)

= Statistical inference

This section reports confidence intervals.

To quantify uncertainty in test-set estimates, we use bootstrap resampling: sample the test set with replacement, recompute the statistic (Accuracy, F1), and use quantiles to form a 95% confidence interval.

Let $T(D)$ be a statistic computed from the test set $D$ (e.g., $T$ is Accuracy or $F_1$). The bootstrap draws $D_1^*, ..., D_B^*$ by sampling $|D|$ examples with replacement from $D$ and computes

$ T_b^* = T(D_b^*) $.

The percentile confidence interval at significance level $alpha$ is

$ [ q_(alpha / 2), q_(1 - alpha / 2) ] $,

where $q_p$ is the empirical $p$-quantile of the bootstrap values $T_1^*, ..., T_B^*$. In this report, we use $alpha = 0.05$ (i.e., 95% CI).

For background and practical guidance on the bootstrap, see @efron1993bootstrap.

We use $B = #settings.at("bootstrap_B")$ bootstrap resamples.

95% confidence intervals (auto-loaded):

#figure(
  table(
    columns: 3,
    table.header([metric], [95% CI (lo)], [95% CI (hi)]),
    [Accuracy], [#f4(ci95.at("accuracy").at("lo"))], [#f4(ci95.at("accuracy").at("hi"))],
    [F1], [#f4(ci95.at("f1").at("lo"))], [#f4(ci95.at("f1").at("hi"))],
  ),
  caption: [Bootstrap 95% confidence intervals (test set).],
)

The intervals suggest that performance is fairly stable under the current split and feature design, while still reflecting randomness from a finite test set.

= Conclusion

We implemented a Naive Bayes SMS spam classifier derived from Bayes’ rule and validated it on a real dataset. In this experiment, the test-set Accuracy is #f4(metrics.at("accuracy")) and F1 is #f4(metrics.at("f1")); the bootstrap 95% confidence intervals indicate limited variability.

One key caveat is that conditional independence is an assumption, not a fact: tokens are correlated, so the model may make systematic errors on specific phrases or contexts. The dataset is also imbalanced (spam rate ≈ #spam_rate), so Precision/Recall/F1 are important for interpretation.

Finally, results depend on the split and preprocessing choices. A stricter evaluation could use $k$-fold cross-validation and compare multiple preprocessing/feature variants.

= Appendix
Code for this project is available at #link("https://github.com/chengjilai/sms-bayes-lab") 

#bibliography("works.bib")