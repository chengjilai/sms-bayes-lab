from __future__ import annotations

import argparse
import math
import statistics
import random
from collections import Counter
from pathlib import Path
from typing import Any, cast

from sms_bayes_lab.bootstrap import bootstrap_ci
from sms_bayes_lab.constants import DEFAULT_SEED, DATASET_PAGE_URL, DATASET_ZIP_URL
from sms_bayes_lab.dataset import ensure_dataset, load_dataset, train_test_split
from sms_bayes_lab.dataset import LabeledText
from sms_bayes_lab.metrics import (
    Confusion,
    accuracy,
    confusion_binary,
    f1,
    precision,
    recall,
)
from sms_bayes_lab.model import MultinomialNaiveBayes
from sms_bayes_lab.plotting import HistSeries, histogram_svg
from sms_bayes_lab.plotting import LineSeries, lineplot_svg
from sms_bayes_lab.text import bag_of_words, tokenize
from sms_bayes_lab.utils.io import write_csv, write_json


def main() -> None:
    args = _parse_args()

    data_dir = Path(args.data_dir)
    raw_path = ensure_dataset(data_dir, url=args.dataset_url)
    rows = load_dataset(raw_path)

    data_summary = _summarize_dataset(rows)

    train_rows, test_rows = train_test_split(rows, test_ratio=args.test_ratio, seed=args.seed)

    y_true = [r.label for r in test_rows]

    # Model A (baseline): count features
    train_docs_count = [(r.label, _featurize(r.text, mode="count")) for r in train_rows]
    model_count = MultinomialNaiveBayes(alpha=args.alpha).fit(train_docs_count)
    y_pred_count = [model_count.predict(_featurize(r.text, mode="count")) for r in test_rows]
    y_score_count = [
        _positive_posterior(model_count, _featurize(r.text, mode="count"), positive=args.positive_label)
        for r in test_rows
    ]

    # Model B (variant): binary features
    train_docs_bin = [(r.label, _featurize(r.text, mode="binary")) for r in train_rows]
    model_bin = MultinomialNaiveBayes(alpha=args.alpha).fit(train_docs_bin)
    y_pred_bin = [model_bin.predict(_featurize(r.text, mode="binary")) for r in test_rows]
    y_score_bin = [
        _positive_posterior(model_bin, _featurize(r.text, mode="binary"), positive=args.positive_label)
        for r in test_rows
    ]

    # Extra experiment: sweep alpha on the same split/test set.
    alpha_grid = _parse_alpha_sweep(args.alpha_sweep)
    alpha_sweep = run_alpha_sweep(
        train_rows,
        test_rows,
        alphas=alpha_grid,
        positive_label=args.positive_label,
    )

    # Extra experiment: sweep vocabulary size (feature size).
    vocab_grid = _parse_vocab_sweep(args.vocab_sweep)
    vocab_sweep = run_vocab_sweep(
        train_rows,
        test_rows,
        vocab_sizes=vocab_grid,
        positive_label=args.positive_label,
        alpha=args.alpha,
    )

    conf = confusion_binary(y_true, y_pred_count, positive=args.positive_label)
    metrics = _metrics_dict(conf)

    conf_bin = confusion_binary(y_true, y_pred_bin, positive=args.positive_label)
    metrics_bin = _metrics_dict(conf_bin)

    # Bootstrap CI for accuracy and F1 (both are cheap and useful).
    (acc_ci, _acc_samples) = bootstrap_ci(
        y_true,
        y_pred_count,
        statistic=lambda yt, yp: accuracy(confusion_binary(yt, yp, positive=args.positive_label)),
        n_resamples=args.bootstrap,
        seed=args.seed,
    )
    (f1_ci, _f1_samples) = bootstrap_ci(
        y_true,
        y_pred_count,
        statistic=lambda yt, yp: f1(confusion_binary(yt, yp, positive=args.positive_label)),
        n_resamples=args.bootstrap,
        seed=args.seed + 1,
    )

    comparison: dict[str, Any] = {
        "count": {
            "metrics": metrics,
            "confusion": {"tp": conf.tp, "fp": conf.fp, "tn": conf.tn, "fn": conf.fn},
        },
        "binary": {
            "metrics": metrics_bin,
            "confusion": {
                "tp": conf_bin.tp,
                "fp": conf_bin.fp,
                "tn": conf_bin.tn,
                "fn": conf_bin.fn,
            },
        },
        "mcnemar": mcnemar_exact(y_true, y_pred_count, y_pred_bin),
        "permutation_f1": permutation_test_f1_paired(
            y_true,
            y_pred_count,
            y_pred_bin,
            positive_label=args.positive_label,
            n_permutations=args.permute,
            seed=args.seed + 2,
        ),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Simple descriptive figure: token length histogram (spam vs ham)
    fig_path = fig_dir / "token_length_hist.svg"
    fig_path.write_text(
        histogram_svg(
            [
                HistSeries(name="spam", values=data_summary["token_lengths"]["spam"]),
                HistSeries(name="ham", values=data_summary["token_lengths"]["ham"]),
            ],
            bins=args.hist_bins,
            title="Token length histogram (spam vs ham)",
            x_label="tokens per message",
            y_label="count",
        ),
        encoding="utf-8",
    )

    # Alpha sweep figure
    sweep_fig_path = fig_dir / "alpha_sweep_f1.svg"
    sweep_fig_path.write_text(
        lineplot_svg(
            [
                LineSeries(
                    name="count (F1)",
                    xs=alpha_sweep["alphas"],
                    ys=alpha_sweep["count"]["f1"],
                ),
                LineSeries(
                    name="binary (F1)",
                    xs=alpha_sweep["alphas"],
                    ys=alpha_sweep["binary"]["f1"],
                ),
            ],
            title="Alpha sweep on test set (F1)",
            x_label="alpha (Laplace smoothing)",
            y_label="F1",
            x_log10=True,
        ),
        encoding="utf-8",
    )

    # Vocabulary-size sweep figure
    vocab_fig_path = fig_dir / "vocab_sweep_f1.svg"
    vocab_fig_path.write_text(
        lineplot_svg(
            [
                LineSeries(
                    name="count (F1)",
                    xs=[float(v) for v in vocab_sweep["vocab_sizes"]],
                    ys=vocab_sweep["count"]["f1"],
                ),
                LineSeries(
                    name="binary (F1)",
                    xs=[float(v) for v in vocab_sweep["vocab_sizes"]],
                    ys=vocab_sweep["binary"]["f1"],
                ),
            ],
            title="Vocabulary size sweep on test set (F1)",
            x_label="max vocabulary size (top-K tokens)",
            y_label="F1",
            x_log10=True,
        ),
        encoding="utf-8",
    )

    vocab_acc_fig_path = fig_dir / "vocab_sweep_acc.svg"
    vocab_acc_fig_path.write_text(
        lineplot_svg(
            [
                LineSeries(
                    name="count (Accuracy)",
                    xs=[float(v) for v in vocab_sweep["vocab_sizes"]],
                    ys=vocab_sweep["count"]["accuracy"],
                ),
                LineSeries(
                    name="binary (Accuracy)",
                    xs=[float(v) for v in vocab_sweep["vocab_sizes"]],
                    ys=vocab_sweep["binary"]["accuracy"],
                ),
            ],
            title="Vocabulary size sweep on test set (Accuracy)",
            x_label="max vocabulary size (top-K tokens)",
            y_label="Accuracy",
            x_log10=True,
        ),
        encoding="utf-8",
    )

    # Decision-focused evaluation: precision–recall curve from posterior scores
    pr = {
        "positive_label": args.positive_label,
        "count": precision_recall_summary(y_true, y_score_count, positive=args.positive_label),
        "binary": precision_recall_summary(y_true, y_score_bin, positive=args.positive_label),
    }

    pr_fig_path = fig_dir / "pr_curve.svg"
    pr_fig_path.write_text(
        lineplot_svg(
            [
                LineSeries(
                    name="count",
                    xs=pr["count"]["recall"],
                    ys=pr["count"]["precision"],
                ),
                LineSeries(
                    name="binary",
                    xs=pr["binary"]["recall"],
                    ys=pr["binary"]["precision"],
                ),
            ],
            title="Precision–recall curve on test set",
            x_label="Recall",
            y_label="Precision",
            x_log10=False,
        ),
        encoding="utf-8",
    )

    f1_thr_fig_path = fig_dir / "f1_threshold.svg"
    f1_thr_fig_path.write_text(
        lineplot_svg(
            [
                LineSeries(
                    name="count",
                    xs=pr["count"]["threshold"],
                    ys=pr["count"]["f1"],
                ),
                LineSeries(
                    name="binary",
                    xs=pr["binary"]["threshold"],
                    ys=pr["binary"]["f1"],
                ),
            ],
            title="F1 vs threshold on test set",
            x_label="threshold t",
            y_label="F1",
            x_log10=False,
        ),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "project": "sms-bayes-lab",
        "dataset": {
            "page": DATASET_PAGE_URL,
            "zip": args.dataset_url,
            "raw_path": str(raw_path),
            "n_total": len(rows),
            "n_train": len(train_rows),
            "n_test": len(test_rows),
        },
        "data_summary": data_summary,
        "artifacts": {
            "tables_dir": str(out_dir),
            "fig_dir": str(fig_dir),
            "token_length_hist_svg": str(fig_path),
            "alpha_sweep_f1_svg": str(sweep_fig_path),
            "vocab_sweep_f1_svg": str(vocab_fig_path),
            "vocab_sweep_acc_svg": str(vocab_acc_fig_path),
            "pr_curve_svg": str(pr_fig_path),
            "f1_threshold_svg": str(f1_thr_fig_path),
        },
        "settings": {
            "seed": args.seed,
            "test_ratio": args.test_ratio,
            "alpha": args.alpha,
            "positive_label": args.positive_label,
            "bootstrap_B": args.bootstrap,
        },
        "confusion": {
            "tp": conf.tp,
            "fp": conf.fp,
            "tn": conf.tn,
            "fn": conf.fn,
        },
        "metrics": metrics,
        "ci_95": {
            "accuracy": {"lo": acc_ci[0], "hi": acc_ci[1]},
            "f1": {"lo": f1_ci[0], "hi": f1_ci[1]},
        },
        "comparison": comparison,
        "alpha_sweep": alpha_sweep,
        "vocab_sweep": vocab_sweep,
        "pr_curve": pr,
    }

    write_json(out_dir / "metrics.json", summary)
    write_json(out_dir / "confusion_matrix.json", summary["confusion"])
    write_json(out_dir / "data_summary.json", data_summary)
    write_json(out_dir / "model_comparison.json", comparison)
    write_json(out_dir / "permutation_test.json", comparison["permutation_f1"])
    write_json(out_dir / "alpha_sweep.json", alpha_sweep)
    write_json(out_dir / "vocab_sweep.json", vocab_sweep)
    write_json(out_dir / "pr_curve.json", pr)
    write_csv(
        out_dir / "label_counts.csv",
        [
            ["label", "count"],
            ["spam", data_summary["label_counts"]["spam"]],
            ["ham", data_summary["label_counts"]["ham"]],
        ],
    )
    write_csv(
        out_dir / "confusion_matrix.csv",
        [
            ["", "pred_spam", "pred_ham"],
            ["true_spam", conf.tp, conf.fn],
            ["true_ham", conf.fp, conf.tn],
        ],
    )

    write_csv(
        out_dir / "model_comparison.csv",
        [
            ["model", "accuracy", "precision", "recall", "f1"],
            [
                "count",
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
            ],
            [
                "binary",
                metrics_bin["accuracy"],
                metrics_bin["precision"],
                metrics_bin["recall"],
                metrics_bin["f1"],
            ],
        ],
    )

    # Alpha sweep CSV
    write_csv(
        out_dir / "alpha_sweep.csv",
        [
            ["alpha", "f1_count", "f1_binary", "acc_count", "acc_binary"],
            *[
                [
                    a,
                    alpha_sweep["count"]["f1"][i],
                    alpha_sweep["binary"]["f1"][i],
                    alpha_sweep["count"]["accuracy"][i],
                    alpha_sweep["binary"]["accuracy"][i],
                ]
                for i, a in enumerate(alpha_sweep["alphas"])
            ],
        ],
    )

    # Vocabulary sweep CSV
    write_csv(
        out_dir / "vocab_sweep.csv",
        [
            ["vocab_size", "f1_count", "f1_binary", "acc_count", "acc_binary"],
            *[
                [
                    v,
                    vocab_sweep["count"]["f1"][i],
                    vocab_sweep["binary"]["f1"][i],
                    vocab_sweep["count"]["accuracy"][i],
                    vocab_sweep["binary"]["accuracy"][i],
                ]
                for i, v in enumerate(vocab_sweep["vocab_sizes"])
            ],
        ],
    )

    # PR curve CSV (recall/precision points)
    write_csv(
        out_dir / "pr_curve.csv",
        [
            ["model", "threshold", "recall", "precision", "f1"],
            *[
                [
                    "count",
                    pr["count"]["threshold"][i],
                    pr["count"]["recall"][i],
                    pr["count"]["precision"][i],
                    pr["count"]["f1"][i],
                ]
                for i in range(len(pr["count"]["recall"]))
            ],
            *[
                [
                    "binary",
                    pr["binary"]["threshold"][i],
                    pr["binary"]["recall"][i],
                    pr["binary"]["precision"][i],
                    pr["binary"]["f1"][i],
                ]
                for i in range(len(pr["binary"]["recall"]))
            ],
        ],
    )

    _print_summary(summary)


def _metrics_dict(conf: Confusion) -> dict[str, float]:
    return {
        "accuracy": accuracy(conf),
        "precision": precision(conf),
        "recall": recall(conf),
        "f1": f1(conf),
    }


def _positive_posterior(model: MultinomialNaiveBayes, bow: Counter[str], *, positive: str) -> float:
    """Return P(Y=positive | x) using a numerically stable softmax over log scores."""
    log_scores = model.predict_log_proba(bow)
    if positive not in log_scores:
        raise ValueError(f"positive label {positive!r} not in model classes")

    m = max(log_scores.values())
    exps = {c: math.exp(s - m) for c, s in log_scores.items()}
    z = sum(exps.values())
    return exps[positive] / z if z else 0.0


def precision_recall_summary(
    y_true: list[str],
    scores: list[float],
    *,
    positive: str,
) -> dict[str, Any]:
    """Compute a PR curve, average precision, and best-F1 operating point.

    The curve is produced by sorting examples by score descending and taking
    the top-k items as predicted positives for k=0..n.
    """
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores must have same length")

    items = list(zip(y_true, scores, strict=False))
    items.sort(key=lambda t: t[1], reverse=True)

    n_pos = sum(1 for yt, _s in items if yt == positive)
    n = len(items)
    if n == 0:
        raise ValueError("empty inputs")

    tp = 0
    fp = 0
    precisions: list[float] = [1.0]
    recalls: list[float] = [0.0]
    thresholds: list[float] = [1.0]
    f1s: list[float] = [0.0]

    ap_sum = 0.0
    best = {
        "threshold": 1.0,
        "f1": 0.0,
        "precision": 1.0,
        "recall": 0.0,
    }

    for i, (yt, s) in enumerate(items, start=1):
        if yt == positive:
            tp += 1
            if n_pos > 0:
                ap_sum += tp / i
        else:
            fp += 1

        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / n_pos if n_pos else 0.0
        precisions.append(prec)
        recalls.append(rec)
        thresholds.append(float(s))

        fn = n_pos - tp
        denom = 2 * tp + fp + fn
        f1_k = (2 * tp) / denom if denom else 0.0
        f1s.append(float(f1_k))

        if f1_k > best["f1"]:
            best = {
                "threshold": float(s),
                "f1": float(f1_k),
                "precision": float(prec),
                "recall": float(rec),
            }

    ap = ap_sum / n_pos if n_pos else 0.0

    # For plotting, show threshold in increasing order.
    thresholds_r = list(reversed(thresholds))
    recalls_r = list(reversed(recalls))
    precisions_r = list(reversed(precisions))
    f1s_r = list(reversed(f1s))

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n - n_pos,
        "average_precision": float(ap),
        "best_by_f1": best,
        "threshold": [float(t) for t in thresholds_r],
        "recall": [float(x) for x in recalls_r],
        "precision": [float(y) for y in precisions_r],
        "f1": [float(v) for v in f1s_r],
    }


def _print_summary(summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    ci = summary["ci_95"]
    c = summary["confusion"]
    ds = summary["dataset"]

    print("sms-bayes-lab")
    print(f"dataset: n_total={ds['n_total']} n_train={ds['n_train']} n_test={ds['n_test']}")
    print(f"confusion: TP={c['tp']} FP={c['fp']} TN={c['tn']} FN={c['fn']}")
    print(
        "metrics: "
        f"acc={m['accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} f1={m['f1']:.4f}"
    )
    print(
        "95% CI (bootstrap): "
        f"acc=[{ci['accuracy']['lo']:.4f}, {ci['accuracy']['hi']:.4f}] "
        f"f1=[{ci['f1']['lo']:.4f}, {ci['f1']['hi']:.4f}]"
    )

    comp = summary.get("comparison")
    if isinstance(comp, dict) and "mcnemar" in comp:
        comp_t = cast(dict[str, Any], comp)
        mc = cast(dict[str, Any], comp_t["mcnemar"])
        print(
            "mcnemar(count vs binary): "
            f"b={mc['b']} c={mc['c']} n={mc['n']} p_value={mc['p_value']:.4g}"
        )

    if isinstance(comp, dict) and "permutation_f1" in comp:
        comp_t = cast(dict[str, Any], comp)
        pt = cast(dict[str, Any], comp_t["permutation_f1"])
        print(
            "permtest_f1(count-binary): "
            f"delta={pt['delta_obs']:.4g} p_value={pt['p_value']:.4g} B={pt['n_permutations']}"
        )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="sms-bayes-lab: Naive Bayes SMS spam classification")
    p.add_argument("--data-dir", default="data", help="Directory to store dataset cache")
    p.add_argument(
        "--dataset-url",
        default=DATASET_ZIP_URL,
        help="Zip URL for SMS Spam Collection (default: UCI legacy link)",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    p.add_argument("--test-ratio", type=float, default=0.2, help="Test split ratio")
    p.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing alpha")
    p.add_argument(
        "--alpha-sweep",
        default="0.1,0.2,0.5,1,2,5,10",
        help="Comma-separated alpha values for an extra sweep experiment (log-scale figure)",
    )
    p.add_argument(
        "--vocab-sweep",
        default="200,500,1000,2000,5000,10000",
        help="Comma-separated max vocabulary sizes (top-K tokens) for a feature-size sweep experiment",
    )
    p.add_argument("--positive-label", default="spam", help="Positive class label")
    p.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Bootstrap resamples B for CI",
    )
    p.add_argument(
        "--permute",
        type=int,
        default=5000,
        help="Number of paired permutations for F1 difference test (count vs binary)",
    )
    p.add_argument(
        "--out-dir",
        default="writing/tables",
        help="Directory to write output tables (metrics.json, confusion_matrix.csv)",
    )
    p.add_argument(
        "--fig-dir",
        default="writing/figures",
        help="Directory to write output figures (SVG)",
    )
    p.add_argument(
        "--hist-bins",
        type=int,
        default=20,
        help="Number of bins for token length histogram",
    )
    return p.parse_args()


def _summarize_dataset(rows: list[LabeledText]) -> dict[str, Any]:
    label_counts: dict[str, int] = {"spam": 0, "ham": 0}
    char_lens: dict[str, list[int]] = {"spam": [], "ham": []}
    token_lens: dict[str, list[int]] = {"spam": [], "ham": []}

    for r in rows:
        label_counts[r.label] = label_counts.get(r.label, 0) + 1
        char_lens[r.label].append(len(r.text))
        token_lens[r.label].append(len(tokenize(r.text)))

    def pct(xs: list[int], p: float) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        pos = p * (len(ys) - 1)
        i = int(pos)
        frac = pos - i
        if i + 1 < len(ys):
            return ys[i] * (1 - frac) + ys[i + 1] * frac
        return float(ys[i])

    def stats(xs: list[int]) -> dict[str, float]:
        if not xs:
            return {"mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}
        return {
            "mean": float(statistics.mean(xs)),
            "median": float(statistics.median(xs)),
            "p25": pct(xs, 0.25),
            "p75": pct(xs, 0.75),
        }

    all_char = char_lens["spam"] + char_lens["ham"]
    all_tok = token_lens["spam"] + token_lens["ham"]

    return {
        "label_counts": label_counts,
        # Raw lengths kept to enable simple figures without re-tokenizing.
        "token_lengths": token_lens,
        "length_chars": {
            "spam": stats(char_lens["spam"]),
            "ham": stats(char_lens["ham"]),
            "all": stats(all_char),
        },
        "length_tokens": {
            "spam": stats(token_lens["spam"]),
            "ham": stats(token_lens["ham"]),
            "all": stats(all_tok),
        },
    }


def _featurize(text: str, *, mode: str) -> Counter[str]:
    bow = bag_of_words(tokenize(text))
    if mode == "count":
        return bow
    if mode == "binary":
        return Counter(dict.fromkeys(bow.keys(), 1))
    raise ValueError(f"Unknown feature mode: {mode}")


def _parse_alpha_sweep(s: str) -> list[float]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    alphas: list[float] = []
    for p in parts:
        try:
            a = float(p)
        except ValueError as e:
            raise ValueError(f"Invalid alpha in --alpha-sweep: {p!r}") from e
        if a <= 0:
            raise ValueError("alpha values must be > 0")
        alphas.append(a)
    if not alphas:
        raise ValueError("--alpha-sweep must contain at least one value")
    # Ensure deterministic ordering
    return alphas


def _parse_vocab_sweep(s: str) -> list[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    sizes: list[int] = []
    for p in parts:
        try:
            k = int(p)
        except ValueError as e:
            raise ValueError(f"Invalid integer in --vocab-sweep: {p!r}") from e
        if k <= 0:
            raise ValueError("vocab sizes must be positive")
        sizes.append(k)
    if not sizes:
        raise ValueError("--vocab-sweep must contain at least one value")
    # keep deterministic ordering but allow user-specified order
    return sizes


def run_vocab_sweep(
    train_rows: list[LabeledText],
    test_rows: list[LabeledText],
    *,
    vocab_sizes: list[int],
    positive_label: str,
    alpha: float,
) -> dict[str, Any]:
    y_true = [r.label for r in test_rows]

    # Pre-tokenize once to keep sweep fast.
    train_bow = [(r.label, bag_of_words(tokenize(r.text))) for r in train_rows]
    test_bow = [(r.label, bag_of_words(tokenize(r.text))) for r in test_rows]

    # Training vocabulary ranked by frequency; break ties lexicographically for determinism.
    total = Counter[str]()
    for _lbl, bow in train_bow:
        total.update(bow)
    ranked = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))
    tokens = [t for t, _c in ranked]
    max_vocab = max(1, len(tokens))

    # Clip to feasible range and de-duplicate while preserving order.
    seen: set[int] = set()
    ks: list[int] = []
    for k in vocab_sizes:
        kk = min(k, max_vocab)
        if kk not in seen:
            seen.add(kk)
            ks.append(kk)

    def restrict_count(bow: Counter[str], vocab: set[str]) -> Counter[str]:
        return Counter({t: c for t, c in bow.items() if t in vocab})

    def restrict_binary(bow: Counter[str], vocab: set[str]) -> Counter[str]:
        return Counter({t: 1 for t in bow.keys() if t in vocab})

    f1_count: list[float] = []
    f1_bin: list[float] = []
    acc_count: list[float] = []
    acc_bin: list[float] = []

    for k in ks:
        vocab = set(tokens[:k])
        train_count = [(lbl, restrict_count(bow, vocab)) for lbl, bow in train_bow]
        train_bin = [(lbl, restrict_binary(bow, vocab)) for lbl, bow in train_bow]

        m_count = MultinomialNaiveBayes(alpha=alpha).fit(train_count)
        pred_count = [m_count.predict(restrict_count(bow, vocab)) for _lbl, bow in test_bow]
        c_count = confusion_binary(y_true, pred_count, positive=positive_label)
        f1_count.append(f1(c_count))
        acc_count.append(accuracy(c_count))

        m_bin = MultinomialNaiveBayes(alpha=alpha).fit(train_bin)
        pred_bin = [m_bin.predict(restrict_binary(bow, vocab)) for _lbl, bow in test_bow]
        c_bin = confusion_binary(y_true, pred_bin, positive=positive_label)
        f1_bin.append(f1(c_bin))
        acc_bin.append(accuracy(c_bin))

    def best_idx(vals: list[float]) -> int:
        return max(range(len(vals)), key=lambda i: vals[i])

    i_best = best_idx(f1_count)
    return {
        "vocab_sizes": ks,
        "count": {"f1": f1_count, "accuracy": acc_count},
        "binary": {"f1": f1_bin, "accuracy": acc_bin},
        "best_by_f1": {
            "vocab_size": ks[i_best],
            "f1": f1_count[i_best],
            "accuracy": acc_count[i_best],
        },
    }


def run_alpha_sweep(
    train_rows: list[LabeledText],
    test_rows: list[LabeledText],
    *,
    alphas: list[float],
    positive_label: str,
) -> dict[str, Any]:
    y_true = [r.label for r in test_rows]

    # Pre-featurize once per mode to keep the sweep fast.
    train_count = [(r.label, _featurize(r.text, mode="count")) for r in train_rows]
    train_bin = [(r.label, _featurize(r.text, mode="binary")) for r in train_rows]
    test_x_count = [_featurize(r.text, mode="count") for r in test_rows]
    test_x_bin = [_featurize(r.text, mode="binary") for r in test_rows]

    f1_count: list[float] = []
    f1_bin: list[float] = []
    acc_count: list[float] = []
    acc_bin: list[float] = []

    for a in alphas:
        m_count = MultinomialNaiveBayes(alpha=a).fit(train_count)
        pred_count = [m_count.predict(x) for x in test_x_count]
        c_count = confusion_binary(y_true, pred_count, positive=positive_label)
        f1_count.append(f1(c_count))
        acc_count.append(accuracy(c_count))

        m_bin = MultinomialNaiveBayes(alpha=a).fit(train_bin)
        pred_bin = [m_bin.predict(x) for x in test_x_bin]
        c_bin = confusion_binary(y_true, pred_bin, positive=positive_label)
        f1_bin.append(f1(c_bin))
        acc_bin.append(accuracy(c_bin))

    def best_idx(vals: list[float]) -> int:
        return max(range(len(vals)), key=lambda i: vals[i])

    i_best = best_idx(f1_count)
    return {
        "alphas": alphas,
        "count": {"f1": f1_count, "accuracy": acc_count},
        "binary": {"f1": f1_bin, "accuracy": acc_bin},
        "best_by_f1": {"alpha": alphas[i_best], "f1": f1_count[i_best], "accuracy": acc_count[i_best]},
    }


def mcnemar_exact(
    y_true: list[str],
    y_pred_a: list[str],
    y_pred_b: list[str],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired correctness.

    b: A correct, B wrong
    c: A wrong, B correct
    Under H0, b ~ Binomial(n=b+c, p=0.5).
    """
    if not (len(y_true) == len(y_pred_a) == len(y_pred_b)):
        raise ValueError("Inputs must have the same length")

    b = c = 0
    for yt, ya, yb in zip(y_true, y_pred_a, y_pred_b, strict=False):
        a_ok = (ya == yt)
        b_ok = (yb == yt)
        if a_ok and not b_ok:
            b += 1
        elif (not a_ok) and b_ok:
            c += 1

    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": n, "p_value": 1.0}

    k = min(b, c)
    p_le_k = _binom_cdf(k, n, 0.5)
    p_value = min(1.0, 2.0 * p_le_k)
    return {"b": b, "c": c, "n": n, "p_value": p_value}


def permutation_test_f1_paired(
    y_true: list[str],
    y_pred_a: list[str],
    y_pred_b: list[str],
    *,
    positive_label: str,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Paired permutation test for the difference in F1.

    Null hypothesis: predictions from model A and B are exchangeable per example.
    Permutation scheme: for each test example, swap (A_i, B_i) with probability 0.5.
    Test statistic: delta = F1(A) - F1(B). Two-sided p-value.
    """
    if not (len(y_true) == len(y_pred_a) == len(y_pred_b)):
        raise ValueError("Inputs must have the same length")
    if n_permutations <= 0:
        raise ValueError("n_permutations must be > 0")

    conf_a = confusion_binary(y_true, y_pred_a, positive=positive_label)
    conf_b = confusion_binary(y_true, y_pred_b, positive=positive_label)
    f1_a = f1(conf_a)
    f1_b = f1(conf_b)
    delta_obs = f1_a - f1_b

    rng = random.Random(seed)
    extreme = 0

    for _ in range(n_permutations):
        # Swap per-example predictions with probability 0.5.
        swap_bits = [rng.getrandbits(1) for _ in range(len(y_true))]
        a_perm = [yb if s else ya for s, ya, yb in zip(swap_bits, y_pred_a, y_pred_b, strict=False)]
        b_perm = [ya if s else yb for s, ya, yb in zip(swap_bits, y_pred_a, y_pred_b, strict=False)]

        f1_ap = f1(confusion_binary(y_true, a_perm, positive=positive_label))
        f1_bp = f1(confusion_binary(y_true, b_perm, positive=positive_label))
        delta_perm = f1_ap - f1_bp

        if abs(delta_perm) >= abs(delta_obs):
            extreme += 1

    # +1 correction avoids p=0 when delta_obs is outside all permutations.
    p_value = (extreme + 1) / (n_permutations + 1)

    return {
        "statistic": "delta_f1",
        "two_sided": True,
        "f1_a": f1_a,
        "f1_b": f1_b,
        "delta_obs": delta_obs,
        "n_permutations": n_permutations,
        "extreme": extreme,
        "p_value": p_value,
        "seed": seed,
    }


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(_binom_pmf(i, n, p) for i in range(0, k + 1))


def _binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * (p**k) * ((1 - p) ** (n - k))


if __name__ == "__main__":
    main()
