from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int


def confusion_binary(y_true: list[str], y_pred: list[str], *, positive: str) -> Confusion:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")

    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred, strict=False):
        if yt == positive and yp == positive:
            tp += 1
        elif yt != positive and yp == positive:
            fp += 1
        elif yt != positive and yp != positive:
            tn += 1
        else:
            fn += 1
    return Confusion(tp=tp, fp=fp, tn=tn, fn=fn)


def accuracy(conf: Confusion) -> float:
    total = conf.tp + conf.fp + conf.tn + conf.fn
    return (conf.tp + conf.tn) / total if total else 0.0


def precision(conf: Confusion) -> float:
    denom = conf.tp + conf.fp
    return conf.tp / denom if denom else 0.0


def recall(conf: Confusion) -> float:
    denom = conf.tp + conf.fn
    return conf.tp / denom if denom else 0.0


def f1(conf: Confusion) -> float:
    p = precision(conf)
    r = recall(conf)
    denom = p + r
    return 2.0 * p * r / denom if denom else 0.0
