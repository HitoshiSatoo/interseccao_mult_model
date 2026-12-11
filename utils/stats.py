"""Nivel 0 (puro): bootstrap por grupo (variantes da mesma foto ficam juntas)."""
import numpy as np


def group_confusions(preds, classes, groups):
    """Matriz de confusao de cada grupo: (n_grupos, n_classes, n_classes)."""
    index = {name: i for i, name in enumerate(classes)}
    position = {g: i for i, g in enumerate(groups)}
    out = np.zeros((len(groups), len(classes), len(classes)))
    np.add.at(
        out,
        (preds["group_id"].map(position).to_numpy(),
         preds["label"].map(index).to_numpy(),
         preds["pred"].map(index).to_numpy()),
        1,
    )
    return out


def group_weights(group_labels, n_boot, seed):
    """Quantas vezes cada grupo entra em cada reamostragem, estratificado por classe."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(group_labels)
    weights = np.zeros((n_boot, len(labels)))
    for name in np.unique(labels):
        idx = np.flatnonzero(labels == name)
        weights[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return weights


def accuracy_and_macro_f1(confusions):
    """Recebe (..., c, c) e retorna (acuracia, F1 macro)."""
    diag = np.diagonal(confusions, axis1=-2, axis2=-1)
    total = confusions.sum(axis=(-2, -1))
    denom = confusions.sum(axis=-1) + confusions.sum(axis=-2)
    f1 = np.divide(2 * diag, denom, out=np.zeros_like(diag), where=denom > 0)
    return diag.sum(axis=-1) / total, f1.mean(axis=-1)
