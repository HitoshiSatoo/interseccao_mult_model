"""Nivel 0 (puro): sobreposicao de mascaras a partir da contagem de codigos por pixel."""
import numpy as np


def code_counts(maps, tau):
    """maps (n, H, W) em [0, 1] -> contagem de pixels por codigo de n+1 bits.

    bit i: mapa i > tau; bit n: media dos n mapas > tau.
    """
    code = np.zeros(maps.shape[1:], np.int64)
    for i, one in enumerate(maps):
        code |= (one > tau).astype(np.int64) << i
    code |= (maps.mean(axis=0) > tau).astype(np.int64) << len(maps)
    return np.bincount(code.ravel(), minlength=2 ** (len(maps) + 1))


def inter_union(counts, bits):
    """counts (..., 2^m), bits = tupla de posicoes -> (pixels na intersecao, pixels na uniao)."""
    codes = np.arange(counts.shape[-1])
    mask = sum(1 << b for b in bits)
    inter = counts[..., (codes & mask) == mask].sum(axis=-1)
    union = counts[..., (codes & mask) != 0].sum(axis=-1)
    return inter, union


def ratio(num, den):
    """Divisao elemento a elemento; indefinida (NaN) quando o denominador e zero."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def mean_ci(values, group_index, weights, alpha):
    """Media por imagem com IC por bootstrap de grupos; ignora NaN.

    values (N,), group_index (N,) em 0..G-1, weights (B, G). Retorna (media, inferior, superior).
    """
    valid = ~np.isnan(values)
    if not valid.any():
        return (np.nan, np.nan, np.nan)
    n_groups = weights.shape[1]
    sums = np.bincount(group_index[valid], weights=values[valid], minlength=n_groups)
    sizes = np.bincount(group_index[valid], minlength=n_groups)
    boot = ratio(weights @ sums, weights @ sizes)
    low, high = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2])
    return (float(values[valid].mean()), float(low), float(high))
