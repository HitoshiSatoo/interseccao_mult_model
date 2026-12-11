"""Ocultacao de regioes: mascaras de controle, aplicacao na imagem e probabilidades."""
import numpy as np
import torch


def random_shifts(mask, n, rng):
    """Nivel 0: n copias da mascara (H, W) deslocadas circularmente ao acaso -> (n, H, W).

    Mesmo formato e mesma area da regiao original, em outra posicao.
    """
    height, width = mask.shape
    return np.stack([np.roll(mask, (int(rng.integers(height)), int(rng.integers(width))), axis=(0, 1))
                     for _ in range(n)])


def occlude(x, masks):
    """Nivel 0: x (B, 3, H, W) normalizada, masks (B, H, W) bool.

    Zero na imagem normalizada equivale a pintar com a cor media usada no treino.
    """
    return x.masked_fill(masks.unsqueeze(1), 0.0)


@torch.no_grad()
def probabilities(net, x):
    """Nivel 1: softmax (B, classes) em float64 na CPU. `net` deve estar em eval()."""
    return net(x).float().softmax(dim=1).double().cpu().numpy()
