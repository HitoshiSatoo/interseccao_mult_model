"""Grad-CAM em lote. Guarda o mapa na resolucao nativa (7x7) e reconstroi o 224x224."""
import cv2
import numpy as np
import torch


def minmax(image):
    """Nivel 0: normaliza para [0, 1] (mapa constante vira zero)."""
    image = image - image.min()
    return image / (1e-7 + image.max())


def full_map(raw, size):
    """Nivel 0: mapa nativo (h, w) -> (size, size), igual ao pytorch-grad-cam.

    normaliza -> amplia (bilinear) -> normaliza de novo.
    """
    small = np.float32(minmax(np.maximum(raw, 0)))
    return minmax(np.maximum(cv2.resize(small, (size, size)), 0))


def gradcam_batch(net, layer_name, x):
    """Nivel 1: retorna (mapas nativos (B, h, w), probabilidades (B, classes)).

    Cada imagem usa a classe prevista pela propria rede. `net` deve estar em eval().
    """
    stored = {}

    def hook(module, inputs, output):
        stored["activation"] = output
        return output.clone()  # protege de ReLU in-place depois da camada (DenseNet)

    handle = net.get_submodule(layer_name).register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = net(x.requires_grad_(True))
            score = logits.gather(1, logits.argmax(dim=1, keepdim=True)).sum()
            grads = torch.autograd.grad(score, stored["activation"])[0]
    finally:
        handle.remove()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cams = torch.relu((weights * stored["activation"]).sum(dim=1))
    return cams.detach().float().cpu().numpy(), logits.softmax(dim=1).detach().float().cpu().numpy()
