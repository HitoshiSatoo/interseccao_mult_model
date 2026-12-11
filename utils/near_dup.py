"""Busca de quase-duplicatas: rede generica (candidatos) + SIFT geometrico (confirmacao)."""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models


def count_inliers(a, b, ratio, reproj):
    """Nivel 0: pontos de `a` que se encaixam em `b` por rotacao + escala + translacao."""
    (pts_a, desc_a), (pts_b, desc_b) = a, b
    if len(pts_a) < 3 or len(pts_b) < 3:
        return 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 3:
        return 0
    src = np.float32([pts_a[m.queryIdx] for m in good])
    dst = np.float32([pts_b[m.trainIdx] for m in good])
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=reproj)
    return 0 if mask is None else int(mask.sum())


def sift_features(path, side, n_features):
    """Nivel 1: (original, espelhada), cada uma com (pontos, descritores)."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    gray = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=n_features)
    out = []
    for view in (gray, cv2.flip(gray, 1)):
        kps, desc = sift.detectAndCompute(view, None)
        pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
        out.append((pts, desc))
    return tuple(out)


@torch.no_grad()
def embed(images, mean, std, batch_size, device, pretrained):
    """Nivel 1: ResNet50 ImageNet, media sobre os 4 espelhamentos, normalizada."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    net.fc = nn.Identity()
    net.eval().to(device)
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    chunks = []
    for start in range(0, len(images), batch_size):
        x = torch.from_numpy(images[start:start + batch_size].copy()).to(device)
        x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
        feats = sum(net(torch.flip(x, dims) if dims else x) for dims in ([], [2], [3], [2, 3]))
        chunks.append(nn.functional.normalize(feats, dim=1).cpu())
    return torch.cat(chunks)
