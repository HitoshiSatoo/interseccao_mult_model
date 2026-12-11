"""Nivel 0 (puro): escolha das imagens e sobreposicoes das figuras Grad-CAM."""
import cv2
import numpy as np


def median_image(per_image, label):
    """Imagem de area comum mediana da classe, entre as que as quatro redes acertam.

    Ordena por (area comum, nome) e pega a posicao central (a de baixo, se o total for par).
    """
    keep = per_image[(per_image["label"] == label) & per_image["all_correct"]]
    ordered = keep.sort_values(["inter_area", "stem"])
    return ordered.iloc[(len(ordered) - 1) // 2]


def heat_overlay(image, heat, image_weight):
    """image uint8 RGB, heat em [0, 1] -> uint8 RGB (como show_cam_on_image)."""
    color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1]
    mix = (1 - image_weight) * np.float32(color) / 255 + image_weight * np.float32(image) / 255
    return np.uint8(255 * mix / mix.max())


def region_overlay(image, mask, image_weight):
    """Pinta de vermelho e contorna os pixels da regiao comum."""
    out = np.array(image, dtype=np.uint8)
    red = np.array([255, 0, 0], dtype=np.float32)
    out[mask] = np.uint8(image_weight * out[mask] + (1 - image_weight) * red)
    contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(out, contours, -1, (180, 0, 0), 1)
