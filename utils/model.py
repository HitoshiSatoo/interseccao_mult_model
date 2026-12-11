"""Nivel 1: as quatro redes e o LightningModule (pesos pre-treinados no ImageNet)."""
import pytorch_lightning as pl
import torch
from torch import nn
from torchvision import models

BUILDERS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "vgg16": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def build_network(name, num_classes, pretrained):
    """Retorna a rede com a ultima camada trocada para `num_classes`."""
    builder, weights = BUILDERS[name]
    net = builder(weights=weights if pretrained else None)
    if name == "resnet18":
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name == "densenet121":
        net.classifier = nn.Linear(net.classifier.in_features, num_classes)
    else:  # vgg16 e efficientnet_b0: ultima posicao do Sequential
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_classes)
    return net


class CancerClassifier(pl.LightningModule):
    def __init__(self, model_name, num_classes, lr, pretrained):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_network(model_name, num_classes, pretrained)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def _step(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log_dict(
            {f"{stage}_loss": loss, f"{stage}_acc": acc},
            on_step=False, on_epoch=True, prog_bar=True, batch_size=len(y),
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def predict_step(self, batch, batch_idx):
        x, y = batch
        return torch.softmax(self(x), dim=1).cpu(), y.cpu()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
