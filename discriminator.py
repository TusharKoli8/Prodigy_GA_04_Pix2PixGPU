import torch
import torch.nn as nn

class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 4, stride, 1,
                      bias=False, padding_mode="reflect"),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2),
        )
    def forward(self, x):
        return self.block(x)


class Discriminator(nn.Module):
    def __init__(self, in_channels=3, features=[64, 128, 256, 512]):
        super().__init__()
        layers = [nn.Sequential(
            nn.Conv2d(in_channels*2, features[0], 4, 2, 1,
                      padding_mode="reflect"),
            nn.LeakyReLU(0.2)
        )]
        in_ch = features[0]
        for f in features[1:]:
            stride = 1 if f == features[-1] else 2
            layers.append(CNNBlock(in_ch, f, stride=stride))
            in_ch = f
        layers.append(
            nn.Conv2d(in_ch, 1, 4, 1, 1, padding_mode="reflect")
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.model(torch.cat([x, y], dim=1))