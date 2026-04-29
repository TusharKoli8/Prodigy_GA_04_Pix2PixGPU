import torch
import torch.nn as nn

class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=True, use_bn=True,
                 dropout=False, act="leaky"):
        super().__init__()
        layers = []
        if down:
            layers.append(nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False))
        else:
            layers.append(nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        if dropout:
            layers.append(nn.Dropout(0.5))
        layers.append(nn.LeakyReLU(0.2) if act == "leaky" else nn.ReLU())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Generator(nn.Module):
    def __init__(self, in_channels=3, features=64):
        super().__init__()
        # ── Encoder (downsampling) ──────────────────
        self.e1 = UNetBlock(in_channels, features,   down=True, use_bn=False)
        self.e2 = UNetBlock(features,    features*2, down=True)
        self.e3 = UNetBlock(features*2,  features*4, down=True)
        self.e4 = UNetBlock(features*4,  features*8, down=True)
        self.e5 = UNetBlock(features*8,  features*8, down=True)
        self.e6 = UNetBlock(features*8,  features*8, down=True)
        self.e7 = UNetBlock(features*8,  features*8, down=True)
        # ── Bottleneck ──────────────────────────────
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 4, 2, 1),
            nn.ReLU()
        )
        # ── Decoder (upsampling + skip connections) ─
        self.d1 = UNetBlock(features*8,   features*8, down=False, dropout=True, act="relu")
        self.d2 = UNetBlock(features*8*2, features*8, down=False, dropout=True, act="relu")
        self.d3 = UNetBlock(features*8*2, features*8, down=False, dropout=True, act="relu")
        self.d4 = UNetBlock(features*8*2, features*8, down=False, act="relu")
        self.d5 = UNetBlock(features*8*2, features*4, down=False, act="relu")
        self.d6 = UNetBlock(features*4*2, features*2, down=False, act="relu")
        self.d7 = UNetBlock(features*2*2, features,   down=False, act="relu")
        self.output = nn.Sequential(
            nn.ConvTranspose2d(features*2, 3, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        e7 = self.e7(e6)
        b  = self.bottleneck(e7)
        d1 = self.d1(b)
        d2 = self.d2(torch.cat([d1, e7], dim=1))
        d3 = self.d3(torch.cat([d2, e6], dim=1))
        d4 = self.d4(torch.cat([d3, e5], dim=1))
        d5 = self.d5(torch.cat([d4, e4], dim=1))
        d6 = self.d6(torch.cat([d5, e3], dim=1))
        d7 = self.d7(torch.cat([d6, e2], dim=1))
        return self.output(torch.cat([d7, e1], dim=1))