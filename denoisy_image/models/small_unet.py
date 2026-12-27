"""Small U-Net model implementation with 8 encoder layers."""

from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Encoder for the small U-Net model."""

    def __init__(self):
        super(Encoder, self).__init__()
        # Define all encoder components
        self.enc_conv1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2, 2)
        self.res_enc1 = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(16)
        )
        self.enc_conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2, 2)
        self.res_enc2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32)
        )
        self.enc_conv3 = nn.Sequential(
            nn.Conv2d(32, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(2, 2)
        self.res_enc3 = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(48)
        )
        self.enc_conv4 = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool4 = nn.MaxPool2d(2, 2)
        self.res_enc4 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64)
        )
        self.enc_conv5 = nn.Sequential(
            nn.Conv2d(64, 80, 3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True),
            nn.Conv2d(80, 80, 3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True)
        )
        self.pool5 = nn.MaxPool2d(2, 2)
        self.res_enc5 = nn.Sequential(
            nn.Conv2d(80, 80, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(80),
            nn.Conv2d(80, 80, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(80)
        )
        self.enc_conv6 = nn.Sequential(
            nn.Conv2d(80, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.pool6 = nn.MaxPool2d(2, 2)
        self.res_enc6 = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(96),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(96)
        )
        self.enc_conv7 = nn.Sequential(
            nn.Conv2d(96, 112, 3, padding=1),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True),
            nn.Conv2d(112, 112, 3, padding=1),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True)
        )
        self.pool7 = nn.MaxPool2d(2, 2)
        self.res_enc7 = nn.Sequential(
            nn.Conv2d(112, 112, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(112),
            nn.Conv2d(112, 112, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(112)
        )
        self.enc_conv8 = nn.Sequential(
            nn.Conv2d(112, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Implement the forward pass for the encoder
        x1 = self.enc_conv1(x)
        x2 = self.pool1(x1)
        x2 = x2 + self.res_enc1(x2)
        x3 = self.enc_conv2(x2)
        x4 = self.pool2(x3)
        x4 = x4 + self.res_enc2(x4)
        x5 = self.enc_conv3(x4)
        x6 = self.pool3(x5)
        x6 = x6 + self.res_enc3(x6)
        x7 = self.enc_conv4(x6)
        x8 = self.pool4(x7)
        x8 = x8 + self.res_enc4(x8)
        x9 = self.enc_conv5(x8)
        x10 = self.pool5(x9)
        x10 = x10 + self.res_enc5(x10)
        x11 = self.enc_conv6(x10)
        x12 = self.pool6(x11)
        x12 = x12 + self.res_enc6(x12)
        x13 = self.enc_conv7(x12)
        x14 = self.pool7(x13)
        x15 = self.enc_conv8(x14)

        # Return the outputs of all encoder stages
        return x1, x3, x5, x7, x9, x11, x13, x15


class Mid(nn.Module):
    """Mid section of the U-Net."""

    def __init__(self):
        super(Mid, self).__init__()
        self.mid_conv = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.mid_conv(x)


class Decoder(nn.Module):
    """Decoder for the U-Net."""

    def __init__(self):
        super(Decoder, self).__init__()
        # Decoder layers
        self.up7 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv7 = nn.Sequential(
            nn.Conv2d(240, 112, 3, padding=1),
            nn.BatchNorm2d(112),
            nn.ReLU(inplace=True)
        )
        self.up6 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv6 = nn.Sequential(
            nn.Conv2d(208, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv5 = nn.Sequential(
            nn.Conv2d(176, 80, 3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(inplace=True)
        )
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv4 = nn.Sequential(
            nn.Conv2d(144, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv3 = nn.Sequential(
            nn.Conv2d(112, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv2 = nn.Sequential(
            nn.Conv2d(80, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv1 = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.final_conv = nn.Sequential(
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid()
        )

    def forward(self, x15, x13, x11, x9, x7, x5, x3, x1):
        # Decoder forward pass
        x = self.up7(x15)
        x = torch.cat([x, x13], dim=1)
        x = self.dec_conv7(x)

        x = self.up6(x)
        x = torch.cat([x, x11], dim=1)
        x = self.dec_conv6(x)

        x = self.up5(x)
        x = torch.cat([x, x9], dim=1)
        x = self.dec_conv5(x)

        x = self.up4(x)
        x = torch.cat([x, x7], dim=1)
        x = self.dec_conv4(x)

        x = self.up3(x)
        x = torch.cat([x, x5], dim=1)
        x = self.dec_conv3(x)

        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.dec_conv2(x)

        x = self.up1(x)
        x = torch.cat([x, x1], dim=1)
        x = self.dec_conv1(x)

        x = self.final_conv(x)
        return x


class SmallUNet(nn.Module):
    """Small U-Net model with 8 encoder layers."""

    def __init__(self):
        super(SmallUNet, self).__init__()
        self.encoder = Encoder()
        self.mid = Mid()
        self.decoder = Decoder()

    def forward(self, x):
        # Use the encoder
        x1, x3, x5, x7, x9, x11, x13, x15 = self.encoder(x)

        # Use the mid
        x15 = self.mid(x15)

        # Use the decoder
        x = self.decoder(x15, x13, x11, x9, x7, x5, x3, x1)

        return x