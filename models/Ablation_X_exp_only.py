import torch
import torch.nn as nn
from layers.RevIN import RevIN


class Model(nn.Module):
    """X_exp-only: Retain only the base value representation."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin

        self.revin_layer = RevIN(self.enc_in, affine=True)

        # Base value representation
        self.base_encoder = nn.Sequential(
            nn.Linear(self.seq_len, self.d_model),
        )

        # Forecasting head
        self.predictor = nn.Sequential(
            nn.Linear(self.d_model, self.pred_len)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        if self.use_revin:
            x = self.revin_layer(x, mode="norm")

        x = x.permute(0, 2, 1)              # [B, C, T]

        x_exp = self.base_encoder(x)        # [B, C, d_model]

        y_out = self.predictor(x_exp)       # [B, C, pred_len]
        output = y_out.permute(0, 2, 1)     # [B, pred_len, C]

        if self.use_revin:
            output = self.revin_layer(output, mode="denorm")

        return output
