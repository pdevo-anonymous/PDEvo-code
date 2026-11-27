import torch
import torch.nn as nn
from layers.RevIN import RevIN


class Model(nn.Module):
    """No DSRL: Remove the entire DSRL module and use direct linear forecasting."""

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.use_revin = configs.use_revin

        self.revin_layer = RevIN(self.enc_in, affine=True)
        self.predictor = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        if self.use_revin:
            x = self.revin_layer(x, mode="norm")

        x = x.permute(0, 2, 1)                 # [B, C, T]
        output = self.predictor(x)             # [B, C, pred_len]
        output = output.permute(0, 2, 1)       # [B, pred_len, C]

        if self.use_revin:
            output = self.revin_layer(output, mode="denorm")

        return output
