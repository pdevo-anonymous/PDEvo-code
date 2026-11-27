
import torch
import torch.nn as nn
from layers.RevIN import RevIN


class PDEPatchEvolution(nn.Module):
    def __init__(self, d_model=512, dropout=0.1, init_alpha=0.1, init_beta=0.1, init_tau=0.1):
        super().__init__()
        self.alpha_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(init_alpha)))))
        self.beta_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(init_beta)))))
        self.tau_logit = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(init_tau)))))
        self.dropout = nn.Dropout(dropout)

    def forward(self, z):
        z_left = torch.cat([z[:, :, :1, :], z[:, :, :-1, :]], dim=2)
        z_right = torch.cat([z[:, :, 1:, :], z[:, :, -1:, :]], dim=2)
        dz = z - z_left
        d2z = z_right - 2.0 * z + z_left
        alpha = torch.sigmoid(self.alpha_logit)
        beta = torch.sigmoid(self.beta_logit)
        tau = torch.sigmoid(self.tau_logit)
        update = alpha * d2z - beta * dz
        return z + self.dropout(tau * update)


class DifferentialPatchAggregator(nn.Module):
    def __init__(self, seq_len=96, patch_len=16, stride=8, d_model=512, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.patch_embed = nn.Sequential(nn.Dropout(dropout), nn.Linear(patch_len, d_model))
        self.pde_layer = PDEPatchEvolution(d_model, dropout)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, 1, d_model))

    def forward(self, x):
        x_patch = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x_left = torch.cat([x_patch[:, :, :1, :], x_patch[:, :, :-1, :]], dim=2)
        diff_patch = x_patch - x_left
        z = self.patch_embed(diff_patch)
        z = self.pde_layer(z)
        score = (z * self.pool_query).sum(dim=-1, keepdim=True)
        weight = torch.softmax(score, dim=2)
        return torch.sum(weight * z, dim=2)


class Model(nn.Module):
    """Gated Fusion Ablation: Adaptive fusion of base and differential representations."""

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
            nn.Dropout(self.dropout),
            nn.Linear(self.seq_len, self.d_model),
        )

        # Differential dynamic representation
        self.diff_encoder = DifferentialPatchAggregator(
            seq_len=self.seq_len,
            patch_len=configs.patch_len,
            stride=configs.stride,
            d_model=self.d_model,
            dropout=self.dropout
        )

        # Adaptive gated fusion
        self.gate = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.Sigmoid()
        )

        # Forecasting head
        self.predictor = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len)
        )

    def forward(self, x):
        if self.use_revin:
            x = self.revin_layer(x, mode="norm")

        x_input = x.permute(0, 2, 1)

        # Obtain two complementary representations
        x_exp = self.base_encoder(x_input)
        e_dyn = self.diff_encoder(x_input)

        # Calculate adaptive gate weights
        gate_input = torch.cat([x_exp, e_dyn], dim=-1)
        gate = self.gate(gate_input)

        # Gated fusion
        fused = gate * x_exp + (1.0 - gate) * e_dyn

        # Forecasting
        y_out = self.predictor(fused)
        output = y_out.permute(0, 2, 1)

        if self.use_revin:
            output = self.revin_layer(output, mode="denorm")

        return output
