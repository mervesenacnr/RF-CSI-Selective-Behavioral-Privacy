"""Experiment 4B neural architectures: progressive multi-branch CSI encoders (C1-C4),
parameter-matched control, quality-aware gating, Phase 4 heads/losses, and GRL wrapper.

Every encoder produces a privacy-ready 64-dimensional shared embedding `z` and 6-class
occupancy log-probabilities / logits without any metadata inputs.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from optimization.aa_features import N_ANTENNA_PAIRS, N_SUBCARRIERS, TARGET_STEPS
from optimization.exp4b_data import QUAL_FEAT_DIM, SPEC_FEAT_DIM


def prepare_sequence_channels(raw_seq: torch.Tensor, den_seq: torch.Tensor) -> torch.Tensor:
    """Stack [xc_raw, xc_den, dx_den] into (B, 3, 256, 270) tensor on device."""
    dx = torch.zeros_like(den_seq)
    dx[:, 1:, :] = den_seq[:, 1:, :] - den_seq[:, :-1, :]
    return torch.stack([raw_seq, den_seq, dx], dim=1)


class SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class FactorizedSpatialFreqStem(nn.Module):
    """Anti-aliased stride-2 temporal pool + factorized 2D conv over (9 antennas, 30 subcarriers)."""

    def __init__(self, in_ch: int = 3, out_ch: int = 96) -> None:
        super().__init__()
        self.t_pool = nn.AvgPool3d(kernel_size=(2, 1, 1), stride=(2, 1, 1))
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2), bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(3, 3), padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.pool_proj = nn.Sequential(
            nn.Conv1d(32 * 3 * 5, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, seq_3ch: torch.Tensor) -> torch.Tensor:
        # seq_3ch: (B, 3, 256, 270)
        bsz, c_in, t_len, _ = seq_3ch.shape
        x = seq_3ch.view(bsz, c_in, t_len, N_ANTENNA_PAIRS, N_SUBCARRIERS)
        x = self.t_pool(x)  # (B, 3, 128, 9, 30)
        bsz, c_in, t2, a, s = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(bsz * t2, c_in, a, s)
        feat = self.net(x)  # (B*T2, 32, 3, 5)
        out = feat.view(bsz, t2, -1).permute(0, 2, 1)  # (B, 480, 128)
        return self.pool_proj(out)  # (B, out_ch, 128)


class DilatedResBlock1d(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        pad = (dilation * (kernel_size - 1)) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.se = SEBlock1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.gelu(x + h)


class AttentiveStatsPool1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, max(16, channels // 2), kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(max(16, channels // 2), 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=-1)  # (B, 1, T)
        mu = torch.sum(x * w, dim=-1)
        var = torch.sum(((x - mu.unsqueeze(-1)) ** 2) * w, dim=-1)
        sd = torch.sqrt(torch.clamp(var, min=1e-6))
        return torch.cat([mu, sd], dim=1)


class TemporalTCNBranch(nn.Module):
    def __init__(self, channels: int = 96, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            DilatedResBlock1d(channels, dilation=1, kernel_size=5, dropout=dropout),
            DilatedResBlock1d(channels, dilation=2, kernel_size=5, dropout=dropout),
            DilatedResBlock1d(channels, dilation=4, kernel_size=5, dropout=dropout),
            DilatedResBlock1d(channels, dilation=8, kernel_size=5, dropout=dropout),
        )
        self.pool = AttentiveStatsPool1d(channels)
        self.proj = nn.Sequential(
            nn.Linear(2 * channels, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, stem_feat: torch.Tensor) -> torch.Tensor:
        h = self.blocks(stem_feat)
        return self.proj(self.pool(h))


class SpectralBranch(nn.Module):
    def __init__(self, in_dim: int = SPEC_FEAT_DIM, emb_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(128, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, spec_vec: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(spec_vec)
        h = F.gelu(h + self.res(h))
        return self.out_proj(h)


class SpatialSubcarrierBranch(nn.Module):
    """Models explicit 9-antenna-pair x 30-subcarrier relationships & cross-antenna covariance."""

    def __init__(self, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.grid_cnn = nn.Sequential(
            nn.Conv2d(6, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        # Upper triangle of 9x9 cross-antenna correlation has 36 entries + 9 pair energy entries = 45
        self.register_buffer("triu_r", torch.triu_indices(N_ANTENNA_PAIRS, N_ANTENNA_PAIRS, offset=1)[0], persistent=False)
        self.register_buffer("triu_c", torch.triu_indices(N_ANTENNA_PAIRS, N_ANTENNA_PAIRS, offset=1)[1], persistent=False)
        self.ant_mlp = nn.Sequential(
            nn.Linear(45, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + 48, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    @torch.amp.autocast("cuda", enabled=False)
    def _compute_spatial_inputs(self, raw_seq: torch.Tensor, den_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r = raw_seq.float()
        d = den_seq.float()
        dx = d[:, 1:, :] - d[:, :-1, :]
        # Band-split via temporal FFT along step axis
        fft_p = torch.abs(torch.fft.rfft(d, dim=1)) ** 2
        low_rms = torch.sqrt(torch.clamp(fft_p[:, 1:17, :].mean(dim=1), min=1e-8))
        high_rms = torch.sqrt(torch.clamp(fft_p[:, 17:, :].mean(dim=1), min=1e-8))

        raw_std = r.std(dim=1, unbiased=False)
        den_std = d.std(dim=1, unbiased=False)
        dx_mad = dx.abs().mean(dim=1)
        var = torch.clamp(d.var(dim=1, unbiased=False), min=1e-5)
        ac1 = torch.clamp((d[:, :-1, :] * d[:, 1:, :]).mean(dim=1) / var, -1.0, 1.0)

        grid_maps = torch.stack([raw_std, den_std, dx_mad, ac1, low_rms, high_rms], dim=1).view(
            r.shape[0], 6, N_ANTENNA_PAIRS, N_SUBCARRIERS
        )

        # Cross-antenna pair-mean series (B, 256, 9) -> correlation matrix (B, 9, 9)
        pair_ts = d.view(d.shape[0], TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS).mean(dim=-1)
        pair_c = pair_ts - pair_ts.mean(dim=1, keepdim=True)
        pair_sd = torch.sqrt(torch.clamp(pair_c.var(dim=1, unbiased=False), min=1e-5))
        pair_n = pair_c / pair_sd.unsqueeze(1)
        corr = torch.bmm(pair_n.transpose(1, 2), pair_n) / float(TARGET_STEPS)
        triu_vals = corr[:, self.triu_r, self.triu_c]
        ant_vec = torch.cat([triu_vals, pair_sd], dim=1)
        return grid_maps, ant_vec

    def forward(self, raw_seq: torch.Tensor, den_seq: torch.Tensor) -> torch.Tensor:
        grid_maps, ant_vec = self._compute_spatial_inputs(raw_seq, den_seq)
        g_emb = self.grid_cnn(grid_maps)
        a_emb = self.ant_mlp(ant_vec)
        return self.proj(torch.cat([g_emb, a_emb], dim=1))


class MultiscaleTemporalBranch(nn.Module):
    """Short-, medium-, and long-range temporal convolutions over stem representations."""

    def __init__(self, channels: int = 96, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        sub_c = 40
        # Short-range: stride-2 k=3 on 256 steps
        self.short_path = nn.Sequential(
            nn.Conv1d(channels, sub_c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
            nn.Conv1d(sub_c, sub_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
        )
        # Medium-range: avgpool 4 -> 64 steps, k=5
        self.med_path = nn.Sequential(
            nn.AvgPool1d(kernel_size=4, stride=4),
            nn.Conv1d(channels, sub_c, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
            nn.Conv1d(sub_c, sub_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
        )
        # Long-range: avgpool 16 -> 16 steps, k=5
        self.long_path = nn.Sequential(
            nn.AvgPool1d(kernel_size=16, stride=16),
            nn.Conv1d(channels, sub_c, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
            nn.Conv1d(sub_c, sub_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(sub_c),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(sub_c * 2 * 3, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    @staticmethod
    def _mean_std(x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1)
        sd = torch.sqrt(torch.clamp(x.var(dim=-1, unbiased=False), min=1e-6))
        return torch.cat([mu, sd], dim=1)

    def forward(self, stem_feat: torch.Tensor) -> torch.Tensor:
        s = self._mean_std(self.short_path(stem_feat))
        m = self._mean_std(self.med_path(stem_feat))
        l = self._mean_std(self.long_path(stem_feat))
        return self.proj(torch.cat([s, m, l], dim=1))


class MultiBranchCSINet(nn.Module):
    """Progressive C1-C4 neural CSI encoder outputting 64-D embedding z and 6 occupancy logits."""

    def __init__(
        self,
        arch: str = "C4",
        stem_ch: int = 96,
        emb_dim: int = 64,
        fusion: str = "concat",
        head_type: str = "flat",
        ordinal_aux: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if arch not in {"C1", "C2", "C3", "C4", "C1_param_matched"}:
            raise ValueError(f"Unknown arch={arch!r}")
        if fusion not in {"concat", "quality_gated"}:
            raise ValueError(f"Unknown fusion={fusion!r}")
        if head_type not in {"flat", "hierarchical"}:
            raise ValueError(f"Unknown head_type={head_type!r}")

        self.arch = arch
        self.stem_ch = stem_ch
        self.emb_dim = emb_dim
        self.fusion = fusion
        self.head_type = head_type
        self.ordinal_aux = ordinal_aux

        self.use_spectral = arch in {"C2", "C3", "C4"}
        self.use_spatial = arch in {"C3", "C4"}
        self.use_multiscale = arch == "C4"

        self.stem = FactorizedSpatialFreqStem(in_ch=3, out_ch=stem_ch)
        self.temp_branch = TemporalTCNBranch(channels=stem_ch, emb_dim=emb_dim, dropout=dropout)

        n_branches = 1
        if self.use_spectral:
            self.spec_branch = SpectralBranch(in_dim=SPEC_FEAT_DIM, emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_spatial:
            self.spat_branch = SpatialSubcarrierBranch(emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_multiscale:
            self.multi_branch = MultiscaleTemporalBranch(channels=stem_ch, emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        self.n_branches = n_branches

        if fusion == "quality_gated":
            self.gate_mlp = nn.Sequential(
                nn.Linear(emb_dim * n_branches + QUAL_FEAT_DIM, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, n_branches),
                nn.Sigmoid(),
            )
            fuse_in = emb_dim * n_branches + QUAL_FEAT_DIM
        else:
            fuse_in = emb_dim * n_branches

        self.fusion_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fuse_in, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

        if head_type == "flat":
            self.count_head = nn.Linear(emb_dim, 6)
        else:
            self.zero_vs_occ_head = nn.Linear(emb_dim, 1)
            self.occ15_head = nn.Linear(emb_dim, 5)

        if ordinal_aux:
            self.ordinal_head = nn.Linear(emb_dim, 5)  # P(y >= 1..5)

    def forward(
        self,
        raw_seq: torch.Tensor,
        den_seq: torch.Tensor,
        spec_vec: torch.Tensor,
        qual_vec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        seq_3ch = prepare_sequence_channels(raw_seq, den_seq)
        stem_feat = self.stem(seq_3ch)

        branches: Dict[str, torch.Tensor] = {}
        emb_list = []

        b_temp = self.temp_branch(stem_feat)
        branches["b_temp"] = b_temp
        emb_list.append(b_temp)

        if self.use_spectral:
            b_spec = self.spec_branch(spec_vec)
            branches["b_spec"] = b_spec
            emb_list.append(b_spec)
        if self.use_spatial:
            b_spat = self.spat_branch(raw_seq, den_seq)
            branches["b_spat"] = b_spat
            emb_list.append(b_spat)
        if self.use_multiscale:
            b_multi = self.multi_branch(stem_feat)
            branches["b_multi"] = b_multi
            emb_list.append(b_multi)

        cat_emb = torch.cat(emb_list, dim=1)
        gates = None
        if self.fusion == "quality_gated":
            gates = self.gate_mlp(torch.cat([cat_emb, qual_vec], dim=1))  # (B, n_branches)
            gated = torch.cat([emb_list[i] * gates[:, i : i + 1] for i in range(self.n_branches)], dim=1)
            z = self.fusion_proj(torch.cat([gated, qual_vec], dim=1))
        else:
            z = self.fusion_proj(cat_emb)

        out: Dict[str, torch.Tensor] = {"z": z, "branches": branches}
        if gates is not None:
            out["gates"] = gates

        if self.head_type == "flat":
            out["logits"] = self.count_head(z)
        else:
            # Hierarchical: log P(y=0) and log P(y=c | y>0) + log(1 - P(y=0))
            p0_logit = self.zero_vs_occ_head(z).squeeze(-1)  # P(occ > 0) vs P(occ == 0): let logit represent P(occ > 0)
            log_p_occ = F.logsigmoid(p0_logit)
            log_p_zero = F.logsigmoid(-p0_logit)
            occ15_logits = self.occ15_head(z)
            log_p_15 = log_p_occ.unsqueeze(-1) + F.log_softmax(occ15_logits, dim=-1)
            out["logits"] = torch.cat([log_p_zero.unsqueeze(-1), log_p_15], dim=-1)
            out["occ_binary_logit"] = p0_logit
            out["occ15_logits"] = occ15_logits

        if self.ordinal_aux:
            out["ordinal_logits"] = self.ordinal_head(z)

        return out


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def resolve_c1_matched_stem_ch(target_arch: str = "C4") -> int:
    """Find stem_ch for C1_param_matched so total params match target_arch within +-3%."""
    ref_params = count_parameters(MultiBranchCSINet(arch=target_arch, stem_ch=96))
    best_ch = 96
    best_diff = 10**12
    for ch in range(96, 224, 4):
        n_p = count_parameters(MultiBranchCSINet(arch="C1_param_matched", stem_ch=ch))
        diff = abs(n_p - ref_params)
        if diff < best_diff:
            best_diff = diff
            best_ch = ch
    return best_ch


def coral_group_loss(z: torch.Tensor, group_ids: torch.Tensor, min_group_size: int = 2) -> torch.Tensor:
    """Training-time-only CORAL covariance + mean alignment across groups in a minibatch."""
    zf = z.float()
    uniq = torch.unique(group_ids)
    if len(uniq) < 2:
        return zf.new_zeros(())
    means = []
    covs = []
    d = zf.shape[1]
    eye = torch.eye(d, device=zf.device, dtype=zf.dtype)
    for g in uniq:
        sub = zf[group_ids == g]
        if sub.shape[0] < min_group_size:
            continue
        mu = sub.mean(dim=0)
        sc = sub - mu
        cov = (sc.T @ sc) / float(sub.shape[0] - 1) + 1e-4 * eye
        means.append(mu)
        covs.append(cov)
    if len(covs) < 2:
        return zf.new_zeros(())
    mean_stack = torch.stack(means, dim=0)
    cov_stack = torch.stack(covs, dim=0)
    mean_anchor = mean_stack.mean(dim=0, keepdim=True)
    cov_anchor = cov_stack.mean(dim=0, keepdim=True)
    loss_m = F.mse_loss(mean_stack, mean_anchor.expand_as(mean_stack))
    loss_c = F.mse_loss(cov_stack, cov_anchor.expand_as(cov_stack))
    return loss_m + loss_c / float(d)


class _GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def gradient_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradientReverseFn.apply(x, lam)


class GRLActivityWrapper(nn.Module):
    """Wraps a progressive CSI encoder with a conditional 9-activity GRL adversary."""

    def __init__(self, encoder: MultiBranchCSINet, n_activities: int = 9) -> None:
        super().__init__()
        self.encoder = encoder
        self.adv_head = nn.Sequential(
            nn.Linear(encoder.emb_dim + 6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_activities),
        )

    def forward(
        self,
        raw_seq: torch.Tensor,
        den_seq: torch.Tensor,
        spec_vec: torch.Tensor,
        qual_vec: torch.Tensor,
        y_count: torch.Tensor,
        lam: float,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(raw_seq, den_seq, spec_vec, qual_vec)
        z = enc_out["z"]
        cond = F.one_hot(y_count, num_classes=6).to(z.dtype)
        z_rev = gradient_reverse(z, lam)
        enc_out["act_logits"] = self.adv_head(torch.cat([z_rev, cond], dim=1))
        return enc_out


def progressive_grl_lambda(progress: float, lam_max: float = 0.1) -> float:
    """DANN schedule: smoothly ramps from 0 to lam_max over training progress in [0, 1]."""
    p = min(max(float(progress), 0.0), 1.0)
    return float(lam_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))
