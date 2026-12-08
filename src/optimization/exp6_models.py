"""Phase 6 Additive Multi-Branch CSI Architectures & Privacy-Ready Bottleneck Modules.

Preserves historical C1-C4 checkpoints in exp4b_models.py untouched.
Implements:
- C4_wide: capacity-controlled 4-branch baseline matched within +-5% of C6 params
- C5: C4 + LaggedCoherenceBranch (normalized asymmetric multi-lag cross-antenna & subcarrier lags)
- C6: C5 + SubcarrierDistBranch (temporal order-statistic maps & cross-subcarrier dispersion)
- C4_no_spec: leave-one-branch-out control dropping SpectralBranch
- Privacy extensions: training-aware masking, branch-selective spectral/spatial VIB,
  global supervised VIB on z, and multi-head restartable GRL adversary wrapper.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from optimization.aa_features import N_ANTENNA_PAIRS, N_SUBCARRIERS, TARGET_STEPS
from optimization.exp4b_data import QUAL_FEAT_DIM, SPEC_FEAT_DIM
from optimization.exp4b_models import (
    FactorizedSpatialFreqStem,
    MultiscaleTemporalBranch,
    SpatialSubcarrierBranch,
    SpectralBranch,
    TemporalTCNBranch,
    count_parameters,
    gradient_reverse,
    prepare_sequence_channels,
)


class WideSpectralBranch(nn.Module):
    def __init__(self, in_dim: int = SPEC_FEAT_DIM, hidden: int = 256, emb_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def forward(self, spec_vec: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(spec_vec)
        h = F.gelu(h + self.res(h))
        return self.out_proj(h)


class LaggedCoherenceBranch(nn.Module):
    """Fifth branch: asymmetric multi-lag cross-antenna correlation & lagged subcarrier dynamics.

    Distinct from SpatialSubcarrierBranch (which computes symmetric lag-0 antenna correlation).
    Normalized lagged cross-antenna matrices R_lag(i, j) != R_lag(j, i) capture directional
    phase propagation and multiperson temporal transitions across offsets lags=(2, 6, 16, 32).
    """

    def __init__(self, emb_dim: int = 64, lags: Tuple[int, ...] = (2, 6, 16, 32), dropout: float = 0.2) -> None:
        super().__init__()
        self.lags = lags
        n_lags = len(lags)
        self.lag_mat_cnn = nn.Sequential(
            nn.Conv2d(n_lags, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 40, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.sub_lag_cnn = nn.Sequential(
            nn.Conv1d(n_lags, 24, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(24),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(40 + 32, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def _compute_lag_maps(self, den_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d = den_seq.float().view(den_seq.shape[0], TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS)
        # Pair-mean temporal series (B, T, 9)
        pair_ts = d.mean(dim=-1)
        pair_c = pair_ts - pair_ts.mean(dim=1, keepdim=True)
        pair_sd = torch.sqrt(torch.clamp(pair_c.var(dim=1, unbiased=False), min=1e-5))
        pair_n = pair_c / pair_sd.unsqueeze(1)

        # Subcarrier-mean temporal series (B, T, 30)
        sub_ts = d.mean(dim=2)
        sub_c = sub_ts - sub_ts.mean(dim=1, keepdim=True)
        sub_sd = torch.sqrt(torch.clamp(sub_c.var(dim=1, unbiased=False), min=1e-5))
        sub_n = sub_c / sub_sd.unsqueeze(1)

        lag_mats = []
        sub_lags = []
        for lag in self.lags:
            denom = float(TARGET_STEPS - lag)
            rmat = torch.bmm(pair_n[:, :-lag, :].transpose(1, 2), pair_n[:, lag:, :]) / denom
            lag_mats.append(torch.clamp(rmat, -1.0, 1.0))
            sac = (sub_n[:, :-lag, :] * sub_n[:, lag:, :]).mean(dim=1)
            sub_lags.append(torch.clamp(sac, -1.0, 1.0))

        return torch.stack(lag_mats, dim=1), torch.stack(sub_lags, dim=1)

    def forward(self, den_seq: torch.Tensor) -> torch.Tensor:
        lag_mats, sub_lags = self._compute_lag_maps(den_seq)
        return self.proj(torch.cat([self.lag_mat_cnn(lag_mats), self.sub_lag_cnn(sub_lags)], dim=1))


class SubcarrierDistBranch(nn.Module):
    """Sixth branch: robust temporal order-statistic maps & cross-subcarrier dispersion heterogeneity.

    Captures heavy-tailed multipath fading asymmetry and frequency-selective spatial spread
    without duplicating SpectralBranch FFT power ratios or eigenranks.
    """

    def __init__(self, emb_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.register_buffer("q_probs", torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90], dtype=torch.float32), persistent=False)
        # 6 spatial-subcarrier maps over (9, 30)
        self.dist_cnn = nn.Sequential(
            nn.Conv2d(6, 20, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(20),
            nn.GELU(),
            nn.Conv2d(20, 36, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        # Per-antenna-pair cross-subcarrier dispersion stats: 9 * 5 = 45 dims
        self.het_mlp = nn.Sequential(
            nn.Linear(45, 36),
            nn.LayerNorm(36),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Sequential(
            nn.Linear(36 + 36, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )

    def _compute_dist_inputs(self, raw_seq: torch.Tensor, den_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = raw_seq.shape[0]
        abs_r = raw_seq.float().abs().view(bsz, TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS)
        abs_d = den_seq.float().abs().view(bsz, TARGET_STEPS, N_ANTENNA_PAIRS, N_SUBCARRIERS)

        qs = torch.quantile(abs_r, self.q_probs, dim=1)  # (5, B, 9, 30)
        q10, q25, q50, q75, q90 = qs[0], qs[1], qs[2], qs[3], qs[4]
        iqr = q75 - q25
        tail_spread = q90 - q10
        skew_proxy = (q90 + q10 - 2.0 * q50) / torch.clamp(tail_spread, min=1e-3)
        med_den = torch.quantile(abs_d, 0.50, dim=1)
        high_peak_ratio = q90 / torch.clamp(q50, min=1e-2)
        burst_ratio = (q90 - q75) / torch.clamp(iqr, min=1e-3)

        grid_maps = torch.stack(
            [q50, iqr, torch.clamp(skew_proxy, -2.0, 2.0), med_den, torch.clamp(high_peak_ratio, 0.0, 8.0), torch.clamp(burst_ratio, 0.0, 8.0)],
            dim=1,
        )

        # Cross-subcarrier heterogeneity per antenna pair -> (B, 9, 5) -> (B, 45)
        sub_sd_iqr = iqr.std(dim=-1, unbiased=False)
        sub_mean_iqr = iqr.mean(dim=-1)
        sub_adj_diff_iqr = (iqr[:, :, 1:] - iqr[:, :, :-1]).abs().mean(dim=-1)
        sub_sd_med = q50.std(dim=-1, unbiased=False)
        sub_sd_skew = torch.clamp(skew_proxy, -2.0, 2.0).std(dim=-1, unbiased=False)
        het_vec = torch.cat([sub_sd_iqr, sub_mean_iqr, sub_adj_diff_iqr, sub_sd_med, sub_sd_skew], dim=1)
        return grid_maps, het_vec

    def forward(self, raw_seq: torch.Tensor, den_seq: torch.Tensor) -> torch.Tensor:
        grid_maps, het_vec = self._compute_dist_inputs(raw_seq, den_seq)
        return self.proj(torch.cat([self.dist_cnn(grid_maps), self.het_mlp(het_vec)], dim=1))


class VIBBottleneck(nn.Module):
    """Diagonal-Gaussian Variational Information Bottleneck layer."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.mu = nn.Linear(in_dim, out_dim)
        self.logvar = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.mu(x)
        logvar = torch.clamp(self.logvar(x), min=-8.0, max=4.0)
        kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        if deterministic:
            return mu, mu, kl
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, kl


class MultiBranchExp6Net(nn.Module):
    """Additive Phase 6 progressive architecture supporting C4_wide, C4_no_spec, C5, C6, and privacy modes."""

    def __init__(
        self,
        arch: str = "C6",
        stem_ch: int = 96,
        spec_hidden: int = 128,
        emb_dim: int = 64,
        fusion: str = "concat",
        train_mask_p: float = 0.0,
        branch_sel_vib: bool = False,
        vib_beta: float = 0.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        valid_archs = {"C4", "C4_wide", "C4_no_spec", "C5", "C6"}
        if arch not in valid_archs:
            raise ValueError(f"Unknown arch={arch!r}; expected one of {valid_archs}")

        self.arch = arch
        self.stem_ch = stem_ch
        self.spec_hidden = spec_hidden
        self.emb_dim = emb_dim
        self.fusion = fusion
        self.train_mask_p = float(train_mask_p)
        self.branch_sel_vib = bool(branch_sel_vib)
        self.vib_beta = float(vib_beta)

        self.use_spectral = arch != "C4_no_spec"
        self.use_spatial = True
        self.use_multiscale = True
        self.use_lagged = arch in {"C5", "C6"}
        self.use_dist = arch == "C6"

        self.stem = FactorizedSpatialFreqStem(in_ch=3, out_ch=stem_ch)
        self.temp_branch = TemporalTCNBranch(channels=stem_ch, emb_dim=emb_dim, dropout=dropout)

        n_branches = 1
        if self.use_spectral:
            if spec_hidden != 128:
                self.spec_branch: nn.Module = WideSpectralBranch(SPEC_FEAT_DIM, hidden=spec_hidden, emb_dim=emb_dim, dropout=dropout)
            else:
                self.spec_branch = SpectralBranch(SPEC_FEAT_DIM, emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_spatial:
            self.spat_branch = SpatialSubcarrierBranch(emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_multiscale:
            self.multi_branch = MultiscaleTemporalBranch(channels=stem_ch, emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_lagged:
            self.lag_branch = LaggedCoherenceBranch(emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        if self.use_dist:
            self.dist_branch = SubcarrierDistBranch(emb_dim=emb_dim, dropout=dropout)
            n_branches += 1
        self.n_branches = n_branches

        # Optional structured branch-selective compression on high-leakage spectral & spatial branches
        if self.branch_sel_vib:
            if self.use_spectral:
                self.spec_vib = VIBBottleneck(emb_dim, 8)
                self.spec_expand = nn.Sequential(nn.Linear(8, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())
            self.spat_vib = VIBBottleneck(emb_dim, 8)
            self.spat_expand = nn.Sequential(nn.Linear(8, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())

        fuse_in = emb_dim * n_branches
        if fusion == "quality_gated":
            self.gate_mlp = nn.Sequential(
                nn.Linear(fuse_in + QUAL_FEAT_DIM, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, n_branches),
                nn.Sigmoid(),
            )
            fuse_in = fuse_in + QUAL_FEAT_DIM

        if self.vib_beta > 0.0:
            self.fusion_pre = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(fuse_in, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.z_vib = VIBBottleneck(128, emb_dim)
        else:
            self.fusion_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(fuse_in, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
            )

        self.count_head = nn.Linear(emb_dim, 6)

    def forward(
        self,
        raw_seq: torch.Tensor,
        den_seq: torch.Tensor,
        spec_vec: torch.Tensor,
        qual_vec: torch.Tensor,
        deterministic_vib: bool = False,
        eval_mask_p: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        seq_3ch = prepare_sequence_channels(raw_seq, den_seq)
        stem_feat = self.stem(seq_3ch)

        branches: Dict[str, torch.Tensor] = {}
        emb_list: List[torch.Tensor] = []
        kl_total = raw_seq.new_zeros(())

        b_temp = self.temp_branch(stem_feat)
        branches["b_temp"] = b_temp
        emb_list.append(b_temp)

        if self.use_spectral:
            b_spec = self.spec_branch(spec_vec)
            if self.branch_sel_vib:
                z_sp, _, kl_sp = self.spec_vib(b_spec, deterministic=deterministic_vib)
                b_spec = self.spec_expand(z_sp)
                kl_total = kl_total + kl_sp
            branches["b_spec"] = b_spec
            emb_list.append(b_spec)

        if self.use_spatial:
            b_spat = self.spat_branch(raw_seq, den_seq)
            if self.branch_sel_vib:
                z_sa, _, kl_sa = self.spat_vib(b_spat, deterministic=deterministic_vib)
                b_spat = self.spat_expand(z_sa)
                kl_total = kl_total + kl_sa
            branches["b_spat"] = b_spat
            emb_list.append(b_spat)

        if self.use_multiscale:
            b_multi = self.multi_branch(stem_feat)
            branches["b_multi"] = b_multi
            emb_list.append(b_multi)

        if self.use_lagged:
            b_lag = self.lag_branch(den_seq)
            branches["b_lag"] = b_lag
            emb_list.append(b_lag)

        if self.use_dist:
            b_dist = self.dist_branch(raw_seq, den_seq)
            branches["b_dist"] = b_dist
            emb_list.append(b_dist)

        cat_emb = torch.cat(emb_list, dim=1)
        if self.fusion == "quality_gated":
            gates = self.gate_mlp(torch.cat([cat_emb, qual_vec], dim=1))
            gated = torch.cat([emb_list[i] * gates[:, i : i + 1] for i in range(self.n_branches)], dim=1)
            fuse_in = torch.cat([gated, qual_vec], dim=1)
        else:
            fuse_in = cat_emb

        if self.vib_beta > 0.0:
            h = self.fusion_pre(fuse_in)
            z, z_mu, kl_z = self.z_vib(h, deterministic=deterministic_vib)
            kl_total = kl_total + kl_z
        else:
            z = self.fusion_proj(fuse_in)
            z_mu = z

        # Optional training-aware or inference-time masking directly inside z -> count_head
        active_mask_p = self.train_mask_p if (self.training and self.train_mask_p > 0.0) else float(eval_mask_p)
        if active_mask_p > 0.0:
            keep_p = max(1.0 - active_mask_p, 1e-3)
            mask = (torch.rand_like(z) >= active_mask_p).to(z.dtype)
            z = (z * mask) / keep_p

        logits = self.count_head(z)
        return {"logits": logits, "z": z, "z_mu": z_mu, "kl_loss": kl_total, "branches": branches}


class MultiRestartAdvWrapper(nn.Module):
    """Count-conditioned GRL wrapper with M=3 independently initialized & periodically restartable adversary heads."""

    def __init__(self, encoder: MultiBranchExp6Net, n_adv_heads: int = 3, n_activities: int = 9) -> None:
        super().__init__()
        self.encoder = encoder
        self.n_adv_heads = int(n_adv_heads)
        self.n_activities = int(n_activities)
        self.adv_heads = nn.ModuleList([self._build_head() for _ in range(self.n_adv_heads)])

    def _build_head(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self.encoder.emb_dim + 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, self.n_activities),
        )

    def reset_adversary(self, idx: int, device: torch.device) -> None:
        self.adv_heads[idx] = self._build_head().to(device)

    def forward(
        self,
        raw_seq: torch.Tensor,
        den_seq: torch.Tensor,
        spec_vec: torch.Tensor,
        qual_vec: torch.Tensor,
        y_count: torch.Tensor,
        lam: float,
    ) -> Dict[str, torch.Tensor]:
        out = self.encoder(raw_seq, den_seq, spec_vec, qual_vec)
        z = out["z"]
        cond = F.one_hot(y_count, num_classes=6).to(z.dtype)
        z_rev = gradient_reverse(z, lam)
        adv_in = torch.cat([z_rev, cond], dim=1)
        out["adv_logits_list"] = [head(adv_in) for head in self.adv_heads]
        return out


def resolve_c4_wide_config(target_arch: str = "C6") -> Tuple[int, int]:
    """Choose (stem_ch, spec_hidden) for C4_wide so total params match C6 within +-5%."""
    c6_params = count_parameters(MultiBranchExp6Net(arch=target_arch, stem_ch=96, spec_hidden=128))
    best = (96, 128, 10**12)
    for stem_ch in (104, 112, 120, 128, 136):
        for spec_h in (128, 160, 192, 224, 256):
            p = count_parameters(MultiBranchExp6Net(arch="C4_wide", stem_ch=stem_ch, spec_hidden=spec_h))
            diff = abs(p - c6_params)
            if diff < best[2]:
                best = (stem_ch, spec_h, diff)
    return best[0], best[1]
