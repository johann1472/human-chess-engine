# SPDX-License-Identifier: GPL-3.0-or-later
"""Small rating-conditioned residual CNN (Maia-2 style).

Inputs : planes  float32 [B, 19, 8, 8]   (hce/encoding.py)
         ratings float32 [B, 2]          (mover Elo, opponent Elo)
Outputs: policy  float32 [B, 4168]       logits, see hce/encoding.py
         value   float32 [B, 3]          logits for loss / draw / win (mover's view)

Rating conditioning: both ratings are clamped to [elo_lo, elo_hi], bucketed in
50-Elo steps and embedded; the two embeddings are mixed by an MLP into a
conditioning vector that drives FiLM (per-channel scale and shift) in every
residual block.

Policy head: per-square "from" queries and "to" keys -> 64x64 bilinear logits
(4096 from-to moves, queen promotions included), plus a tiny linear head on
the 8 rank-7 queries for the 72 under-promotions. Much smaller than a dense
2048x4168 layer, which keeps the model phone-friendly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_PLANES = 19
POLICY_SIZE = 4168


class FiLMBlock(nn.Module):
    def __init__(self, ch, cond_dim):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.film = nn.Linear(cond_dim, 2 * ch)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        # squeeze-excitation-lite: global pooling gate
        self.se1 = nn.Linear(ch, ch // 4)
        self.se2 = nn.Linear(ch // 4, ch)

    def forward(self, x, cond):
        y = self.b1(self.c1(x))
        g, b = self.film(cond).chunk(2, dim=1)
        y = F.relu(y * (1 + g[:, :, None, None]) + b[:, :, None, None])
        y = self.b2(self.c2(y))
        s = torch.sigmoid(self.se2(F.relu(self.se1(y.mean((2, 3))))))
        return F.relu(x + y * s[:, :, None, None])


class HumanNet(nn.Module):
    def __init__(self, blocks=10, channels=128, cond_dim=64, elo_lo=400, elo_hi=1700,
                 elo_step=50, qk_dim=64):
        super().__init__()
        self.config = dict(blocks=blocks, channels=channels, cond_dim=cond_dim,
                           elo_lo=elo_lo, elo_hi=elo_hi, elo_step=elo_step, qk_dim=qk_dim)
        self.elo_lo, self.elo_hi, self.elo_step = elo_lo, elo_hi, elo_step
        n_elo = (elo_hi - elo_lo) // elo_step + 1
        self.emb_me = nn.Embedding(n_elo, cond_dim)
        self.emb_opp = nn.Embedding(n_elo, cond_dim)
        self.cond = nn.Sequential(nn.Linear(2 * cond_dim, cond_dim), nn.ReLU(),
                                  nn.Linear(cond_dim, cond_dim), nn.ReLU())
        self.stem = nn.Sequential(nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList(FiLMBlock(channels, cond_dim) for _ in range(blocks))
        # policy
        self.p_conv = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.ReLU())
        self.q = nn.Conv2d(channels, qk_dim, 1)
        self.k = nn.Conv2d(channels, qk_dim, 1)
        self.under = nn.Linear(qk_dim, 9)
        self.qk_scale = qk_dim ** -0.5
        # value
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(8 * 64 + cond_dim, 128), nn.ReLU(), nn.Linear(128, 3))

    def elo_index(self, r):
        r = r.clamp(self.elo_lo, self.elo_hi)
        return torch.floor((r - self.elo_lo) / self.elo_step).long()

    def forward(self, planes, ratings):
        idx = self.elo_index(ratings)
        cond = self.cond(torch.cat([self.emb_me(idx[:, 0]), self.emb_opp(idx[:, 1])], 1))
        x = self.stem(planes)
        for blk in self.blocks:
            x = blk(x, cond)
        p = self.p_conv(x)
        q = self.q(p).flatten(2).transpose(1, 2)            # B,64,qk
        k = self.k(p).flatten(2)                             # B,qk,64
        ft = torch.bmm(q, k).flatten(1) * self.qk_scale
        under = self.under(q[:, 48:56]).flatten(1)      # rank-7 squares, file-major
        policy = torch.cat([ft, under], 1)
        v = self.v_conv(x).flatten(1)
        value = self.v_fc(torch.cat([v, cond], 1))
        return policy, value


def decode_batch(board_u8, flags_u8, ep_u8):
    """GPU-side unpack of stored records into input planes (matches hce.encoding)."""
    B = board_u8.shape[0]
    b = board_u8.long()
    codes = torch.stack([b & 15, b >> 4], 2).reshape(B, 64)
    pieces = F.one_hot(codes, 13)[:, :, 1:].transpose(1, 2).float()      # B,12,64
    f = flags_u8.long()
    bits = torch.stack([(f >> i) & 1 for i in range(5)], 1).float()      # B,5
    castle = bits[:, :4, None].expand(B, 4, 64)
    ep = ep_u8.long()
    ep_sq = torch.where(ep == 255, torch.full_like(ep, 64), 40 + ep.clamp(max=7))
    ep_plane = F.one_hot(ep_sq, 65)[:, None, :64].float()       # no boolean indexing (compile-friendly)
    black = bits[:, 4:5, None].expand(B, 1, 64)
    ones = torch.ones(B, 1, 64, device=board_u8.device)
    return torch.cat([pieces, castle, ep_plane, black, ones], 1).reshape(B, NUM_PLANES, 8, 8)


if __name__ == "__main__":
    m = HumanNet()
    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n / 1e6:.2f}M")
    pl, v = m(torch.zeros(2, NUM_PLANES, 8, 8), torch.tensor([[650., 700.], [1500., 1400.]]))
    print(pl.shape, v.shape)
