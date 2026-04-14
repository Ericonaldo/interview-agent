import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 8192          # 离散token词表大小
    mask_token_id: int = 8192       # [MASK] token id，通常放在词表末尾
    seq_len: int = 256              # token序列长度，比如16x16图像token
    dim: int = 512
    n_heads: int = 8
    n_layers: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1
    timesteps: int = 16             # diffusion步数


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class DiscreteDiffusionTransformer(nn.Module):
    """
    一个最小化的 mask-based discrete diffusion 模型：
    输入:
        x_t: [B, L] noisy token ids
        t:   [B] diffusion step
    输出:
        logits: [B, L, vocab_size]，预测原始 x_0 的分布
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size + 1, cfg.dim)  # +1 给 mask token
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.seq_len, cfg.dim) * 0.02)
        self.time_emb = nn.Embedding(cfg.timesteps + 1, cfg.dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.dim, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
            for _ in range(cfg.n_layers)
        ])
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = x_t.shape
        assert seq_len == self.cfg.seq_len

        x = self.token_emb(x_t) + self.pos_emb[:, :seq_len, :]
        x = x + self.time_emb(t).unsqueeze(1)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        logits = self.head(x)  # 只预测真实token，不预测mask token
        return logits


def linear_mask_schedule(t: torch.Tensor, T: int) -> torch.Tensor:
    """
    给定 step t，返回 mask 概率。
    这里用最简单线性日程：
        t 越大，mask 越多
    t 取值范围: 1..T
    """
    return t.float() / T


def q_sample(x0: torch.Tensor, t: torch.Tensor, mask_token_id: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    前向加噪:
        以概率 q_t 把 token 变成 [MASK]
    返回:
        x_t, mask_positions
    """
    bsz, seq_len = x0.shape
    device = x0.device

    mask_prob = linear_mask_schedule(t, T).unsqueeze(1)  # [B, 1]
    rand = torch.rand(bsz, seq_len, device=device)
    mask_positions = rand < mask_prob

    x_t = x0.clone()
    x_t[mask_positions] = mask_token_id
    return x_t, mask_positions


def diffusion_loss(
    model: DiscreteDiffusionTransformer,
    x0: torch.Tensor,
) -> torch.Tensor:
    """
    训练目标:
      1. 随机采样 t
      2. 把 x0 腐蚀成 x_t
      3. 预测原始 token x0
      4. 只在被mask的位置上算 loss（主流做法）
    """
    cfg = model.cfg
    device = x0.device
    bsz = x0.size(0)

    t = torch.randint(1, cfg.timesteps + 1, (bsz,), device=device)
    x_t, mask_positions = q_sample(x0, t, cfg.mask_token_id, cfg.timesteps)

    logits = model(x_t, t)  # [B, L, V]
    loss_all = F.cross_entropy(
        logits.reshape(-1, cfg.vocab_size),
        x0.reshape(-1),
        reduction="none",
    ).view_as(x0)

    # 只在mask位置计算损失；如果某个样本刚好没mask，做个保护
    denom = mask_positions.sum().clamp_min(1)
    loss = (loss_all * mask_positions.float()).sum() / denom
    return loss


@torch.no_grad()
def sample(
    model: DiscreteDiffusionTransformer,
    batch_size: int,
    temperature: float = 1.0,
    top_k: int | None = 50,
) -> torch.Tensor:
    """
    采样:
      从全 [MASK] 开始，逐步并行恢复整段 token。
      这是最接近主流 discrete diffusion / MaskGIT 风格的部分。
    """
    cfg = model.cfg
    device = next(model.parameters()).device

    x = torch.full(
        (batch_size, cfg.seq_len),
        fill_value=cfg.mask_token_id,
        dtype=torch.long,
        device=device,
    )

    for step in range(cfg.timesteps, 0, -1):
        t = torch.full((batch_size,), step, dtype=torch.long, device=device)
        logits = model(x, t) / temperature

        if top_k is not None:
            topk_vals, topk_idx = torch.topk(logits, k=min(top_k, cfg.vocab_size), dim=-1)
            probs = F.softmax(topk_vals, dim=-1)
            sampled_local = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(batch_size, cfg.seq_len)
            sampled = topk_idx.gather(-1, sampled_local.unsqueeze(-1)).squeeze(-1)
            sampled_probs = probs.gather(-1, sampled_local.unsqueeze(-1)).squeeze(-1)
        else:
            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(batch_size, cfg.seq_len)
            sampled_probs = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

        # 只更新当前仍是 mask 的位置
        masked_positions = (x == cfg.mask_token_id)

        # 不是一步全填完，而是按置信度逐步填一部分，这更接近主流 iterative refinement
        # 当前步填充比例：从少到多逐渐增加
        fill_ratio = 1.0 / step
        num_masked = masked_positions.sum(dim=1)  # [B]

        for b in range(batch_size):
            pos = torch.where(masked_positions[b])[0]
            if pos.numel() == 0:
                continue

            k = max(1, math.ceil(pos.numel() * fill_ratio))
            conf = sampled_probs[b, pos]
            _, select_idx = torch.topk(conf, k=min(k, pos.numel()))
            chosen_pos = pos[select_idx]
            x[b, chosen_pos] = sampled[b, chosen_pos]

    # 最后如果还有mask，强行填满
    remaining = (x == cfg.mask_token_id)
    if remaining.any():
        t = torch.ones((batch_size,), dtype=torch.long, device=device)
        logits = model(x, t)
        fill = logits.argmax(dim=-1)
        x[remaining] = fill[remaining]

    return x


def demo_train_step():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    model = DiscreteDiffusionTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    # 假设 x0 是 image tokenizer 输出的离散视觉token
    x0 = torch.randint(0, cfg.vocab_size, (8, cfg.seq_len), device=device)

    model.train()
    loss = diffusion_loss(model, x0)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"train loss: {loss.item():.4f}")


def demo_sample():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config()
    model = DiscreteDiffusionTransformer(cfg).to(device)

    # 实际使用中应先训练好，这里只是展示接口
    model.eval()
    samples = sample(model, batch_size=2)
    print("sampled token shape:", samples.shape)
    print(samples[0, :20])


if __name__ == "__main__":
    demo_train_step()
    demo_sample()