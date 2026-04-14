import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy


# -------------------------
# 1) init / cleanup
# -------------------------
def setup():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, local_rank, device


def cleanup():
    dist.destroy_process_group()


# -------------------------
# 2) dummy dataset
# -------------------------
class RandomSequenceDataset(Dataset):
    def __init__(self, n_samples=10000, seq_len=32, in_dim=128, n_classes=10):
        self.x = torch.randn(n_samples, seq_len, in_dim)
        self.y = torch.randint(0, n_classes, (n_samples,))

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# -------------------------
# 3) model
# -------------------------
class MLPBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = self.fc2(self.act(self.fc1(x)))
        return self.norm(x + h)


class ToyClassifier(nn.Module):
    def __init__(self, in_dim=128, d_model=256, n_blocks=6, n_classes=10):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([MLPBlock(d_model) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: [B, T, in_dim]
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = x.mean(dim=1)          # global average pooling
        return self.head(x)


def build_fsdp_model(device):
    model = ToyClassifier().to(device)

    # 1D data-parallel mesh
    world_size = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world_size,))

    # optional mixed precision
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        output_dtype=torch.float32,
    )

    # bottom-up: shard each block first
    for blk in model.blocks:
        fully_shard(
            blk,
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=True,
        )

    # shard root module last
    fully_shard(
        model,
        mesh=mesh,
        mp_policy=mp_policy,
        reshard_after_forward=True,
    )

    return model


# -------------------------
# 4) training loop
# -------------------------
def train():
    rank, local_rank, device = setup()
    torch.manual_seed(42 + rank)

    dataset = RandomSequenceDataset()
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        drop_last=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )

    model = build_fsdp_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    epochs = 3
    model.train()

    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        running_loss = 0.0

        for step, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = criterion(logits.float(), y)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if step % 50 == 0 and rank == 0:
                print(
                    f"[epoch={epoch} step={step}] "
                    f"loss={loss.item():.4f}"
                )

        # average loss across ranks for logging
        loss_tensor = torch.tensor(running_loss, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss = loss_tensor.item() / dist.get_world_size()

        if rank == 0:
            print(f"Epoch {epoch} total_loss_per_rank_avg = {avg_loss:.4f}")

    cleanup()


if __name__ == "__main__":
    train()