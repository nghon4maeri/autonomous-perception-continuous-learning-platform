"""Check that distributed data parallel works between the workers of a TrainJob (gloo, CPU).

Started by torchrun on every worker. Each worker takes its own shard of one synthetic batch; the averaged gradient must
equal the gradient one process computes on the whole batch, and after a few steps all workers must hold the same
weights. This shows the mechanism only: on one laptop, two workers are not faster than one.
"""

from __future__ import annotations

import socket
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

BATCH = 64
STEPS = 5
TIMEOUT = timedelta(seconds=120)


def _model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))


def _batch(step: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1000 + step)
    x = torch.randn(BATCH, 8, generator=gen)
    return x, x.sum(dim=1, keepdim=True).sin()


def _flat(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.detach().flatten() for t in tensors])


def check(rank: int, world: int) -> None:
    """Raise RuntimeError unless the workers train as one process would. Needs an initialised process group."""
    if BATCH % world:
        raise RuntimeError(f"{world} workers cannot split a batch of {BATCH} evenly")
    single, parallel = _model(), DistributedDataParallel(_model())
    optimisers = [torch.optim.SGD(m.parameters(), lr=0.1) for m in (single, parallel)]
    for step in range(STEPS):
        x, y = _batch(step)
        for model, opt, part in zip((single, parallel), optimisers, (slice(None), slice(rank, None, world)), strict=True):
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(x[part]), y[part]).backward()
        expected, got = (_flat([p.grad for p in m.parameters()]) for m in (single, parallel))
        if not torch.allclose(expected, got, atol=1e-6):
            raise RuntimeError(f"step {step}: gradient differs from one process by {(expected - got).abs().max():.2e}")
        for opt in optimisers:
            opt.step()
    weights = _flat(list(parallel.parameters()))
    everyone = [torch.empty_like(weights) for _ in range(world)]
    dist.all_gather(everyone, weights)
    if not all(torch.equal(w, everyone[0]) for w in everyone):
        raise RuntimeError("the workers ended with different weights")


def main() -> None:
    dist.init_process_group("gloo", timeout=TIMEOUT)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world < 2:
            raise RuntimeError("only one worker: nothing distributed was checked")
        check(rank, world)
        print(f"OK: worker {rank} of {world} on {socket.gethostname()}, {STEPS} steps, same gradients as one process")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
