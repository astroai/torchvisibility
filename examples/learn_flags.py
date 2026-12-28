"""Teach a small network to find what somebody has flagged, such as the signals of transmitters on the Earth.

    python examples/learn_flags.py observation.ms --steps 500 --workers 4 --device cuda

It sees pictures of single baselines: some times after the others, and all channels. A Measurement Set mostly has all
baselines of a time next to each other, so the rows of a picture lie far apart in the file. One read gets all of them.
"""

import argparse

import torch
import torchvisibility as tv
from torch import nn


class Pictures(torch.utils.data.Dataset):
    """Pictures with the shape (parts of the numbers, times, channels), and the flags of each place."""

    def __init__(self, part, times=32):
        self.part = part
        row = part.read(quantities=["antenna1", "antenna2", "time"])
        pair = row["antenna1"] * 100_000 + row["antenna2"]
        # The rows of each baseline, in the order of the times.
        by_time = torch.argsort(row["time"], stable=True)
        rows = by_time[torch.argsort(pair[by_time], stable=True)]
        lengths = torch.unique(pair, return_counts=True)[1].tolist()
        self.rows = [some for all in rows.split(lengths) for some in all.split(times) if len(some) == times]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        # Every process of a loader does this for itself, and one thread is enough for so few numbers.
        found = self.part.read(self.rows[i], quantities=["vis", "flags"], threads=1)
        vis = torch.view_as_real(found["vis"]).nan_to_num().flatten(2).permute(2, 0, 1)
        flags = found["flags"].any(2)
        # Transmitters are far brighter than everything else.
        return torch.asinh(vis / vis.abs().mean().clamp(min=1e-9)), flags.float()


def network(inputs):
    layers = [nn.Conv2d(inputs, 16, 5, padding=2), nn.GELU(), nn.Conv2d(16, 16, 5, padding=2), nn.GELU()]
    return nn.Sequential(nn.BatchNorm2d(inputs), *layers, nn.Conv2d(16, 1, 1), nn.Flatten(1, 2))


def learn(part, steps=200, batch=8, workers=0, device="cpu"):
    """The network, and how wrong it was in each step."""
    pictures = Pictures(part)
    order = torch.utils.data.RandomSampler(pictures, replacement=True, num_samples=steps * batch)
    loader = torch.utils.data.DataLoader(pictures, batch, sampler=order, num_workers=workers)
    model = network(4 * len(part.polarizations) // 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    losses = []
    for vis, flags in loader:
        loss = nn.functional.binary_cross_entropy_with_logits(model(vis.to(device)), flags.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("observation")
    parser.add_argument("--part", type=int, default=0, help="which frequencies")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()

    part = tv.open(options.observation).parts[options.part]
    _, losses = learn(part, options.steps, workers=options.workers, device=options.device)
    tenth = max(len(losses) // 10, 1)
    for start in range(0, len(losses), tenth):
        some = losses[start : start + tenth]
        print(f"step {start:5}: {sum(some) / len(some):.4f}")


if __name__ == "__main__":
    main()
