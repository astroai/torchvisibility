"""An image of the sky, as a telescope sees it before anybody has cleaned it.

    python examples/image.py observation.ms --field 0 --pixels 512 --device cuda --out image.png

The visibilities of a source with the flux S in the direction (l, m, n) are S * exp(2i * pi * (u*l + v*m + w*(n - 1))), with
u, v and w in wavelengths. So an image is the sum of all visibilities times the same with a minus. This adds them up on a
grid first, and leaves w out, which is right for small images.
"""

import argparse

import torch
import torchvisibility as tv

SPEED_OF_LIGHT = 299792458.0
ARCSECOND = torch.pi / 180 / 3600


def batches(part, rows, quantities, size=8192, device=None):
    """Read some rows after the others, so that observations of any size fit into memory."""
    for start in range(0, len(rows), size):
        yield part.read(rows[start : start + size], quantities=quantities, device=device)


def rows_of(part, field):
    """All rows, or those of one field."""
    if field is None:
        return torch.arange(len(part))
    return torch.nonzero(part.read(quantities=["field"])["field"] == field).flatten()


def sharpest(part, rows):
    """The size of a pixel, in radians, with which the longest baseline has three of them for a wave."""
    # Version 4 has rows without a measurement, and nothing but NaN in them.
    longest = max(batch["uvw"][:, :2].nan_to_num().norm(dim=1).max() for batch in batches(part, rows, ["uvw"], 1 << 20))
    return float(SPEED_OF_LIGHT / part.frequencies.max() / longest / 3)


def dirty_image(part, field=None, pixels=512, cell=None, device="cpu"):
    """The sum of all polarizations that measure intensity, in the units of the visibilities, and the size of a pixel.

    North is where the first index grows, and east is where the second one gets smaller, as on maps of the sky.
    """
    rows = rows_of(part, field)
    cell = cell or sharpest(part, rows)
    wanted = [i for i, name in enumerate(part.polarizations) if name in ("I", "XX", "YY", "RR", "LL")]
    waves = part.frequencies.to(device) / SPEED_OF_LIGHT
    grid = torch.zeros(pixels * pixels, dtype=torch.complex128, device=device)
    total = 0.0
    for batch in batches(part, rows, ["vis", "flags", "weights", "uvw"], device=device):
        weights = torch.where(batch["flags"], 0, batch["weights"])[..., wanted]
        vis = torch.where(weights > 0, batch["vis"][..., wanted] * weights, 0).sum(2)
        # Which place of the grid each row has in each channel.
        u, v = (torch.round(batch["uvw"][:, i, None] * waves * pixels * cell).long() for i in (0, 1))
        is_inside = (u.abs() < pixels // 2) & (v.abs() < pixels // 2)
        place = v % pixels * pixels + -u % pixels
        grid.index_add_(0, place[is_inside], vis[is_inside].to(grid.dtype))
        total += weights.sum(2)[is_inside].sum().item()
    image = torch.fft.fftshift(torch.fft.fft2(grid.view(pixels, pixels))).real
    return image / total, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("observation")
    parser.add_argument("--part", type=int, default=0, help="which frequencies")
    parser.add_argument("--field", type=int, help="the place of a field in observation.field_names")
    parser.add_argument("--pixels", type=int, default=512)
    parser.add_argument("--cell", type=float, help="the size of a pixel in arcseconds")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", help="a picture, which matplotlib writes")
    options = parser.parse_args()

    part = tv.open(options.observation).parts[options.part]
    cell = options.cell and options.cell * ARCSECOND
    image, cell = dirty_image(part, options.field, options.pixels, cell, options.device)
    peak = divmod(int(image.argmax()), options.pixels)
    north, east = ((peak[0] - options.pixels // 2) * cell, (options.pixels // 2 - peak[1]) * cell)
    print(f"{cell / ARCSECOND:.3g} arcseconds for a pixel, and {image.std():.3g} from one to another")
    print(
        f"the brightest has {image.max():.3g}, {north / ARCSECOND:.3g} north and {east / ARCSECOND:.3g} east of the centre"
    )
    if options.out:
        import matplotlib.pyplot as plt

        plt.imsave(options.out, image.cpu(), origin="lower", cmap="inferno")


if __name__ == "__main__":
    main()
