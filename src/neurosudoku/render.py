"""Visual Sudoku boards made of handwritten MNIST digits.

A board image is 272x272 pixels: a 2-pixel grid line, then 9 tiles of 28x28
pixels separated by 2-pixel lines.  Like MNIST, ink is bright (1.0) on a dark
background (0.0).  Every clue is drawn with a *different* handwritten sample of
its digit taken from the MNIST **test** split, which the CNN never sees during
training.  Blank cells are empty.  Gaussian pixel noise simulates a poor scan.
"""

import numpy as np

TILE = 28
GAP = 2
SIZE = GAP + 9 * (TILE + GAP)  # 272


def tile_origin(r, c):
    return GAP + r * (TILE + GAP), GAP + c * (TILE + GAP)


class DigitBank:
    """Handwritten digit images grouped by label (1..9)."""

    def __init__(self, images, labels):
        images = np.asarray(images, dtype=np.float32)
        if images.max() > 1.0:
            images = images / 255.0
        labels = np.asarray(labels)
        self.by_label = {d: images[labels == d] for d in range(1, 10)}

    @classmethod
    def mnist(cls, root="data", train=False):
        from torchvision.datasets import MNIST
        try:
            ds = MNIST(root=root, train=train, download=True)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load MNIST from {root!r} (download={True}, train={train}). "
                "The board renderer samples handwritten digits from the MNIST "
                "test split; on first run it must download ~10 MB from the "
                "official source. Check your network and retry, or pre-place "
                f"the files under {root}/MNIST/raw/ and re-run. Original error: {exc}") from exc
        return cls(ds.data.numpy(), ds.targets.numpy())

    def sample(self, d, rng):
        pool = self.by_label[d]
        return pool[rng.integers(len(pool))]


def render_board(puzzle, bank, rng, noise=0.0):
    """Draw ``puzzle`` (9x9, 0 = blank). Returns a float32 image in [0, 1]."""
    img = np.zeros((SIZE, SIZE), dtype=np.float32)
    for k in range(10):
        p = k * (TILE + GAP)
        img[p:p + GAP, :] = 1.0
        img[:, p:p + GAP] = 1.0
    for r in range(9):
        for c in range(9):
            if puzzle[r][c]:
                y, x = tile_origin(r, c)
                img[y:y + TILE, x:x + TILE] = bank.sample(puzzle[r][c], rng)
    if noise > 0:
        img = np.clip(img + rng.normal(0.0, noise, img.shape).astype(np.float32), 0.0, 1.0)
    return img


def extract_tiles(img):
    """Cut a board image into its 81 cell images, shape (81, 28, 28), row-major."""
    tiles = np.empty((81, TILE, TILE), dtype=np.float32)
    for r in range(9):
        for c in range(9):
            y, x = tile_origin(r, c)
            tiles[9 * r + c] = img[y:y + TILE, x:x + TILE]
    return tiles
