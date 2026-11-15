"""CWD-independent model loading and a clear error when MNIST is missing."""
import os

import pytest

from neurosudoku.perception import CellReader, DEFAULT_PATH

torch = pytest.importorskip("torch")  # noqa: F841


def test_default_model_path_is_absolute_and_exists():
    assert os.path.isabs(DEFAULT_PATH)
    assert os.path.exists(DEFAULT_PATH)


def test_cell_reader_loads_from_other_cwd(tmp_path):
    reader = CellReader()
    assert reader.probs.__name__ == "probs"
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)  # not the repo root
        assert CellReader().temperature > 0
    finally:
        os.chdir(cwd)


def test_missing_checkpoint_gives_helpful_error():
    with pytest.raises(FileNotFoundError, match="train_cnn"):
        CellReader("/nonexistent/digit_cnn.pt")


def test_mnist_failure_is_explained(monkeypatch):
    import torchvision.datasets

    def boom(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr(torchvision.datasets, "MNIST", boom)
    from neurosudoku.render import DigitBank
    with pytest.raises(RuntimeError, match="MNIST"):
        DigitBank.mnist(root="/tmp/nowhere", train=False)
