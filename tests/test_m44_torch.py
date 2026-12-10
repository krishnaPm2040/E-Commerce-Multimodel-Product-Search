"""M4.4 test that needs torch: fine-tuned weights saved by the training code load back exactly."""
import pytest

torch = pytest.importorskip("torch")

from src.embed import load_checkpoint  # noqa: E402
from src.tiny_clip import TinyClip  # noqa: E402
from src.train_clip import TrainConfig, save_checkpoint  # noqa: E402


def test_checkpoint_from_training_loads_into_a_fresh_model(tmp_path):
    torch.manual_seed(0)
    trained = TinyClip()
    save_checkpoint(trained, TrainConfig(), tmp_path / "best.pt", epoch=2, metrics={"val_loss": 0.5, "name": "x"})
    torch.manual_seed(1)
    fresh = TinyClip()
    assert not torch.equal(fresh.visual.weight, trained.visual.weight)
    metrics = load_checkpoint(fresh, tmp_path / "best.pt")
    assert metrics["val_loss"] == 0.5
    for (name, a), (_, b) in zip(trained.state_dict().items(), fresh.state_dict().items()):
        assert torch.equal(a, b), name


def test_a_plain_state_dict_file_also_loads(tmp_path):
    torch.manual_seed(0)
    trained = TinyClip()
    torch.save(trained.state_dict(), tmp_path / "plain.pt")
    fresh = TinyClip()
    assert load_checkpoint(fresh, tmp_path / "plain.pt") == {}
    assert torch.equal(fresh.visual.weight, trained.visual.weight)
