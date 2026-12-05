import numpy as np
import torch

import models as M


def test_watch_network_size_and_field_of_view():
    cfg = M.CONFIGS['watch']
    net = M.Encoder(cfg, M.IN_CHANNELS, 8)
    assert sum(p.numel() for k, p in net.named_parameters() if k not in ('W', 'logs')) == 77_760   # the paper's 77.8k
    assert M.receptive_field(cfg) / 20 == 1.6   # seconds of motion one output feature sees


def test_augmentation_is_repeatable_and_rotation_keeps_lengths():
    cfg = dict(M.CONFIGS['earbud_rot45'], tempo=0.0, noise=0.0)
    x = torch.randn(4, 100, 6, device=M.DEV)
    a = M.augment(x, cfg, torch.Generator(device=M.DEV).manual_seed(7))
    b = M.augment(x, cfg, torch.Generator(device=M.DEV).manual_seed(7))
    assert torch.equal(a, b)
    # A rotation turns each 3-axis signal but leaves its length alone.
    torch.testing.assert_close(a[..., :3].norm(dim=2), x[..., :3].norm(dim=2))
    torch.testing.assert_close(a[..., 3:].norm(dim=2), x[..., 3:].norm(dim=2))


def test_a_short_training_run_separates_two_easy_exercises(tmp_path):
    # Exercise 0 is still with gravity on x. Exercise 1 shakes on every channel.
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.05, (128, 100, 6)).astype(np.float32)
    y = np.arange(128) % 2
    X[y == 0, :, 0] += 1.0
    X[y == 1] += np.sin(np.linspace(0, 20, 100))[None, :, None].astype(np.float32)
    cfg = dict(M.CONFIGS['watch'], epochs=4, batch=32)
    net, acc = M.train_encoder(cfg, torch.tensor(X, device=M.DEV), np.arange(96), np.arange(96, 128), y, 2, seed=0)
    assert acc > 0.9
    # Saving and loading gives back the same summaries.
    path = tmp_path / 'watch.pt'
    net.save(path)
    np.testing.assert_allclose(M.Trained.load(path).embed(X[:8]), net.embed(X[:8]), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(net.embed(X[:8]), axis=1), 1.0, atol=1e-5)
