"""Verify observation geometry and independently exercised CPU and CUDA paths."""

import math

import pytest

torch = pytest.importorskip("torch")

from aer.render import HFOV_DEG, render  # noqa: E402


def _room(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    # 5 m end wall, two doors at y=±1.26 m, red on the left, no obstruction.
    scene = torch.tensor(
        [5, 3, 3.3, 1.26, -1.26, 1.1, 2.35, 1, 2.2, 0.54, 0.35, 0.4, 0, 0.7, 0.8, 0.3, 0.1, 0.9]
    ).repeat(n, 1)
    state = torch.zeros((n, 12))
    state[:, 2] = 1.175
    return scene, state


def _red(frame: torch.Tensor) -> torch.Tensor:
    r, g, b = frame.float()
    return (r > 2.5 * g) & (r > 2.5 * b)


def test_physical_door_projection_and_color_swap() -> None:
    """Door centres project to their calibrated pixel and swapping paint leaves the room fixed."""
    scene, state = _room(2)
    scene[1, 7] = 0
    width = 97
    im = render(scene, state, 65, width)
    assert im.shape == (2, 3, 65, width) and im.dtype == torch.uint8
    focal = 0.5 * width / math.tan(math.radians(HFOV_DEG / 2))
    for i, y in enumerate((1.26, -1.26)):
        red = _red(im[i])
        column = torch.where(red)[1].float().mean()
        assert abs(column - (width // 2 - focal * y / 5.0)) < 0.55
        assert red[32, round(width // 2 - focal * y / 5.0)]
    same = ~(_red(im[0]) | _red(im[1]))
    torch.testing.assert_close(im[0, :, same], im[1, :, same])


def test_occlusion_and_hidden_velocity() -> None:
    """Cabinet hides one door until passed, and no state-dependent pixels encode velocity."""
    scene, state = _room(5)
    scene[1:4, 12] = 2.1
    state[2:4, 0] = 3.0
    scene[3, 12] = 0.0
    state[4, 3:6] = torch.tensor([5.0, 4.0, 3.0])
    state[4, 9:12] = torch.tensor([0.2, 0.5, -2.0])
    im = render(scene, state)
    assert _red(im[0]).sum() > 100
    assert not _red(im[1]).any()
    assert _red(im[2]).sum() > _red(im[0]).sum()
    torch.testing.assert_close(im[2], im[3])
    torch.testing.assert_close(im[0], im[4])


def test_body_rotation_moves_projection() -> None:
    """Positive yaw faces the left door, positive pitch rotates downwards."""
    scene, state = _room(3)
    state[1:, 8] = math.atan2(1.26, 5)
    state[2, 7] = 0.12
    im = render(scene, state, 65, 97)
    assert not _red(im[0])[32, 48]
    assert _red(im[1])[32, 48]
    rows = [torch.where(_red(frame))[0].float().mean() for frame in im]
    assert rows[1] - rows[2] > 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("cabinets", [1, 2, 3])
def test_triton_matches_torch(cabinets: int) -> None:
    """Odd pixel counts cover the masked tail of the last GPU block."""
    scene, state = _room(8)
    g = torch.Generator().manual_seed(2026)
    scene[:, 13:] = torch.rand((8, 5), generator=g)
    state[:, 6:9] = torch.rand((8, 3), generator=g) * 0.48 - 0.24
    scene[::2, 12] = 1.8
    if cabinets >= 2:
        second = torch.tensor([3.65, -0.85, 0.3, 1.1, 1.96]).repeat(8, 1)
        second[::3, 4] = 0
        scene = torch.cat((scene, second), dim=1)
    if cabinets >= 3:
        third = torch.tensor([1.15, 0.55, 0.20, 0.5, 1.4]).repeat(8, 1)
        scene = torch.cat((scene, third), dim=1)
    rgb = render(scene.cuda(), state.cuda(), 63, 97).cpu().float()
    ref = render(scene, state, 63, 97).float()
    # Small trig differences can move an edge through a pixel centre.
    difference = (rgb - ref).abs()
    assert difference.mean() < 0.05
    assert (difference > 1).float().mean() < 0.0005


def test_cabinet_position_and_height_do_not_affect_empty_room() -> None:
    """Moving a disabled cabinet must leave no shadow or appearance cue."""
    room, state = _room(6)
    room[:2, 9] = torch.tensor([-1.24, 1.24])
    room[2:, 11] = 1.0
    room[2:, 9] = torch.tensor([0.0, 0.0, 1.24, -1.24])
    room[2:, 12] = torch.tensor([1.48, 1.98, 1.98, 1.98])
    frames = render(room, state)
    torch.testing.assert_close(frames[0], frames[1])
    assert 0 < _red(frames[2]).sum() < _red(frames[0]).sum()
    assert not _red(frames[3]).any()
    assert not _red(frames[4]).any()
    torch.testing.assert_close(_red(frames[5]), _red(frames[0]))


def test_single_cabinet_in_either_slot_matches_legacy_scene() -> None:
    """An empty extra slot has no effect on any pixel, including floor shadows."""
    room, state = _room(3)
    room[:, 12] = torch.tensor([0.0, 1.9, 1.42])
    expected = render(room, state)
    dual = torch.cat((room, torch.zeros(3, 5)), dim=1)
    assert torch.equal(render(dual, state), expected)
    dual[:, 18:23] = room[:, 8:13]
    dual[:, 12] = 0
    assert torch.equal(render(dual, state), expected)


def test_nearest_cabinet_front_top_and_side() -> None:
    """Aim at three faces of a nearer cabinet, then exchange the two storage slots."""
    near, state = _room(3)
    near[:, 8:13] = torch.tensor([1.9, 0.28, 0.4, 0.4, 1.5])
    far = near.clone()
    far[:, 8:13] = torch.tensor([3.65, 0.17, 0.4, 1.2, 2.3])
    state[1, 2] = 2
    state[1, 7] = math.atan2(0.5, 1.9)
    state[2, 1] = -1
    state[2, 8] = math.atan2(0.88, 1.9)
    both = render(torch.cat((near, far[:, 8:13]), dim=1), state, 65, 97)
    swapped = render(torch.cat((far, near[:, 8:13]), dim=1), state, 65, 97)
    assert torch.equal(both, swapped)
    center = both[:, :, 32, 48]
    assert torch.equal(center, render(near, state, 65, 97)[:, :, 32, 48])
    assert (center != render(far, state, 65, 97)[:, :, 32, 48]).any(dim=1).all()


def test_floor_shadow_at_each_cabinet() -> None:
    """A floor point 15 cm in front of either box darkens independently."""
    room, state = _room(2)
    state[:, 1] = torch.tensor([-1.0, 1.0])
    state[:, 7] = math.atan2(1.175, 2)
    first = torch.tensor([2.5, -1.0, 0.35, 0.4, 1.8])
    second = torch.tensor([2.5, 1.0, 0.35, 0.4, 1.8])
    dual = torch.cat((room, second.repeat(2, 1)), dim=1)
    dual[:, 8:13] = first
    clear = render(room, state, 1, 1)
    shaded = render(dual, state, 1, 1)
    assert (shaded < clear).all()
    dual[0, 12] = dual[1, 22] = 0
    assert torch.equal(render(dual, state, 1, 1), clear)


def test_third_cabinet_is_visible_and_solid() -> None:
    """Compare a close third cabinet against its first-slot rendering and contact geometry."""
    from aer.task import contact

    room, state = _room(2)
    room[1, 12] = 2.1
    triple = torch.cat((room, torch.zeros(2, 10)), dim=1)
    triple[1, 23:] = room[1, 8:13]
    triple[1, 12] = 0
    assert torch.equal(render(room, state), render(triple, state))
    centre = torch.tensor([[[2.2, 0.54, 1.2], [2.2, 0.54, 1.2]]])
    assert contact(triple.numpy(), centre.numpy()).tolist() == [[False, True]]
    # The third cabinet is nearest, regardless of storage order.
    state[:, 8] = math.atan2(0.54, 2.2)
    triple[:, 8:13] = torch.tensor([4.1, 0.65, 0.20, 1.0, 2.25])
    triple[:, 18:23] = torch.tensor([3.2, 0.7, 0.22, 0.9, 1.6])
    padded = torch.cat((triple, torch.zeros(2, 5)), dim=1)
    padded[:, 28:] = triple[:, 8:13]
    padded[:, 8:13] = triple[:, 23:]
    padded[:, 23:28] = 0
    assert torch.equal(render(triple, state), render(padded, state))
    assert torch.equal(render(triple, state, 1, 1)[1], render(room, state, 1, 1)[1])
    with pytest.raises(ValueError, match="scene"):
        render(triple[:, :-1], state)
    with pytest.raises(ValueError, match="scene"):
        contact(triple[:, :-1].numpy(), centre.numpy())
