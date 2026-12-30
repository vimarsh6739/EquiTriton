"""Check direct kernels against e3nn's recurrence and PyTorch autograd."""

import pytest
import torch
from e3nn.o3 import spherical_harmonics

from equitriton.sph_harm.direct import (
    TritonSphericalHarmonic,
    triton_spherical_harmonic,
)
from equitriton.sph_harm.direct.utils import _get_autograd_func

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DIRECT_ORDERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def _oracle(coords, orders, seed):
    x = coords.detach().cpu().double().requires_grad_()
    y = spherical_harmonics(
        sorted(orders), x, normalize=False, normalization="component"
    )
    # Order zero may be the only output and has no dependency on x.
    (grad,) = torch.autograd.grad(y + 0 * x[..., :1], x, seed.cpu().double())
    return y.detach(), grad


def _check(actual, expected):
    assert actual.shape == expected.shape
    diff = actual.detach().cpu().double() - expected
    # Triton materializes the polynomial constants at FP32 even for FP64 x.
    assert diff.norm() <= 2e-6 * expected.norm()
    assert diff.abs().max() <= 6e-6 * expected.abs().max()


@pytest.mark.parametrize("order", DIRECT_ORDERS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_vjp(order, dtype):
    rng = torch.Generator().manual_seed(6739 + order)
    coords = torch.randn(3, 47, 3, generator=rng, dtype=dtype).cuda().requires_grad_()
    original = coords.detach().clone()
    seed = torch.randn(3, 47, 2 * order + 1, 2, generator=rng, dtype=dtype).cuda()[
        ..., 1
    ]
    incoming = seed.clone()
    expected, dx = _oracle(coords, [order], seed)
    for out in (
        _get_autograd_func(order).apply(coords),
        triton_spherical_harmonic(order, coords),
    ):
        _check(out, expected)
        (grad,) = torch.autograd.grad(out, coords, seed, retain_graph=True)
        _check(grad, dx)
        (zero,) = torch.autograd.grad(out, coords, torch.zeros_like(out))
        assert torch.count_nonzero(zero) == 0
        assert torch.equal(seed, incoming)
        assert torch.equal(coords, original)
        _check(out, expected)


@pytest.mark.parametrize("order", range(4, 11))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_direct_narrow_powers(order, dtype):
    # Unit coordinates keep high powers in range and exercise cancellation
    # between large terms. Use the actual rounded inputs for the oracle.
    gen = torch.Generator().manual_seed(827 + order)
    xyz = torch.randn(259, 3, generator=gen)
    xyz = torch.nn.functional.normalize(xyz, dim=-1)
    coords = xyz.to(device="cuda", dtype=dtype).requires_grad_()
    seed = torch.randn(259, 2 * order + 1, generator=gen).to(coords)
    original = coords.detach().clone(), seed.clone()
    y, dx = _oracle(coords, [order], seed)
    out = _get_autograd_func(order).apply(coords)
    (grad,) = torch.autograd.grad(out, coords, seed, retain_graph=True)
    (zero,) = torch.autograd.grad(out, coords, torch.zeros_like(seed))
    assert torch.count_nonzero(zero) == 0
    assert torch.equal(coords, original[0]) and torch.equal(seed, original[1])
    limit = 0.004 if dtype == torch.bfloat16 else 0.0005
    for actual, expected in ((out, y), (grad, dx)):
        assert actual.dtype == dtype
        diff = actual.detach().cpu().double() - expected
        assert diff.norm() <= limit * expected.norm()
        assert diff.abs().max() <= 4 * limit * expected.abs().max()


def test_multiple_orders_accumulate():
    # Keep another call alive so class-level state cannot mask layout bugs.
    coords = torch.linspace(-0.9, 0.8, 67 * 3, device="cuda").reshape(67, 3)
    coords.requires_grad_()
    orders = [1, 1]
    out = TritonSphericalHarmonic.apply(orders, coords)
    other = TritonSphericalHarmonic.apply(1, coords, None)
    seed = torch.linspace(-1, 2, out.numel(), device="cuda").view_as(out)
    saved = seed.clone()
    expected, dx = _oracle(coords, orders, seed)
    _check(out, expected)
    _check(torch.autograd.grad(out, coords, seed)[0], dx)
    assert torch.equal(seed, saved)
    _, other_dx = _oracle(coords, [1], torch.ones_like(other))
    _check(torch.autograd.grad(other.sum(), coords)[0], other_dx)


@pytest.mark.parametrize("order", [n for n in DIRECT_ORDERS if n != 1])
def test_packed_output(order):
    # The first-order standalone binding has no output_tensor argument.
    rng = torch.Generator().manual_seed(15)
    coords = torch.rand(65, 3, 2, generator=rng).cuda()[..., 0].requires_grad_()
    width = 2 * order + 1
    buf = torch.full((65, width + 5), 7.0, device="cuda")
    seed = torch.randn(buf.shape, generator=rng).cuda()
    saved_seed = seed.clone()
    output = _get_autograd_func(order).apply(coords, buf, None, 32, 2)
    assert output.data_ptr() == buf.data_ptr()
    assert (buf[:, :2] == 7.0).all() and (buf[:, 2 + width :] == 7.0).all()
    expected, dx = _oracle(coords, [order], seed[:, 2 : 2 + width])
    _check(buf[:, 2 : 2 + width], expected)
    _check(torch.autograd.grad(output, coords, seed)[0], dx)
    assert torch.equal(saved_seed, seed)


def test_eighth_order_y_axis():
    # The symbolic source uses y**8 for VAR11. Duplicating VAR12 (y**7)
    # breaks parity even though the old PyTorch mirror makes the same typo.
    coords = torch.tensor([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], device="cuda")
    coords.requires_grad_()
    out = triton_spherical_harmonic(8, coords)
    assert torch.equal(out[0], out[1])
    seed = torch.zeros_like(out)
    seed[:, 8] = 1
    expected, dx = _oracle(coords, [8], seed)
    _check(out, expected)
    _check(torch.autograd.grad(out, coords, seed)[0], dx)


def test_mixed_high_orders():
    rng = torch.Generator().manual_seed(121)
    coords = torch.rand(127, 3, generator=rng).cuda().requires_grad_()
    orders = [10, 1, 0, 8, 2, 10]
    out = triton_spherical_harmonic(orders, coords)
    seed = torch.randn(out.shape, generator=rng).cuda()
    saved_seed = seed.clone()
    expected, dx = _oracle(coords, orders, seed)
    _check(out, expected)
    _check(torch.autograd.grad(out, coords, seed, retain_graph=True)[0], dx)
    assert torch.equal(seed, saved_seed)
    (zero,) = torch.autograd.grad(out, coords, torch.zeros_like(seed))
    assert torch.count_nonzero(zero) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fused_second_order(dtype):
    from equitriton.sph_harm.direct.special import (
        FusedSecondOrderSphericalHarmonic,
        joint_second_order_bwd,
    )
    from equitriton.utils import calculate_lastdim_num_blocks

    rng = torch.Generator().manual_seed(101)
    coords = torch.randn(5, 53, 3, generator=rng, dtype=dtype).cuda().requires_grad_()
    saved = coords.detach().clone()
    out = FusedSecondOrderSphericalHarmonic.apply(coords, None, 32)
    seed = torch.randn(out.shape, generator=rng, dtype=dtype).cuda()
    incoming = seed.clone()
    expected, dx = _oracle(coords, [0, 1, 2], seed)
    _check(out, expected)
    _check(torch.autograd.grad(out, coords, seed, retain_graph=True)[0], dx)
    (zero,) = torch.autograd.grad(out, coords, torch.zeros_like(seed))
    assert torch.count_nonzero(zero) == 0
    # Unlike a single-order kernel, this raw backward promises overwrite.
    buffer = torch.full_like(coords, float("nan"))
    grid = (calculate_lastdim_num_blocks(coords, 32),)
    joint_second_order_bwd[grid](coords, buffer, seed, 32, coords.numel(), seed.numel())
    _check(buffer, dx)
    assert torch.equal(coords, saved) and torch.equal(seed, incoming)
    _check(out, expected)


@pytest.mark.parametrize(
    "shape, block, programs",
    [((1, 3), 64, 1), ((8, 8, 3), 64, 1), ((3, 47, 3), 32, 5), ((4099, 3), 64, 65)],
)
def test_packed_grid(shape, block, programs):
    from equitriton.utils import calculate_lastdim_num_blocks

    coords = torch.empty(shape)
    assert calculate_lastdim_num_blocks(coords, block) == programs


def test_tuned_tiles_preserve_prefilled_gradients_and_seed():
    from equitriton.sph_harm._tuning import ROW_TILES, reverse
    from equitriton.sph_harm.direct.y_2 import second_order_bwd, second_order_fwd

    coords = torch.linspace(-0.8, 1, 1027 * 3, device="cuda").reshape(1027, 3)
    for offset in (0, 2):
        seed = torch.randn(1027, 7, device="cuda")
        old = seed.clone()
        _, expected = _oracle(coords, [2], seed[:, offset : offset + 5])
        grad = torch.full_like(coords, 0.25)
        for i in (1, 2):
            second_order_bwd.run_tuned(
                coords, grad, seed, zeroed=False, col_offset=offset
            )
            _check(grad, 0.25 + i * expected)
            assert torch.equal(seed, old)
    tuned = reverse(second_order_fwd, (), "block_size")
    assert len(tuned.configs_timings) == len(ROW_TILES)
    # Raw dispatch continues to honor the caller's fixed arguments.
    grad.zero_()
    second_order_bwd[(33,)](
        coords, grad, seed, 32, coords.numel(), seed.numel(), 2, 7, zeroed=True
    )
    _check(grad, expected)
