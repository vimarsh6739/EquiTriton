"""Cumulative harmonics with independently active coordinate pointers."""

import pytest
import torch
from e3nn.o3._spherical_harmonics import _spherical_harmonics

from equitriton.sph_harm import SphericalHarmonics, bindings

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
ORDERS = [1, 2, 3, 4]


def _check(actual, expected):
    assert actual.shape == expected.shape
    diff = actual.detach().cpu().double() - expected
    assert diff.norm() <= 1e-6 * expected.norm()
    assert diff.abs().max() <= 4e-6 * expected.abs().max()


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("bits", range(1, 8))
def test_active_axes(order, bits):
    rng = torch.Generator().manual_seed(997 + bits)
    x = torch.randn(263, 1, 3, 3, generator=rng).cuda()
    xyz = [
        v.detach().requires_grad_(bool(bits & (1 << i)))
        for i, v in enumerate(x.unbind(-1))
    ]
    original = x.clone()
    active = [v for v in xyz if v.requires_grad]
    oracle = [v.detach().cpu().double().requires_grad_(v.requires_grad) for v in xyz]
    mask = torch.arange(263, device="cuda") % 3 != 1
    expected = _spherical_harmonics(order, *oracle)[mask.cpu()]
    func = getattr(bindings, bindings.__all__[order - 1])
    out = func.apply(*xyz, mask)
    _check(out, expected.detach())
    seed = torch.randn(*out.shape, 2, generator=rng).cuda()[..., 1]
    incoming = seed.clone()
    grads = torch.autograd.grad(out, active, seed, retain_graph=True)
    refs = torch.autograd.grad(
        expected, [v for v in oracle if v.requires_grad], seed.cpu().double()
    )
    for grad, ref in zip(grads, refs, strict=True):
        _check(grad, ref)
        assert torch.count_nonzero(grad[~mask]) == 0
    for grad in torch.autograd.grad(out, active, torch.zeros_like(out)):
        assert torch.count_nonzero(grad) == 0
    assert torch.equal(x, original) and torch.equal(seed, incoming)
    _check(out, expected.detach())


@pytest.mark.parametrize("order", ORDERS)
def test_padded_module(order):
    x = torch.linspace(-1, 1, 521 * 3, dtype=torch.float64, device="cuda").reshape(
        -1, 3
    )
    x.requires_grad_()
    ref = x.detach().cpu().requires_grad_()
    out = SphericalHarmonics(order, pad_tensors=True)(x)
    expected = _spherical_harmonics(order, *ref.unbind(-1))
    _check(out, expected.detach())
    # An expanded gradient also needs materializing as dense columns.
    _check(
        torch.autograd.grad(out.sum(), x)[0],
        torch.autograd.grad(expected.sum(), ref)[0],
    )


@pytest.mark.parametrize("order", ORDERS[1:])
def test_second_order_seeds(order):
    # The old formula interchanged 2,2 and 2,3. Ones cannot distinguish them.
    x = torch.tensor([[0.5, -0.25, 1.0], [-0.25, 0.75, 0.125]], device="cuda")
    x.requires_grad_()
    ref = x.detach().cpu().double().requires_grad_()
    out = SphericalHarmonics(order, pad_tensors=False)(x)
    expected = _spherical_harmonics(order, *ref.unbind(-1))
    for column in (6, 7):
        seed = torch.zeros_like(out)
        seed[:, column] = 1
        actual = torch.autograd.grad(out, x, seed, retain_graph=True)[0]
        dx = torch.autograd.grad(expected, ref, seed.cpu().double(), retain_graph=True)[
            0
        ]
        _check(actual, dx)


def test_fourth_order_raw_overwrite():
    from equitriton.sph_harm.triton_kernels import _triton_fourth_order_bwd

    coords = torch.linspace(-0.8, 1.0, 43 * 3, device="cuda").view(43, 3)
    x = coords.detach().cpu().double().requires_grad_()
    expected = _spherical_harmonics(4, *x.unbind(-1))
    seed = torch.linspace(-1.0, 0.7, expected.numel(), device="cuda").view_as(expected)
    (dx,) = torch.autograd.grad(expected, x, seed.cpu().double())
    xyz = [a.contiguous() for a in coords.unbind(-1)]
    grad = [torch.full_like(a, float("nan")) for a in xyz]
    seeds = {
        f"g_{l}_{m}_ptr": seed[:, l * l + m].contiguous()
        for l in range(1, 5)
        for m in range(2 * l + 1)
    }
    _triton_fourth_order_bwd[(1,)](
        *xyz, *grad, **seeds, BLOCK_SIZE=256, vector_length=43
    )
    _check(torch.stack(grad, -1), dx)
    assert torch.equal(torch.stack(list(seeds.values()), -1), seed[:, 1:])


def test_tuned_partial_axes():
    from equitriton.sph_harm._tuning import ROW_TILES, reverse
    from equitriton.sph_harm.triton_kernels import _triton_second_order_fwd

    x, y, z = torch.randn(3, 1031, device="cuda")
    x.requires_grad_()
    z.requires_grad_()
    func = bindings.SecondOrderSphericalHarmonics
    out = func.apply(x, y, z, None)
    seed = torch.randn_like(out)
    old = seed.clone()
    expected = _spherical_harmonics(2, x.double(), y.double(), z.double())
    dx, dz = torch.autograd.grad(out, (x, z), seed)
    dx_ref, dz_ref = torch.autograd.grad(expected, (x, z), seed.double())
    _check(dx, dx_ref.double().cpu())
    _check(dz, dz_ref.double().cpu())
    assert torch.equal(seed, old)
    primal = _triton_second_order_fwd
    tuned = reverse(primal, (primal.arg_names[0], primal.arg_names[2]), "BLOCK_SIZE")
    assert len(tuned.configs_timings) == len(ROW_TILES)
