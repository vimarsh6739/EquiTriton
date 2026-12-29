import torch
import triton
from triton import language as tl

from equitriton.sph_harm.direct._reverse import DirectVJP
from equitriton.utils import calculate_lastdim_num_blocks

__all__ = ["ZerothOrderSphericalHarmonic"]


class ZerothOrderSphericalHarmonic(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        coords: torch.Tensor,
        output_tensor: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        block_size: int = 64,
        col_offset: int = 0,
    ):
        coords = coords.contiguous()
        if not isinstance(output_tensor, torch.Tensor):
            output_tensor = torch.ones(
                (*coords.shape[:-1], 1), dtype=coords.dtype, device=coords.device
            )
        ctx.save_for_backward(coords)
        ctx.block_size, ctx.col_offset = block_size, col_offset
        coord_numel = coords.numel()
        output_numel = output_tensor.numel()
        num_blocks = calculate_lastdim_num_blocks(coords, block_size)
        zeroth_order_fwd[num_blocks,](
            coords,
            output_tensor,
            block_size,
            coord_numel,
            output_numel,
            col_offset,
            output_tensor.stride(-2),
        )
        return output_tensor

    @staticmethod
    def backward(ctx, sph_grad_tensor: torch.Tensor):
        return zeroth_order_bwd.backward(ctx, sph_grad_tensor)


def _torch_fwd(coords: torch.Tensor) -> torch.Tensor:
    """
    PyTorch implementation of the kernel. This is designed
    purely for unit testing to ensure that the Triton implementation
    is behaving as intended.

    This function is generically named to make it easier for
    it to be called programmatically: it is _not_ intended
    to be used manually.

    Parameters
    ----------
    coords : torch.Tensor
        N-d tensor, where the last dimension corresponds to
        xyz values.

    Returns
    -------
    torch.Tensor
        N-d tensor, where the last dimension corresponds to
        each projection of the second order spherical harmonic.
    """
    x = coords[..., 0].contiguous().unsqueeze(-1)
    output = torch.ones_like(x)
    return output


@triton.jit
def zeroth_order_fwd(
    coord_ptr: tl.tensor,
    output_ptr: tl.tensor,
    block_size: tl.constexpr,
    coord_numel: tl.constexpr,
    output_numel: tl.constexpr,
    col_offset: tl.constexpr,
    output_stride: tl.constexpr,
):
    # work out the row offsets
    block_id = tl.program_id(0)
    output_striding = tl.arange(0, block_size) * output_stride
    output_row_offset = (
        output_striding + (block_size * output_stride * block_id) + col_offset
    )
    tl.store(output_ptr + output_row_offset, 1.0, mask=output_row_offset < output_numel)


zeroth_order_bwd = DirectVJP(zeroth_order_fwd)
