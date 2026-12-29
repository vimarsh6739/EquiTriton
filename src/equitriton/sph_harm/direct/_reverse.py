"""Reverse launches for the packed spherical harmonics."""

from functools import partial

import torch
import vtc

from equitriton.utils import calculate_lastdim_num_blocks


class DirectVJP:
    """Keep the raw backward launch interface used by the multi-order binding."""

    def __init__(self, primal, *, overwrite=False):
        self.overwrite = overwrite
        self.fresh = vtc.autodiff(
            primal, fast_math=True, zeroed_grad_args=("coord_ptr",)
        )
        self.accumulate = vtc.autodiff(primal, fast_math=True)

    def __getitem__(self, grid):
        return partial(self._launch, grid)

    def _launch(
        self,
        grid,
        coord_ptr,
        coord_grad_ptr,
        sph_grad_ptr,
        *args,
        zeroed=False,
        **kwargs,
    ):
        # Only the first order in a list has a freshly zeroed destination.
        # Other orders must add to it. All orders share the same input seed.
        # The fused 0+1+2 kernel overwrites even a prefilled raw destination.
        if self.overwrite and not zeroed:
            coord_grad_ptr.zero_()
            zeroed = True
        reverse = self.fresh if zeroed else self.accumulate
        return reverse[grid](
            vtc.Duplicated(coord_ptr, coord_grad_ptr),
            vtc.DuplicatedNoNeed.from_seed(sph_grad_ptr),
            *args,
            **kwargs,
        )

    def backward(self, ctx, grad_output):
        (coords,) = ctx.saved_tensors
        seed = grad_output.contiguous()
        grad = torch.zeros_like(coords)
        blocks = calculate_lastdim_num_blocks(coords, ctx.block_size)
        self[blocks,](
            coords,
            grad,
            seed,
            ctx.block_size,
            coords.numel(),
            seed.numel(),
            ctx.col_offset,
            seed.stride(-2),
            zeroed=True,
        )
        # Optional output storage, mask, block size and offset are passive.
        return (grad,) + (None,) * (len(ctx.needs_input_grad) - 1)
