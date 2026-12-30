"""Reverse launches for the packed spherical harmonics."""

from functools import partial

import torch
import vtc

from equitriton.sph_harm._tuning import reverse
from equitriton.utils import calculate_lastdim_num_blocks


class DirectVJP:
    """Keep the raw backward launch interface used by the multi-order binding."""

    def __init__(self, primal, *, overwrite=False):
        self.overwrite = overwrite
        self.primal = primal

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
        tuned=False,
        **kwargs,
    ):
        # Only the first order in a list has a freshly zeroed destination.
        # Other orders must add to it. All orders share the same input seed.
        # The fused 0+1+2 kernel overwrites even a prefilled raw destination.
        if self.overwrite and not zeroed:
            coord_grad_ptr.zero_()
            zeroed = True
        zeroed_args = ("coord_ptr",) if zeroed else ()
        vjp = reverse(self.primal, zeroed_args, "block_size" if tuned else None)
        return vjp[grid](
            vtc.Duplicated(coord_ptr, coord_grad_ptr),
            vtc.DuplicatedNoNeed.from_seed(sph_grad_ptr),
            *args,
            **kwargs,
        )

    def run_tuned(self, coords, grad, seed, *, zeroed, col_offset=None):
        """Tune autograd launches. Raw callers still control their exact grid."""

        def grid(meta):
            return (calculate_lastdim_num_blocks(coords, meta["block_size"]),)

        layout = {}
        if col_offset is not None:
            layout.update(col_offset=col_offset, output_stride=seed.stride(-2))
        return self._launch(
            grid,
            coords,
            grad,
            seed,
            zeroed=zeroed,
            tuned=True,
            coord_numel=coords.numel(),
            output_numel=seed.numel(),
            **layout,
        )

    def backward(self, ctx, grad_output):
        (coords,) = ctx.saved_tensors
        seed = grad_output.contiguous()
        grad = torch.zeros_like(coords)
        self.run_tuned(coords, grad, seed, zeroed=True, col_offset=ctx.col_offset)
        # Optional output storage, mask, block size and offset are passive.
        return (grad,) + (None,) * (len(ctx.needs_input_grad) - 1)
