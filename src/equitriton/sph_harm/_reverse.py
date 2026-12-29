"""VTC bindings for spherical harmonics with separate x, y, z pointers."""

from functools import lru_cache, partial

import torch
import triton
import vtc


class ProjectionVJP:
    """Bind one cotangent per nonconstant projection in primal store order."""

    def __init__(self, primal):
        self.primal = primal
        # Three input pointers, one pointer per projection, two constexprs.
        self.projections = primal.arg_names[3:-2]

    @lru_cache(maxsize=None)
    def _reverse(self, active):
        names = self.primal.arg_names[:3]
        zeroed = tuple(name for name, needed in zip(names, active) if needed)
        return vtc.autodiff(self.primal, fast_math=True, zeroed_grad_args=zeroed)

    def __getitem__(self, grid):
        return partial(self._launch, grid)

    def _launch(
        self,
        grid,
        x_ptr,
        y_ptr,
        z_ptr,
        g_x_ptr,
        g_y_ptr,
        g_z_ptr,
        *args,
        zeroed=False,
        **kwargs,
    ):
        values = (x_ptr, y_ptr, z_ptr)
        grads = (g_x_ptr, g_y_ptr, g_z_ptr)
        active = tuple(g is not None for g in grads)
        if not zeroed:
            # The original raw kernels overwrite all three destinations.
            for grad in grads:
                if grad is not None:
                    grad.zero_()
        inputs = [
            vtc.Duplicated(value, grad) if grad is not None else vtc.Const(value)
            for value, grad in zip(values, grads)
        ]
        count = len(self.projections)
        seeds = list(args[:count])
        for name in self.projections[len(seeds) :]:
            seeds.append(kwargs.pop("g_" + name.split("_", 1)[1]))
        return self._reverse(active)[grid](
            *inputs,
            *(vtc.DuplicatedNoNeed.from_seed(seed) for seed in seeds),
            *args[count:],
            **kwargs,
        )

    def backward(self, ctx, grad_output):
        x, y, z, mask = ctx.saved_tensors
        if mask is not None:
            # Undo output[mask] before splitting the projection columns.
            full = grad_output.new_zeros((*x.shape, grad_output.size(-1)))
            full[mask] = grad_output
            grad_output = full
        # Each primal pointer addresses a dense vector. Column views into
        # the concatenated output have a different element stride.
        seeds = [g.contiguous() for g in grad_output.unbind(-1)[1:]]
        grads = tuple(
            torch.zeros_like(value) if needed else None
            for value, needed in zip((x, y, z), ctx.needs_input_grad[:3])
        )
        block_size = 256
        blocks = triton.next_power_of_2(triton.cdiv(x.numel(), block_size))
        self[blocks,](
            x,
            y,
            z,
            *grads,
            *seeds,
            BLOCK_SIZE=block_size,
            vector_length=x.numel(),
            zeroed=True,
        )
        return *grads, None
