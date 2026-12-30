"""VTC bindings for spherical harmonics with separate x, y, z pointers."""

from functools import partial

import torch
import triton
import vtc

from equitriton.sph_harm._tuning import reverse


class ProjectionVJP:
    """Bind one cotangent per nonconstant projection in primal store order."""

    def __init__(self, primal):
        self.primal = primal
        # Three input pointers, one pointer per projection, two constexprs.
        self.projections = primal.arg_names[3:-2]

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
        tuned=False,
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
        names = self.primal.arg_names[:3]
        zeroed_args = tuple(name for name, needed in zip(names, active) if needed)
        vjp = reverse(self.primal, zeroed_args, "BLOCK_SIZE" if tuned else None)
        return vjp[grid](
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
        # The three linear projections keep their single fixed tile.
        tuned = len(self.projections) > 3
        if tuned:

            def grid(meta):
                return (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)

            options = {}
        else:
            grid = (triton.next_power_of_2(triton.cdiv(x.numel(), 256)),)
            options = {"BLOCK_SIZE": 256}
        self._launch(
            grid,
            x,
            y,
            z,
            *grads,
            *seeds,
            tuned=tuned,
            vector_length=x.numel(),
            zeroed=True,
            **options,
        )
        return *grads, None
