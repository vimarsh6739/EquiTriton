"""Keep explicit reverse launches fixed and tune autograd row tiles."""

from functools import cache

import triton
import vtc

# Wider tiles amortize indexing for low orders. One element per thread
# limits register pressure for the high-degree polynomials.
ROW_TILES = (
    (32, 1),
    (64, 1),
    (64, 2),
    (64, 4),
    (128, 1),
    (128, 2),
    (128, 4),
    (256, 2),
    (256, 4),
    (256, 8),
    (512, 4),
    (512, 8),
)


@cache
def reverse(primal, zeroed, block=None):
    if block is not None:
        # In both layouts the constexpr arguments following the block
        # size describe the row count and, for packed outputs, the layout.
        key = primal.arg_names[primal.arg_names.index(block) + 1 :]
        primal = triton.autotune(
            configs=[triton.Config({block: n}, num_warps=w) for n, w in ROW_TILES],
            key=key,
            do_bench=triton.testing.do_bench_cudagraph,
        )(primal)
    return vtc.autodiff(primal, fast_math=True, zeroed_grad_args=zeroed)
