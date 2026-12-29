# Direct spherical harmonics

Each `y_N.py` implements the order-N solid harmonics as polynomials in
x, y and z. This branch builds the backward from the corresponding Triton
primal with VTC. The PyTorch polynomial remains available for comparison.
Use a CUDA build of PyTorch, Triton 3.9 and VTC with its matching Enzyme
compiler wheel.

```python
import torch
from equitriton.sph_harm.direct import TritonSphericalHarmonic

coords = torch.rand(131, 3, device="cuda", requires_grad=True)
out = TritonSphericalHarmonic.apply([0, 1, 2, 6, 10], coords)
out.backward(torch.randn_like(out))
```

The output packs orders in ascending order. Each order launches one forward
kernel and one generated VJP. Backward reads the original coordinates and
a common output seed. Only the first launch promises an initially zero
coordinate gradient. Later launches accumulate into it. No forward outputs
or additional tape are saved. For order eight, the forward and its PyTorch
mirror use y⁸ in projection 8, matching the symbolic notebook and e3nn.
