# Surface Reconstruction from Range Scans under Visibility Constraints

[Gabriel Lenain](mailto:gabriel.lenain@inria.fr), [Edmond Boyer](https://eboyerfr.github.io/), [Jean Ponce](https://www.di.ens.fr/~ponce/)

[Project page](https://gabriellenain.github.io/visibility-recon/) | [Paper](https://arxiv.org/abs/2610.18005)

A range scan tells us where the surface is and also where it is not: each ray from
the sensor to a point is empty space. We fit a 1-Lipschitz neural field directly to
these rays, supervising the first intersection found by differentiable sphere tracing.
The field starts as a sphere enclosing the scene and is carved inward by the depth loss.

## Code

```
onelip/
  model.py           1-Lipschitz field (CPL or Sandwich layers, optional positional encoding)
  sphere_tracing.py  sphere tracing with the implicit gradient at the hit point
  trace_graph.py     CUDA-graph replay of the tracing calls (~2x faster training)
  mesh_io.py         marching cubes, Chamfer and normal consistency
```

## Citation

```bibtex
@article{lenain2026visibility,
  title   = {Surface Reconstruction from Range Scans Under Visibility Constraints},
  author  = {Lenain, Gabriel and Boyer, Edmond and Ponce, Jean},
  journal = {arXiv preprint arXiv:2610.18005},
  year    = {2026}
}
```
