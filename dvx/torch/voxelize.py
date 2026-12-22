import functools
import math
import torch
from typing import Any, Optional, Tuple
import warnings

import dvx_ext
from .._common import get_half_voxel_size, splitmix64

__all__ = ["voxelize", "VoxelizeFunc"]

class VoxelizeFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, grid_shape: Tuple[int, int] | Tuple[int, int, int], vertices: torch.Tensor, indices: torch.Tensor, method: str, primal_params: dict, backward_params: dict):
        dtype  = vertices.dtype
        device = vertices.device

        primal_func = None
        if method == 'mc':            
            primal_func = dvx_ext.voxelize_mc_f32 if dtype == torch.float32 else dvx_ext.voxelize_mc_f64
        elif method == 'cf':
            primal_func = dvx_ext.voxelize_cf_f32 if dtype == torch.float32 else dvx_ext.voxelize_cf_f64
        else:
            raise RuntimeError(f"Invalid method '{method}'.")

        primal_func = functools.partial(primal_func, **primal_params)

        voxels = torch.zeros(grid_shape, dtype=vertices.dtype, device=device)
        primal_func(vertices, indices, voxels)

        ctx.save_for_backward(vertices, indices, voxels)

        ctx.method          = method
        ctx.primal_params   = primal_params
        ctx.backward_params = backward_params

        return voxels
    
    @staticmethod
    def backward(ctx: Any, δvoxels: torch.Tensor):
        vertices, indices, voxels = ctx.saved_tensors # Unused
        method = ctx.method

        dtype  = vertices.dtype
        device = vertices.device

        backward_func = None
        if method == 'mc':            
            backward_func = dvx_ext.voxelize_backward_mc_f32 if dtype == torch.float32 else dvx_ext.voxelize_backward_mc_f64
        elif method == 'cf':
            backward_func = dvx_ext.voxelize_backward_cf_f32 if dtype == torch.float32 else dvx_ext.voxelize_backward_cf_f64
        else:
            raise RuntimeError(f"Invalid method '{method}'.")

        backward_func = functools.partial(backward_func, **ctx.backward_params)

        δvertices = torch.zeros_like(vertices, dtype=dtype, device=device)
        backward_func(vertices, indices, voxels, δvertices, δvoxels)

        return None, δvertices, None, None, None, None

def voxelize(n: int, vertices: torch.Tensor, indices: torch.Tensor, method: str = 'auto', filter_radius: Optional[float] = None, **kwargs):
    """
    Voxelize a closed polygon or triangle mesh inside the [-1,1]^3 cube.

    Parameters
    ----------
    n : int
        Shape of the voxel grid, which is (n,n) for 2D and (n,n,n) for 3D.
    vertices : torch.Tensor
        Vertices of the 2D polygon as (V,2) or the 3D triangle mesh as (V,3).
    indices : torch.Tensor
        Index array, in 2D with shape (F,2) and in 3D with shape (F,3)
    method : str
        The integration method, one of ['mc', 'cf', 'auto']. Default: 'auto'.
    filter_radius : Optional[float]
        Radius of the filter, by default the size of half a voxel.

    Returns
    -------
    torch.Tensor
        The voxel grid with winding numbers as an array of shape (H,W) or (D,H,W).
    """

    dim = vertices.shape[1]
    grid_shape = [n]*dim

    half_voxel_size = get_half_voxel_size(n)
    if filter_radius is None:
        filter_radius = half_voxel_size
    elif method == 'cf' and not math.isclose(half_voxel_size, filter_radius):
        print(f"Warning: Integration mode 'cf' implicitly assumes a box filter the size of a voxel (={half_voxel_size}). The given filter radius (={filter_radius}) has no effect.")

    if method == 'auto':
        method = 'cf' if math.isclose(half_voxel_size, filter_radius) else 'mc'    

    primal_params = {}
    backward_params = {}
    if method == 'mc':
        primal_params['num_samples_per_voxel'] = kwargs.get('num_samples_per_voxel', 16)
        primal_params['seed']                  = kwargs.get('seed', None)
        primal_params['filter_radius']         = filter_radius
        backward_params['num_samples_per_simplex'] = kwargs.get('num_samples_per_simplex', 64)
        backward_params['seed']                    = kwargs.get('seed_grad', None)
        backward_params['filter_radius']           = filter_radius
        # Specifying a primal seed always seeds the backward pass
        if primal_params['seed'] is not None and backward_params['seed'] is None:
            backward_params['seed'] = splitmix64(primal_params['seed'])

    device = vertices.device
    if device.type != "cpu":
        warnings.warn("dvx.voxelize(): The voxelization algorithms are currently implemented for CPU only. " 
                     f"The input tensors will be moved from device '{device}' to the CPU for processing and then moved back. "
                      "A GPU implementation is work in progress. "
                      "To silence this warning, move the input tensors to the CPU before the call.")
        vertices = vertices.cpu()
        indices  = indices.cpu()

    voxels = VoxelizeFunc.apply(grid_shape, vertices, indices, method, primal_params, backward_params)

    if device.type != "cpu":
        voxels = voxels.to(device)

    # Convert from [width,height]/[width,height,depth] -> [height,width]/[depth,height,width] for the `cf` method
    # FIXME: This temporary workaround regresses performance on the most common path, but it is currently required because `cf` uses another coordinate convention.
    if method == 'cf':
        voxels = voxels.transpose(0, -1)

    return voxels