#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

if getattr(_C, "gabor_frequency_contract_version", None) != 2:
    raise ImportError("Rebuild the repository rasterizer: frequency contract v2 is required.")

def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)

def rasterize_gabors(
    means3D,
    means2D,
    sh,
    sh2,
    colors_precomp,
    colors_precomp2,
    opacities,
    scales,
    rotations,
    weights_for_frequency_angle, 
    frequency_lengths, 
    phases, 
    cov3Ds_precomp,
    raster_settings,
):
    return _RasterizeGabors.apply(
        means3D,
        means2D,
        sh,
        sh2,
        colors_precomp,
        colors_precomp2,
        opacities,
        scales,
        rotations,
        weights_for_frequency_angle, 
        frequency_lengths, 
        phases, 
        cov3Ds_precomp,
        raster_settings,
    )

class _RasterizeGabors(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        sh2,
        colors_precomp,
        colors_precomp2,
        opacities,
        scales,
        rotations,
        weights_for_frequency_angle, 
        frequency_lengths, 
        phases, 
        cov3Ds_precomp,
        raster_settings,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            weights_for_frequency_angle, 
            frequency_lengths, 
            phases, 
            colors_precomp,
            colors_precomp2,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            sh2,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gabors(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            num_rendered, color, depth, radii, geomBuffer, binningBuffer, imgBuffer = _C.rasterize_gabors(*args)

        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        ctx.save_for_backward(
            colors_precomp, 
            colors_precomp2, 
            means3D, 
            weights_for_frequency_angle, 
            frequency_lengths, 
            phases, 
            scales, 
            rotations, 
            cov3Ds_precomp, 
            radii, 
            sh, 
            sh2, 
            geomBuffer, 
            binningBuffer, 
            imgBuffer
        )
        return color, radii, depth

    @staticmethod
    def backward(ctx, grad_out_color, grad_radii, grad_depth):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        colors_precomp, colors_precomp2, means3D, weights_for_frequency_angle, frequency_lengths, phases, scales, rotations, cov3Ds_precomp, radii, sh, sh2, geomBuffer, binningBuffer, imgBuffer = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (raster_settings.bg,
                means3D, 
                weights_for_frequency_angle, 
                frequency_lengths, 
                phases, 
                radii, 
                colors_precomp, 
                colors_precomp2, 
                scales, 
                rotations, 
                raster_settings.scale_modifier, 
                cov3Ds_precomp, 
                raster_settings.viewmatrix, 
                raster_settings.projmatrix, 
                raster_settings.tanfovx, 
                raster_settings.tanfovy, 
                grad_out_color,
                grad_depth,
                sh, 
                sh2, 
                raster_settings.sh_degree, 
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                raster_settings.debug)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_colors_precomp, grad_colors_precomp2, grad_opacities, grad_weights_for_frequency_angle, grad_frequency_lengths, grad_phases, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_sh2, grad_scales, grad_rotations = _C.rasterize_gabors_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
             grad_means2D, grad_colors_precomp, grad_colors_precomp2, grad_opacities, grad_weights_for_frequency_angle, grad_frequency_lengths, grad_phases, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_sh2, grad_scales, grad_rotations = _C.rasterize_gabors_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_sh,
            grad_sh2,
            grad_colors_precomp,
            grad_colors_precomp2,
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_weights_for_frequency_angle, 
            grad_frequency_lengths, 
            grad_phases, 
            grad_cov3Ds_precomp,
            None,
        )

        return grads

class GaborRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool

class GaborRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean 
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)
            
        return visible

    def forward(
        self, 
        means3D, 
        means2D, 
        opacities, 
        weights_for_frequency_angle, 
        frequency_lengths, 
        phases, 
        shs = None, 
        shs2 = None, 
        colors_precomp = None, 
        colors_precomp2 = None, 
        scales = None, 
        rotations = None, 
        cov3D_precomp = None,
        harmonic_gates = None
    ):
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')

        if (shs2 is None and colors_precomp2 is None) or (shs2 is not None and colors_precomp2 is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([]).cuda()
        if shs2 is None:
            shs2 = torch.Tensor([]).cuda()
        if colors_precomp is None:
            colors_precomp = torch.Tensor([]).cuda()
        if colors_precomp2 is None:
            colors_precomp2 = torch.Tensor([]).cuda()

        if scales is None:
            scales = torch.Tensor([]).cuda()
        if rotations is None:
            rotations = torch.Tensor([]).cuda()
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([]).cuda()
        

        if weights_for_frequency_angle.ndim != 2 or weights_for_frequency_angle.shape[1] != 4:
            raise ValueError("Native rasterizer supports four directional carriers")
        for value in (means3D, weights_for_frequency_angle, frequency_lengths, phases):
            if value.dtype != torch.float32 or not value.is_cuda:
                raise ValueError("Native rasterizer requires CUDA float32 tensors")
        if harmonic_gates is not None:
            harmonic_gates = torch.broadcast_to(harmonic_gates.to(weights_for_frequency_angle), weights_for_frequency_angle.shape)
            if not torch.isfinite(harmonic_gates).all() or (harmonic_gates < 0).any() or (harmonic_gates > 1).any():
                raise ValueError("Harmonic gates must be finite and in [0,1]")
        # Native v2 stores independent DC and AC coefficients. A gate affects
        # only the centered cosine residual, preserving Gaussian-weighted mean.
        if weights_for_frequency_angle.shape != frequency_lengths.shape or phases.shape != frequency_lengths.shape:
            raise ValueError("Gabor weight/frequency/phase shapes must match [N,4]")
        if harmonic_gates is None:
            packed_weights = torch.cat((weights_for_frequency_angle/2, weights_for_frequency_angle/2, weights_for_frequency_angle), -1)
        else:
            mean_cosine = torch.exp(-2 * torch.pi**2 * frequency_lengths.square()) * phases.cos()
            ac = weights_for_frequency_angle * harmonic_gates
            correction = (weights_for_frequency_angle-ac) * mean_cosine
            dc_a = (weights_for_frequency_angle+correction)/2
            dc_b = (weights_for_frequency_angle-correction)/2
            packed_weights = torch.cat((dc_a, dc_b, ac), -1)
        # Invoke C++/CUDA rasterization routine
        return rasterize_gabors(
            means3D,
            means2D,
            shs,
            shs2, 
            colors_precomp,
            colors_precomp2,
            opacities,
            scales, 
            rotations,
            packed_weights, 
            frequency_lengths, 
            phases, 
            cov3D_precomp,
            raster_settings, 
        )

