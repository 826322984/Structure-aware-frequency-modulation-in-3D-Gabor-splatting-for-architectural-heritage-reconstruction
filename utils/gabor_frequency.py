"""Coordinate-correct Gabor operations; no CUDA extension or scene imports.

F indexes fixed *directions*, never ordered frequency bands. Frequencies use
cycles/local-unit; projected frequencies use cycles/pixel. Quaternions are wxyz.
"""
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F


class FrequencyCutoff(NamedTuple):
    """View-independent filter specification, evaluated in each target camera."""
    cycles_per_pixel: float
    detach_geometry: bool = False

    def gate(self, xyz, scales, rotations, frequencies, camera, scale_modifier=1.0):
        # Only this projection branch loses its geometric derivatives. The
        # rasterizer still receives the original differentiable scene tensors.
        if self.detach_geometry:
            xyz, scales, rotations = xyz.detach(), scales.detach(), rotations.detach()
        screen, valid = project_wavevectors(
            xyz, scales, rotations, frequencies, camera, scale_modifier)
        return lowpass_gate(screen, self.cycles_per_pixel) * valid[:, None]


def directions(count, reference):
    angles = torch.arange(count, device=reference.device, dtype=reference.dtype) * (math.pi / count)
    return torch.stack((angles.cos(), angles.sin()), -1)


def rotation_matrix(quaternion):
    q = F.normalize(quaternion, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
    ), -1).reshape(-1, 3, 3)


def tangent_basis(scales, rotations):
    return rotation_matrix(rotations)[..., :2] * scales[:, None, :2]


def project_wavevectors(xyz, scales, rotations, frequencies, camera, scale_modifier=1.0):
    """Return screen covectors [N,F,2] and a finite, front-facing Jacobian mask.

    The quotient rule uses the same row-vector full_proj_transform and W/2,H/2
    pixel convention as the CUDA rasterizer. Invalid/grazing maps return zero
    covectors with valid=False, never an exploding inverse.
    """
    matrix = camera.full_proj_transform.to(xyz)
    clip = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1) @ matrix
    denominator = clip[:, 3]
    front = denominator > 1e-6
    safe_w = torch.where(front, denominator, torch.ones_like(denominator))
    jacobian = (matrix[:3, :2].T[None] * safe_w[:, None, None]
                - clip[:, :2, None] * matrix[:3, 3][None, None]) / safe_w[:, None, None].square()
    pixels = xyz.new_tensor([camera.image_width / 2, camera.image_height / 2])
    jacobian = (jacobian * pixels[None, :, None]) @ (tangent_basis(scales, rotations) * scale_modifier)
    a, b = jacobian[:, 0, 0], jacobian[:, 0, 1]
    c, d = jacobian[:, 1, 0], jacobian[:, 1, 1]
    determinant = a*d-b*c
    norm2 = jacobian.square().sum((1, 2))
    valid = front & torch.isfinite(jacobian).flatten(1).all(1) & (determinant.abs() > 1e-6 * norm2.clamp_min(1e-12))
    safe_det = torch.where(valid, determinant, torch.ones_like(determinant))
    inverse_transpose = torch.stack((d, -c, -b, a), -1).reshape(-1, 2, 2) / safe_det[:, None, None]
    local = frequencies[..., None] * directions(frequencies.shape[-1], frequencies)
    screen = torch.einsum('nij,nfj->nfi', inverse_transpose, local)
    return torch.where(valid[:, None, None], screen, torch.zeros_like(screen)), valid


def lowpass_gate(screen_wavevectors, cutoff):
    """Gaussian frequency response; cutoff is the half-amplitude frequency."""
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('Frequency cutoff must be finite and positive (cycles/pixel)')
    return torch.exp(-math.log(2) * screen_wavevectors.square().sum(-1) / cutoff**2)


def pack_dc_ac_weights(weights, frequencies, phases, gates=None):
    """Encode independent constant/cosine coefficients for native contract v2.

    g=1 exactly recovers the legacy color field. g=0 yields its Gaussian-weighted
    mean, not black. The mean is invariant for every gate, including low f/phase.
    Python autograd carries the centering correction's f/phase derivatives.
    """
    if weights.shape != frequencies.shape or weights.shape != phases.shape:
        raise ValueError('weights, frequencies and phases must have matching [N,F] shapes')
    if gates is None:
        return torch.cat((weights/2, weights/2, weights), -1).contiguous()
    try:
        gates = torch.broadcast_to(gates.to(weights), weights.shape)
    except RuntimeError as exc:
        raise ValueError('Gates must broadcast to [N,F]') from exc
    if not torch.isfinite(gates).all() or (gates < 0).any() or (gates > 1).any():
        raise ValueError('Gates must be finite and in [0,1]')
    mean_cosine = torch.exp(-2*math.pi**2 * frequencies.square()) * torch.cos(phases)
    correction = (1-gates) * mean_cosine
    return torch.cat((weights*(1+correction)/2, weights*(1-correction)/2, weights*gates), -1).contiguous()


def evaluate_field(weights, frequencies, phases, colors_a, colors_b, local_points, gates=None):
    """Reference RGB field [N,S,3], also used for geometric consistency loss."""
    packed = pack_dc_ac_weights(weights, frequencies, phases, gates)
    dc_a, dc_b, ac = packed.chunk(3, -1)
    phase = 2*math.pi * torch.einsum('nsd,nfd->nsf', local_points,
                                   frequencies[..., None]*directions(frequencies.shape[-1], frequencies)) + phases[:, None]
    constant = dc_a.sum(-1)[:, None, None]*colors_a[:, None] + dc_b.sum(-1)[:, None, None]*colors_b[:, None]
    residual = (ac[:, None]*phase.cos()).sum(-1)[..., None] * ((colors_a-colors_b)/2)[:, None]
    return constant + residual


def transport_split_texture(parent_xyz, parent_scales, parent_rotations, frequencies, phases,
                            child_xyz, child_scales):
    """Exact carrier transport for same-frame isotropic split, as used by 2DGS.

    This preserves the texture field, not the alpha-composited Gaussian mixture.
    """
    ratio = child_scales / parent_scales
    if not torch.allclose(ratio[:, :1].expand_as(ratio), ratio, rtol=1e-5, atol=1e-7):
        raise ValueError('Fixed direction carriers require isotropic split scaling')
    rotation = rotation_matrix(parent_rotations)
    delta = torch.einsum('nji,nj->ni', rotation, child_xyz-parent_xyz)[:, :2] / parent_scales
    phase_offset = 2*math.pi * frequencies * (delta @ directions(frequencies.shape[-1], frequencies).T)
    return frequencies*ratio[:, :1], phases+phase_offset


def orientation_energy_loss(screen_vectors, weights, contrast, target_gradients, valid=None):
    """Compare physical gradient energy with image gradient direction, modulo pi.

    Signed weights contribute squared amplitude; there is no logits surrogate.
    """
    norm2 = screen_vectors.square().sum(-1)
    direction = F.normalize(screen_vectors, dim=-1, eps=1e-12)
    target = F.normalize(target_gradients, dim=-1, eps=1e-12)
    alignment = (direction*target[:, None]).sum(-1).square().clamp(0, 1)
    energy = weights.square() * contrast.square().mean(-1, keepdim=True) * norm2
    total = energy.sum(-1)
    loss = (energy * (1-alignment)).sum(-1) / total.clamp_min(1e-12)
    active = (total.detach() > 1e-12) & (target_gradients.square().sum(-1) > 1e-12)
    if valid is not None:
        active = active & valid
    return loss, active


def field_consistency(weights, frequencies, phases, colors_a, colors_b, xyz, scales,
                      rotations, neighbors=4):
    """Compare RGB fields at common world positions on nearby coplanar patches.

    Local phases/frequencies may differ; same world field has zero discrepancy.
    Geometry and neighborhood selection are detached from this regularizer.
    """
    n = xyz.shape[0]
    if n < 2:
        return weights.sum()*0
    xyz, scales, rotations = xyz.detach(), scales.detach(), rotations.detach()
    rotation = rotation_matrix(rotations)
    distance = torch.cdist(xyz, xyz)
    distance.fill_diagonal_(float('inf'))
    pairs = distance.topk(min(max(int(neighbors), 1), n-1), largest=False).indices
    first = torch.arange(n, device=xyz.device)[:, None].expand_as(pairs).reshape(-1)
    second = pairs.reshape(-1)
    delta = xyz[second]-xyz[first]
    normals = rotation[:, :, 2]
    scale = torch.minimum(scales[first].amin(-1), scales[second].amin(-1))
    eligible = ((normals[first]*normals[second]).sum(-1).abs() > 0.95)
    eligible &= ((delta*normals[first]).sum(-1).abs() < 0.1*scale)
    eligible &= ((delta*normals[second]).sum(-1).abs() < 0.1*scale)
    # A shared world stencil, including both tangent axes, rather than raw params.
    stencil = xyz.new_tensor([[0,0], [0.5,0], [-0.5,0], [0,0.5], [0,-0.5]])
    points = (xyz[first]+xyz[second])[:, None]/2 + torch.einsum(
        'nij,sj->nsi', rotation[first, :, :2]*scale[:, None, None], stencil)
    def evaluate(indices):
        local = torch.einsum('nji,nsj->nsi', rotation[indices], points-xyz[indices, None])[..., :2] / scales[indices, None]
        value = evaluate_field(weights[indices], frequencies[indices], phases[indices],
                               colors_a[indices], colors_b[indices], local)
        return value, local.square().sum(-1)
    a, radius_a = evaluate(first)
    b, radius_b = evaluate(second)
    support = torch.exp(-0.5*(radius_a+radius_b)) * eligible[:, None]
    support = support * ((radius_a < 4) & (radius_b < 4))
    return ((a-b).square().mean(-1)*support).sum() / support.sum().clamp_min(1e-12)
