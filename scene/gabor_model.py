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

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from utils.gabor_frequency import transport_split_texture
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.d25_lifecycle import boundary_lifecycle_masks, observed_mean, update_history

class GaborModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(center, scaling, scaling_modifier, rotation):
            RS = build_scaling_rotation(torch.cat([scaling * scaling_modifier, torch.ones_like(scaling)], dim=-1), rotation).permute(0,2,1)
            trans = torch.zeros((center.shape[0], 4, 4), dtype=torch.float, device="cuda")
            trans[:,:3,:3] = RS
            trans[:, 3,:3] = center
            trans[:, 3, 3] = 1
            return trans
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.F = 4 # fixed local directions, with independently learned frequencies
        self.gabor_split_mode = "preserve_texture"
        self.active_sh_degree = 0
        self.max_sh_degree = 0 # Omitting sh!
        self._xyz = torch.empty(0)
        self._weights_for_frequency_angle = torch.empty(0)
        self._frequency_lengths = torch.empty(0)
        self._phases = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_dc2 = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._features_rest2 = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.sky_risk_accum = torch.empty(0)
        self.sky_risk_denom = torch.empty(0)
        self.sky_risk_max = torch.empty(0)
        self.sky_reset_risk_accum = torch.empty(0)
        self.sky_reset_risk_denom = torch.empty(0)
        self.sky_reset_risk_max = torch.empty(0)
        self.structure_support_accum = torch.empty(0)
        self.structure_support_denom = torch.empty(0)
        self.structure_support_max = torch.empty(0)
        self.boundary_risk_accum = torch.empty(0)
        self.boundary_risk_denom = torch.empty(0)
        self.boundary_support_accum = torch.empty(0)
        self.boundary_support_denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._weights_for_frequency_angle, 
            self._frequency_lengths, 
            self._phases, 
            self._features_dc,
            self._features_dc2,
            self._features_rest,
            self._features_rest2,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.sky_risk_accum,
            self.sky_risk_denom,
            self.sky_risk_max,
            self.sky_reset_risk_accum,
            self.sky_reset_risk_denom,
            self.sky_reset_risk_max,
            self.structure_support_accum,
            self.structure_support_denom,
            self.structure_support_max,
            {
                "schema": "gabor_d25_boundary_history_v1",
                "boundary_risk_accum": self.boundary_risk_accum,
                "boundary_risk_denom": self.boundary_risk_denom,
                "boundary_support_accum": self.boundary_support_accum,
                "boundary_support_denom": self.boundary_support_denom,
            },
        )

    def restore(self, model_args, training_args):
        has_sky_risk = len(model_args) >= 19
        has_sky_risk_max = len(model_args) >= 20
        has_sky_reset_risk = len(model_args) >= 23
        has_structure_support = len(model_args) >= 26
        d25_state = None
        legacy_tail = model_args[26:]
        if legacy_tail:
            if len(legacy_tail) == 1 and isinstance(legacy_tail[0], dict):
                d25_state = legacy_tail[0]
            elif len(legacy_tail) == 3 and all(
                isinstance(value, torch.Tensor) and value.numel() == 0
                for value in legacy_tail
            ):
                print("[D25] Ignoring empty archived Hybrid checkpoint state.")
            else:
                raise ValueError(
                    "Checkpoint contains unsupported non-empty Hybrid or unknown trailing state; "
                    "restore it with the archived SH/Hybrid implementation instead."
                )
        (self.active_sh_degree,
        self._xyz,
        self._weights_for_frequency_angle,
        self._frequency_lengths,
        self._phases,
        self._features_dc,
        self._features_dc2,
        self._features_rest,
        self._features_rest2,
        self._scaling,
        self._rotation,
        self._opacity,
        self.max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        self.spatial_lr_scale) = model_args[:17]
        if has_sky_risk:
            sky_risk_accum, sky_risk_denom = model_args[17:19]
        else:
            sky_risk_accum, sky_risk_denom = None, None
        sky_risk_max = model_args[19] if has_sky_risk_max else None
        if has_sky_reset_risk:
            sky_reset_risk_accum, sky_reset_risk_denom, sky_reset_risk_max = model_args[20:23]
        else:
            sky_reset_risk_accum, sky_reset_risk_denom, sky_reset_risk_max = None, None, None
        if has_structure_support:
            structure_support_accum, structure_support_denom, structure_support_max = model_args[23:26]
        else:
            structure_support_accum, structure_support_denom, structure_support_max = None, None, None
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        if sky_risk_accum is not None and sky_risk_accum.shape[0] == self.get_xyz.shape[0]:
            self.sky_risk_accum = sky_risk_accum
        if sky_risk_denom is not None and sky_risk_denom.shape[0] == self.get_xyz.shape[0]:
            self.sky_risk_denom = sky_risk_denom
        if sky_risk_max is not None and sky_risk_max.shape[0] == self.get_xyz.shape[0]:
            self.sky_risk_max = sky_risk_max
        if sky_reset_risk_accum is not None and sky_reset_risk_accum.shape[0] == self.get_xyz.shape[0]:
            self.sky_reset_risk_accum = sky_reset_risk_accum
        if sky_reset_risk_denom is not None and sky_reset_risk_denom.shape[0] == self.get_xyz.shape[0]:
            self.sky_reset_risk_denom = sky_reset_risk_denom
        if sky_reset_risk_max is not None and sky_reset_risk_max.shape[0] == self.get_xyz.shape[0]:
            self.sky_reset_risk_max = sky_reset_risk_max
        support_shape = self.structure_support_accum.shape
        def _restore_structure_buffer(buffer, target):
            if buffer is None or buffer.numel() <= 0 or buffer.shape[0] != support_shape[0]:
                return target
            reshaped = buffer.reshape(buffer.shape[0], -1)
            if reshaped.shape != support_shape:
                return target
            return reshaped.to(device=target.device, dtype=target.dtype)
        self.structure_support_accum = _restore_structure_buffer(structure_support_accum, self.structure_support_accum)
        self.structure_support_denom = _restore_structure_buffer(structure_support_denom, self.structure_support_denom)
        self.structure_support_max = _restore_structure_buffer(structure_support_max, self.structure_support_max)
        if d25_state is not None:
            if d25_state.get("schema") != "gabor_d25_boundary_history_v1":
                raise ValueError(f"Unsupported D25 checkpoint schema: {d25_state.get('schema')!r}")
            for state_key, target_name in (
                ("boundary_risk_accum", "boundary_risk_accum"),
                ("boundary_risk_denom", "boundary_risk_denom"),
                ("boundary_support_accum", "boundary_support_accum"),
                ("boundary_support_denom", "boundary_support_denom"),
            ):
                buffer = d25_state.get(state_key)
                target = getattr(self, target_name)
                if not isinstance(buffer, torch.Tensor) or buffer.shape != target.shape:
                    raise ValueError(
                        f"D25 checkpoint buffer {state_key} has shape "
                        f"{getattr(buffer, 'shape', None)}, expected {target.shape}"
                    )
                setattr(self, target_name, buffer.to(device=target.device, dtype=target.dtype))
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling) #.clamp(max=1)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_weights_for_frequency_angle(self):
        return self._weights_for_frequency_angle
    
    @property
    def get_frequency_lengths(self):
        return self._frequency_lengths
    
    @property
    def get_phases(self):
        return self._phases
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features2(self):
        features_dc2 = self._features_dc2
        features_rest2 = self._features_rest2
        return torch.cat((features_dc2, features_rest2), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_xyz, self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        from simple_knn._C import distCUDA2
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        fused_color2 = RGB2SH(torch.zeros((fused_color.shape[0], 3)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0
        features2 = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features2[:, :3, 0 ] = fused_color2
        features2[:, 3:, 1:] = 0.0

        weights_for_frequency_angle = 0.1 * torch.rand((fused_color.shape[0], self.F)).float().cuda()
        frequency_lengths = 1.0 * torch.rand((fused_color.shape[0], self.F)).float().cuda()
        phases = 1.0 * torch.rand((fused_color.shape[0], self.F)).float().cuda()

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 2)
        rots = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_dc2 = nn.Parameter(features2[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest2 = nn.Parameter(features2[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._weights_for_frequency_angle = nn.Parameter(weights_for_frequency_angle.requires_grad_(True))
        self._frequency_lengths = nn.Parameter(frequency_lengths.requires_grad_(True))
        self._phases = nn.Parameter(phases.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.share_clone_opacity = getattr(training_args, "gabor_share_clone_opacity", False)
        self.budget_clone_opacity = getattr(training_args, "gabor_budget_clone_opacity", False)
        self.gabor_split_mode = getattr(training_args, "gabor_split_mode", "preserve_texture")
        if self.gabor_split_mode not in ("preserve_texture", "legacy"):
            raise ValueError("Unknown gabor_split_mode")
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_risk_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_risk_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_risk_max = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_reset_risk_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_reset_risk_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.sky_reset_risk_max = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        support_channels = 1
        if getattr(training_args, "d15_category_relief", False):
            support_channels = len([category.strip() for category in str(getattr(training_args, "d15_category_names", "")).split(",") if category.strip()])
            support_channels = max(support_channels, 1)
        self.structure_support_accum = torch.zeros((self.get_xyz.shape[0], support_channels), device="cuda")
        self.structure_support_denom = torch.zeros((self.get_xyz.shape[0], support_channels), device="cuda")
        self.structure_support_max = torch.zeros((self.get_xyz.shape[0], support_channels), device="cuda")
        self.boundary_risk_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.boundary_risk_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.boundary_support_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.boundary_support_denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._weights_for_frequency_angle], 'lr': training_args.weights_for_frequency_angle_lr, "name": "weights_for_frequency_angle"},
            {'params': [self._frequency_lengths], 'lr': training_args.frequency_lengths_lr, "name": "frequency_lengths"},
            {'params': [self._phases], 'lr': training_args.phases_lr, "name": "phases"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_dc2], 'lr': training_args.feature_lr, "name": "f_dc2"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._features_rest2], 'lr': training_args.feature_lr / 20.0, "name": "f_rest2"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_dc2.shape[1]*self._features_dc2.shape[2]):
            l.append('f_dc2_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        for i in range(self._features_rest2.shape[1]*self._features_rest2.shape[2]):
            l.append('f_rest2_{}'.format(i))
        l.append('opacity')
        for i in range(self._weights_for_frequency_angle.shape[1]):
            l.append('weights_for_frequency_angle_{}'.format(i))
        for i in range(self._frequency_lengths.shape[1]):
            l.append('frequency_lengths_{}'.format(i))
        for i in range(self._phases.shape[1]):
            l.append('phases_{}'.format(i))
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_dc2 = self._features_dc2.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest2 = self._features_rest2.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        weights_for_frequency_angle = self._weights_for_frequency_angle.detach().cpu().numpy()
        frequency_lengths = self._frequency_lengths.detach().cpu().numpy()
        phases = self._phases.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_dc2, f_rest, f_rest2, opacities, weights_for_frequency_angle, frequency_lengths, phases, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData(
            [el],
            comments=[
                "gabor_schema=gabor_ply_v2",
                f"active_sh_degree={int(self.active_sh_degree)}",
                f"max_sh_degree={int(self.max_sh_degree)}",
            ],
        ).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def reset_sky_risk_opacity(
        self,
        sky_risk,
        risk_threshold,
        min_opacity,
        target_opacity,
        min_scale,
        max_frac,
        max_points,
    ):
        device = self.get_xyz.device
        dtype = self.get_xyz.dtype
        stats = {
            "sky_densify_risk_opacity_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_opacity_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_scale_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_score_mean": torch.zeros((), device=device, dtype=dtype),
        }
        n_points = self.get_xyz.shape[0]
        if sky_risk is None or n_points <= 0:
            return stats

        opacity = self.get_opacity.reshape(-1)
        max_scale = self.get_scaling.max(dim=1).values.reshape(-1)
        risk_values = torch.zeros((n_points,), device=device, dtype=dtype)
        sky_risk = sky_risk.detach().to(device=device, dtype=dtype).reshape(-1)
        count = min(n_points, sky_risk.shape[0])
        if count <= 0:
            return stats
        risk_values[:count] = sky_risk[:count].clamp(0.0, 1.0)

        candidates = (
            (risk_values > 0.0)
            & (risk_values >= float(risk_threshold))
            & (opacity >= float(min_opacity))
            & (max_scale >= float(min_scale))
        )
        candidate_indices = torch.nonzero(candidates, as_tuple=False).flatten()
        candidate_count = int(candidate_indices.numel())
        stats["sky_densify_risk_opacity_reset_candidates"] = torch.as_tensor(float(candidate_count), device=device, dtype=dtype)
        if candidate_count <= 0:
            return stats

        selected_cap = candidate_count
        if float(max_frac) > 0.0:
            selected_cap = min(selected_cap, max(1, int(n_points * float(max_frac))))
        if int(max_points) > 0:
            selected_cap = min(selected_cap, int(max_points))
        if selected_cap <= 0:
            return stats

        candidate_scores = risk_values[candidate_indices] * opacity[candidate_indices] * max_scale[candidate_indices]
        if candidate_count > selected_cap:
            _, top_order = torch.topk(candidate_scores, selected_cap, largest=True, sorted=False)
            selected_indices = candidate_indices[top_order]
            selected_scores = candidate_scores[top_order]
        else:
            selected_indices = candidate_indices
            selected_scores = candidate_scores

        target = min(max(float(target_opacity), 1e-4), 0.2)
        opacities_new = self._opacity.detach().clone()
        target_tensor = torch.full((selected_indices.shape[0], 1), target, device=device, dtype=dtype)
        opacities_new[selected_indices] = self.inverse_opacity_activation(target_tensor)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

        stats["sky_densify_risk_opacity_reset_applied"] = torch.as_tensor(float(selected_indices.shape[0]), device=device, dtype=dtype)
        stats["sky_densify_risk_opacity_reset_opacity_mean"] = opacity[selected_indices].mean().detach()
        stats["sky_densify_risk_opacity_reset_scale_mean"] = max_scale[selected_indices].mean().detach()
        stats["sky_densify_risk_opacity_reset_score_mean"] = selected_scores.mean().detach()
        return stats

    def reset_edge_aware_sky_risk_opacity(
        self,
        reset_risk,
        risk_threshold,
        min_opacity,
        target_opacity,
        min_scale,
        max_frac,
        max_points,
        structure_support=None,
        structure_support_threshold=0.20,
        structure_support_strength=1.0,
        structure_support_reset_veto=False,
    ):
        device = self.get_xyz.device
        dtype = self.get_xyz.dtype
        stats = {
            "sky_densify_risk_edge_aware_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_opacity_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_scale_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_score_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_candidates_before_structure": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_structure_protected_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_structure_support_mean": torch.zeros((), device=device, dtype=dtype),
        }
        n_points = self.get_xyz.shape[0]
        if reset_risk is None or n_points <= 0:
            return stats

        opacity = self.get_opacity.reshape(-1)
        max_scale = self.get_scaling.max(dim=1).values.reshape(-1)
        risk_values = torch.zeros((n_points,), device=device, dtype=dtype)
        reset_risk = reset_risk.detach().to(device=device, dtype=dtype).reshape(-1)
        count = min(n_points, reset_risk.shape[0])
        if count <= 0:
            return stats
        risk_values[:count] = reset_risk[:count].clamp(0.0, 1.0)

        candidates = (
            (risk_values > 0.0)
            & (risk_values >= float(risk_threshold))
            & (opacity >= float(min_opacity))
            & (max_scale >= float(min_scale))
        )
        before_structure_count = int(candidates.sum().item())
        stats["sky_densify_risk_edge_aware_reset_candidates_before_structure"] = torch.as_tensor(float(before_structure_count), device=device, dtype=dtype)
        if structure_support_reset_veto and structure_support is not None:
            support_values = torch.zeros((n_points,), device=device, dtype=dtype)
            support = structure_support.detach().to(device=device, dtype=dtype).reshape(-1)
            support_count = min(n_points, support.shape[0])
            if support_count > 0:
                support_values[:support_count] = support[:support_count].clamp(0.0, 1.0)
            structure_supported = support_values >= float(structure_support_threshold)
            protected_candidates = candidates & structure_supported
            stats["sky_densify_risk_edge_aware_reset_structure_protected_candidates"] = protected_candidates.sum().to(dtype=dtype)
            if candidates.any():
                stats["sky_densify_risk_edge_aware_reset_structure_support_mean"] = support_values[candidates].mean().detach()
            candidates = candidates & ~protected_candidates
        candidate_indices = torch.nonzero(candidates, as_tuple=False).flatten()
        candidate_count = int(candidate_indices.numel())
        stats["sky_densify_risk_edge_aware_reset_candidates"] = torch.as_tensor(float(candidate_count), device=device, dtype=dtype)
        if candidate_count <= 0:
            return stats

        selected_cap = candidate_count
        if float(max_frac) > 0.0:
            selected_cap = min(selected_cap, max(1, int(n_points * float(max_frac))))
        if int(max_points) > 0:
            selected_cap = min(selected_cap, int(max_points))
        if selected_cap <= 0:
            return stats

        candidate_scores = risk_values[candidate_indices] * opacity[candidate_indices] * max_scale[candidate_indices]
        if candidate_count > selected_cap:
            _, top_order = torch.topk(candidate_scores, selected_cap, largest=True, sorted=False)
            selected_indices = candidate_indices[top_order]
            selected_scores = candidate_scores[top_order]
        else:
            selected_indices = candidate_indices
            selected_scores = candidate_scores

        target = min(max(float(target_opacity), 1e-4), 0.2)
        opacities_new = self._opacity.detach().clone()
        target_tensor = torch.full((selected_indices.shape[0], 1), target, device=device, dtype=dtype)
        opacities_new[selected_indices] = self.inverse_opacity_activation(target_tensor)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

        stats["sky_densify_risk_edge_aware_reset_applied"] = torch.as_tensor(float(selected_indices.shape[0]), device=device, dtype=dtype)
        stats["sky_densify_risk_edge_aware_reset_opacity_mean"] = opacity[selected_indices].mean().detach()
        stats["sky_densify_risk_edge_aware_reset_scale_mean"] = max_scale[selected_indices].mean().detach()
        stats["sky_densify_risk_edge_aware_reset_score_mean"] = selected_scores.mean().detach()
        return stats

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        weights_for_frequency_angle_list = []
        for i in range(self.F):
            weights_for_frequency_angle_list.append(np.asarray(plydata.elements[0]["weights_for_frequency_angle_{}".format(i)]))
        weights_for_frequency_angle = np.stack(weights_for_frequency_angle_list, axis=1)

        frequency_lengths_list = []
        for i in range(self.F):
            frequency_lengths_list.append(np.asarray(plydata.elements[0]["frequency_lengths_{}".format(i)]))
        frequency_lengths = np.stack(frequency_lengths_list, axis=1)

        phases_list = []
        for i in range(self.F):
            phases_list.append(np.asarray(plydata.elements[0]["phases_{}".format(i)]))
        phases = np.stack(phases_list, axis=1)

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        features_dc2 = np.zeros((xyz.shape[0], 3, 1))
        features_dc2[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc2_0"])
        features_dc2[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc2_1"])
        features_dc2[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc2_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        extra_f_names2 = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest2_")]
        extra_f_names2 = sorted(extra_f_names2, key = lambda x: int(x.split('_')[-1]))
        if len(extra_f_names) != len(extra_f_names2):
            raise ValueError(
                f"PLY SH rest fields are inconsistent: f_rest_ has {len(extra_f_names)} fields, "
                f"f_rest2_ has {len(extra_f_names2)} fields"
            )
        if len(extra_f_names) % 3 != 0:
            raise ValueError(f"PLY f_rest_ field count must be divisible by 3, got {len(extra_f_names)}")
        coeffs = len(extra_f_names) // 3 + 1
        inferred_degree = int(round(np.sqrt(coeffs) - 1))
        if (inferred_degree + 1) ** 2 != coeffs:
            raise ValueError(f"PLY f_rest_ field count does not describe a valid SH degree: {len(extra_f_names)}")
        self.max_sh_degree = inferred_degree

        active_from_comment = None
        for comment in getattr(plydata, "comments", []) or []:
            comment_text = str(comment).strip()
            if comment_text.startswith("active_sh_degree="):
                active_from_comment = int(comment_text.split("=", 1)[1])
        if active_from_comment is None:
            active_from_comment = inferred_degree
            if inferred_degree > 0:
                print(f"[PLY] Legacy file has no active_sh_degree metadata; using inferred degree {inferred_degree}")
        if active_from_comment < 0 or active_from_comment > inferred_degree:
            raise ValueError(
                f"PLY active_sh_degree={active_from_comment} is outside inferred range [0, {inferred_degree}]"
            )

        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        features_extra2 = np.zeros((xyz.shape[0], len(extra_f_names2)))
        for idx, attr_name in enumerate(extra_f_names2):
            features_extra2[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra2 = features_extra2.reshape((features_extra2.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._weights_for_frequency_angle = nn.Parameter(torch.tensor(weights_for_frequency_angle, dtype=torch.float, device="cuda").requires_grad_(True))
        self._frequency_lengths = nn.Parameter(torch.tensor(frequency_lengths, dtype=torch.float, device="cuda").requires_grad_(True))
        self._phases = nn.Parameter(torch.tensor(phases, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_dc2 = nn.Parameter(torch.tensor(features_dc2, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest2 = nn.Parameter(torch.tensor(features_extra2, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = active_from_comment

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                    del self.optimizer.state[group['params'][0]]

                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                if stored_state is not None:
                    self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            grad = group['params'][0].grad if getattr(self, 'preserve_structure_grad', False) else None
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
            if grad is not None:
                group["params"][0].grad = grad[mask]
        if hasattr(self, 'track_ids'):
            self.track_ids = self.track_ids[mask]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_dc2 = optimizable_tensors["f_dc2"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._features_rest2 = optimizable_tensors["f_rest2"]
        self._opacity = optimizable_tensors["opacity"]
        self._weights_for_frequency_angle = optimizable_tensors["weights_for_frequency_angle"]
        self._frequency_lengths = optimizable_tensors["frequency_lengths"]
        self._phases = optimizable_tensors["phases"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.sky_risk_accum = self.sky_risk_accum[valid_points_mask]
        self.sky_risk_denom = self.sky_risk_denom[valid_points_mask]
        self.sky_risk_max = self.sky_risk_max[valid_points_mask]
        self.sky_reset_risk_accum = self.sky_reset_risk_accum[valid_points_mask]
        self.sky_reset_risk_denom = self.sky_reset_risk_denom[valid_points_mask]
        self.sky_reset_risk_max = self.sky_reset_risk_max[valid_points_mask]
        self.structure_support_accum = self.structure_support_accum[valid_points_mask]
        self.structure_support_denom = self.structure_support_denom[valid_points_mask]
        self.structure_support_max = self.structure_support_max[valid_points_mask]
        self.boundary_risk_accum = self.boundary_risk_accum[valid_points_mask]
        self.boundary_risk_denom = self.boundary_risk_denom[valid_points_mask]
        self.boundary_support_accum = self.boundary_support_accum[valid_points_mask]
        self.boundary_support_denom = self.boundary_support_denom[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            grad = group["params"][0].grad if getattr(self, 'preserve_structure_grad', False) else None
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
            if grad is not None:
                # New rows did not participate in this backward pass.
                group["params"][0].grad = torch.cat((grad, torch.zeros_like(extension_tensor)))
        if hasattr(self, 'track_ids'):
            unregistered = self.track_ids.new_full((len(tensors_dict['xyz']),), -1)
            self.track_ids = torch.cat((self.track_ids, unregistered))
        return optimizable_tensors

    def densification_postfix(
        self, 
        new_xyz, 
        new_features_dc, 
        new_features_dc2, 
        new_features_rest, 
        new_features_rest2, 
        new_opacities, 
        new_weights_for_frequency_angle, 
        new_frequency_lengths,
        new_phases,
        new_scaling,
        new_rotation,
        new_sky_risk_accum=None,
        new_sky_risk_denom=None,
        new_sky_risk_max=None,
        new_sky_reset_risk_accum=None,
        new_sky_reset_risk_denom=None,
        new_sky_reset_risk_max=None,
        new_structure_support_accum=None,
        new_structure_support_denom=None,
        new_structure_support_max=None,
    ):
        old_count = self.get_xyz.shape[0]
        child_count = new_xyz.shape[0]
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_dc2": new_features_dc2,
        "f_rest": new_features_rest,
        "f_rest2": new_features_rest2,
        "opacity": new_opacities,
        "weights_for_frequency_angle": new_weights_for_frequency_angle,
        "frequency_lengths": new_frequency_lengths,
        "phases": new_phases,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_dc2 = optimizable_tensors["f_dc2"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._features_rest2 = optimizable_tensors["f_rest2"]
        self._opacity = optimizable_tensors["opacity"]
        self._weights_for_frequency_angle = optimizable_tensors["weights_for_frequency_angle"]
        self._frequency_lengths = optimizable_tensors["frequency_lengths"]
        self._phases = optimizable_tensors["phases"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        total_count = self.get_xyz.shape[0]
        device = self.get_xyz.device
        dtype = self.get_xyz.dtype

        def _append_history_buffer(old_buffer, child_buffer):
            channels = 1
            old_reshaped = None
            child_reshaped = None
            if old_buffer is not None and old_buffer.numel() > 0 and old_buffer.shape[0] == old_count:
                old_reshaped = old_buffer.detach().to(device=device, dtype=dtype).reshape(old_count, -1)
                channels = max(channels, old_reshaped.shape[1])
            if child_buffer is not None and child_buffer.numel() > 0 and child_buffer.shape[0] == child_count:
                child_reshaped = child_buffer.detach().to(device=device, dtype=dtype).reshape(child_count, -1)
                channels = max(channels, child_reshaped.shape[1])

            def _fit_columns(values, rows):
                fitted = torch.zeros((rows, channels), device=device, dtype=dtype)
                if values is None or rows <= 0:
                    return fitted
                used = min(values.shape[1], channels)
                if used > 0:
                    fitted[:, :used] = values[:, :used]
                return fitted

            old_part = _fit_columns(old_reshaped, old_count)
            child_part = _fit_columns(child_reshaped, child_count)
            result = torch.cat((old_part, child_part), dim=0)
            if result.shape[0] != total_count:
                return torch.zeros((total_count, channels), device=device, dtype=dtype)
            return result

        self.xyz_gradient_accum = torch.zeros((total_count, 1), device=device)
        self.denom = torch.zeros((total_count, 1), device=device)
        self.max_radii2D = torch.zeros((total_count), device=device)
        self.sky_risk_accum = _append_history_buffer(self.sky_risk_accum, new_sky_risk_accum)
        self.sky_risk_denom = _append_history_buffer(self.sky_risk_denom, new_sky_risk_denom)
        self.sky_risk_max = _append_history_buffer(self.sky_risk_max, new_sky_risk_max)
        self.sky_reset_risk_accum = _append_history_buffer(self.sky_reset_risk_accum, new_sky_reset_risk_accum)
        self.sky_reset_risk_denom = _append_history_buffer(self.sky_reset_risk_denom, new_sky_reset_risk_denom)
        self.sky_reset_risk_max = _append_history_buffer(self.sky_reset_risk_max, new_sky_reset_risk_max)
        self.structure_support_accum = _append_history_buffer(self.structure_support_accum, new_structure_support_accum)
        self.structure_support_denom = _append_history_buffer(self.structure_support_denom, new_structure_support_denom)
        self.structure_support_max = _append_history_buffer(self.structure_support_max, new_structure_support_max)
        # D25 evidence is intentionally not inherited by clone/split children.
        self.boundary_risk_accum = _append_history_buffer(self.boundary_risk_accum, None)
        self.boundary_risk_denom = _append_history_buffer(self.boundary_risk_denom, None)
        self.boundary_support_accum = _append_history_buffer(self.boundary_support_accum, None)
        self.boundary_support_denom = _append_history_buffer(self.boundary_support_denom, None)

    def cap_densification_mask(self, selected_pts_mask, scores, max_new_points):
        if max_new_points is None or max_new_points <= 0:
            return selected_pts_mask
        selected_count = int(selected_pts_mask.sum().item())
        if selected_count <= max_new_points:
            return selected_pts_mask
        capped_mask = torch.zeros_like(selected_pts_mask)
        selected_indices = torch.nonzero(selected_pts_mask, as_tuple=False).flatten()
        selected_scores = scores[selected_indices]
        keep_indices = selected_indices[torch.topk(selected_scores, max_new_points, sorted=False).indices]
        capped_mask[keep_indices] = True
        return capped_mask

    def add_sky_risk_stats(self, sampled_risk, update_filter):
        if self.sky_risk_accum.numel() == 0:
            return
        sampled_risk = sampled_risk.detach().to(device=self.sky_risk_accum.device, dtype=self.sky_risk_accum.dtype).reshape(-1, 1)
        update_filter = update_filter.detach().to(device=self.sky_risk_accum.device).bool().reshape(-1)
        count = min(sampled_risk.shape[0], self.sky_risk_accum.shape[0], update_filter.shape[0])
        if count <= 0:
            return
        sampled_risk = sampled_risk[:count].clamp(0.0, 1.0)
        update_indices = torch.nonzero(update_filter[:count], as_tuple=False).flatten()
        if update_indices.numel() <= 0:
            return
        self.sky_risk_accum[update_indices] += sampled_risk[update_indices]
        self.sky_risk_denom[update_indices] += 1
        self.sky_risk_max[update_indices] = torch.maximum(self.sky_risk_max[update_indices], sampled_risk[update_indices])

    def get_sky_risk(self, min_observations=1, score_mode="mean", max_weight=0.5):
        if self.sky_risk_accum.numel() == 0:
            return torch.zeros((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        required = max(int(min_observations), 1)
        mean_risk = self.sky_risk_accum / self.sky_risk_denom.clamp_min(1.0)
        max_risk = self.sky_risk_max if self.sky_risk_max.numel() > 0 else torch.zeros_like(mean_risk)
        if score_mode == "mean":
            risk = mean_risk
        elif score_mode == "max":
            risk = max_risk
        elif score_mode == "mean_plus_max":
            risk = (mean_risk + max(float(max_weight), 0.0) * max_risk).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unknown sky_risk_score_mode: {score_mode}")
        observed = self.sky_risk_denom >= required
        return torch.where(observed, risk, torch.zeros_like(risk))

    def add_sky_reset_risk_stats(self, sampled_risk, update_filter):
        if self.sky_reset_risk_accum.numel() == 0:
            return
        sampled_risk = sampled_risk.detach().to(device=self.sky_reset_risk_accum.device, dtype=self.sky_reset_risk_accum.dtype).reshape(-1, 1)
        update_filter = update_filter.detach().to(device=self.sky_reset_risk_accum.device).bool().reshape(-1)
        count = min(sampled_risk.shape[0], self.sky_reset_risk_accum.shape[0], update_filter.shape[0])
        if count <= 0:
            return
        sampled_risk = sampled_risk[:count].clamp(0.0, 1.0)
        update_indices = torch.nonzero(update_filter[:count], as_tuple=False).flatten()
        if update_indices.numel() <= 0:
            return
        self.sky_reset_risk_accum[update_indices] += sampled_risk[update_indices]
        self.sky_reset_risk_denom[update_indices] += 1
        self.sky_reset_risk_max[update_indices] = torch.maximum(self.sky_reset_risk_max[update_indices], sampled_risk[update_indices])

    def get_sky_reset_risk(self, min_observations=1):
        if self.sky_reset_risk_accum.numel() == 0:
            return torch.zeros((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        required = max(int(min_observations), 1)
        observed = self.sky_reset_risk_denom >= required
        return torch.where(observed, self.sky_reset_risk_max, torch.zeros_like(self.sky_reset_risk_max))

    def add_structure_support_stats(self, sampled_support, update_filter):
        if self.structure_support_accum.numel() == 0:
            return
        sampled_support = sampled_support.detach().to(device=self.structure_support_accum.device, dtype=self.structure_support_accum.dtype)
        if sampled_support.dim() == 1:
            sampled_support = sampled_support.reshape(-1, 1)
        else:
            sampled_support = sampled_support.reshape(sampled_support.shape[0], -1)
        update_filter = update_filter.detach().to(device=self.structure_support_accum.device).bool().reshape(-1)
        count = min(sampled_support.shape[0], self.structure_support_accum.shape[0], update_filter.shape[0])
        if count <= 0:
            return
        channels = min(sampled_support.shape[1], self.structure_support_accum.shape[1])
        if channels <= 0:
            return
        sampled_support = sampled_support[:count, :channels].clamp(0.0, 1.0)
        update_indices = torch.nonzero(update_filter[:count], as_tuple=False).flatten()
        if update_indices.numel() <= 0:
            return
        self.structure_support_accum[update_indices, :channels] += sampled_support[update_indices]
        self.structure_support_denom[update_indices, :channels] += 1
        self.structure_support_max[update_indices, :channels] = torch.maximum(self.structure_support_max[update_indices, :channels], sampled_support[update_indices])

    def get_structure_support(self, min_observations=2, score_mode="max"):
        if self.structure_support_accum.numel() == 0:
            return torch.zeros((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
        required = max(int(min_observations), 1)
        mean_support = self.structure_support_accum / self.structure_support_denom.clamp_min(1.0)
        max_support = self.structure_support_max if self.structure_support_max.numel() > 0 else torch.zeros_like(mean_support)
        if score_mode == "mean":
            support = mean_support
        elif score_mode == "max":
            support = max_support
        elif score_mode == "mean_plus_max":
            support = ((mean_support + max_support) * 0.5).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unknown sky_densify_risk_structure_support_mode: {score_mode}")
        observed = self.structure_support_denom >= required
        return torch.where(observed, support, torch.zeros_like(support))

    def add_boundary_history(self, sampled_risk, sampled_support, observation_filter):
        if self.boundary_risk_accum.numel() == 0:
            return
        self.boundary_risk_accum, self.boundary_risk_denom = update_history(
            self.boundary_risk_accum,
            self.boundary_risk_denom,
            sampled_risk.detach(),
            observation_filter.detach(),
        )
        self.boundary_support_accum, self.boundary_support_denom = update_history(
            self.boundary_support_accum,
            self.boundary_support_denom,
            sampled_support.detach(),
            observation_filter.detach(),
        )

    def get_boundary_history(self, min_observations=2):
        if self.boundary_risk_accum.numel() == 0:
            zero = torch.zeros((self.get_xyz.shape[0], 1), device=self.get_xyz.device, dtype=self.get_xyz.dtype)
            return zero, zero, torch.zeros_like(zero, dtype=torch.bool)
        risk_mean, risk_observed = observed_mean(
            self.boundary_risk_accum,
            self.boundary_risk_denom,
            min_observations,
        )
        support_mean, support_observed = observed_mean(
            self.boundary_support_accum,
            self.boundary_support_denom,
            min_observations,
        )
        return risk_mean, support_mean, risk_observed & support_observed

    def apply_boundary_risk_filter(
        self,
        selected_pts_mask,
        min_observations,
        risk_threshold,
        support_threshold,
        support_strength,
    ):
        risk_mean, support_mean, observed, blocked, relieved = boundary_lifecycle_masks(
            self.boundary_risk_accum,
            self.boundary_risk_denom,
            self.boundary_support_accum,
            self.boundary_support_denom,
            min_observations=min_observations,
            risk_threshold=risk_threshold,
            support_threshold=support_threshold,
            support_strength=support_strength,
        )
        blocked_mask = selected_pts_mask & blocked.reshape(-1)
        relieved_mask = selected_pts_mask & relieved.reshape(-1)
        return (
            selected_pts_mask & ~blocked_mask,
            int(blocked_mask.sum().item()),
            int(relieved_mask.sum().item()),
            risk_mean,
            support_mean,
            observed,
        )

    def reset_boundary_risk_opacity(
        self,
        *,
        min_observations,
        risk_threshold,
        support_threshold,
        min_opacity,
        target_opacity,
        min_scale,
        max_frac,
        max_points,
        support_veto,
    ):
        device = self.get_xyz.device
        dtype = self.get_xyz.dtype
        stats = {
            "d25_boundary_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_support_vetoed": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_risk_mean": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_support_mean": torch.zeros((), device=device, dtype=dtype),
        }
        risk_mean, support_mean, observed = self.get_boundary_history(min_observations)
        risk_values = risk_mean.reshape(-1)
        support_values = support_mean.reshape(-1)
        observed_values = observed.reshape(-1)
        opacity = self.get_opacity.reshape(-1)
        max_scale = self.get_scaling.max(dim=1).values.reshape(-1)
        candidates = (
            observed_values
            & (risk_values >= float(risk_threshold))
            & (opacity >= float(min_opacity))
            & (max_scale >= float(min_scale))
        )
        if support_veto:
            protected = candidates & (support_values >= float(support_threshold))
            stats["d25_boundary_reset_support_vetoed"] = protected.sum().to(dtype=dtype)
            candidates = candidates & ~protected
        candidate_indices = torch.nonzero(candidates, as_tuple=False).flatten()
        stats["d25_boundary_reset_candidates"] = torch.as_tensor(float(candidate_indices.numel()), device=device, dtype=dtype)
        if candidate_indices.numel() <= 0:
            return stats
        selected_cap = int(candidate_indices.numel())
        if float(max_frac) > 0.0:
            selected_cap = min(selected_cap, max(1, int(self.get_xyz.shape[0] * float(max_frac))))
        if int(max_points) > 0:
            selected_cap = min(selected_cap, int(max_points))
        if selected_cap <= 0:
            return stats
        scores = risk_values[candidate_indices] * opacity[candidate_indices] * max_scale[candidate_indices]
        if candidate_indices.numel() > selected_cap:
            selected_indices = candidate_indices[torch.topk(scores, selected_cap, largest=True, sorted=False).indices]
        else:
            selected_indices = candidate_indices
        target = min(max(float(target_opacity), 1e-4), 0.2)
        opacities_new = self._opacity.detach().clone()
        target_tensor = torch.full((selected_indices.shape[0], 1), target, device=device, dtype=dtype)
        opacities_new[selected_indices] = self.inverse_opacity_activation(target_tensor)
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
        stats["d25_boundary_reset_applied"] = torch.as_tensor(float(selected_indices.numel()), device=device, dtype=dtype)
        stats["d25_boundary_reset_risk_mean"] = risk_values[selected_indices].mean().detach()
        stats["d25_boundary_reset_support_mean"] = support_values[selected_indices].mean().detach()
        return stats

    def apply_sky_risk_filter(
        self,
        selected_pts_mask,
        sky_risk,
        sky_risk_threshold,
        structure_support=None,
        structure_support_threshold=0.20,
        structure_support_strength=1.0,
        structure_support_densify_relief=False,
        structure_support_relief_floor=0.0,
        structure_support_relief_require_threshold=False,
        category_support_thresholds=None,
        category_support_strengths=None,
        category_support_relief_floors=None,
        category_support_require_thresholds=None,
    ):
        category_stats = {}
        if sky_risk is None or float(sky_risk_threshold) > 1.0:
            return selected_pts_mask, 0, 0, 0.0, 0, 0, 0, category_stats
        risk_values = torch.zeros_like(selected_pts_mask, dtype=self.get_xyz.dtype)
        sky_risk = sky_risk.detach().to(device=risk_values.device, dtype=risk_values.dtype).reshape(-1)
        count = min(risk_values.shape[0], sky_risk.shape[0])
        if count > 0:
            risk_values[:count] = sky_risk[:count]
        effective_risk = risk_values
        relieved_count = 0
        effective_mean = 0.0
        eligible_count = 0
        ineligible_support_count = 0
        floor_capped_count = 0
        if structure_support_densify_relief and structure_support is not None:
            support = structure_support.detach().to(device=risk_values.device, dtype=risk_values.dtype)
            if support.dim() == 1:
                support = support.reshape(-1, 1)
            else:
                support = support.reshape(support.shape[0], -1)
            category_policy_active = (
                support.shape[1] > 1
                and category_support_thresholds is not None
                and category_support_strengths is not None
                and category_support_relief_floors is not None
                and category_support_require_thresholds is not None
            )
            if category_policy_active:
                channels = min(
                    support.shape[1],
                    len(category_support_thresholds),
                    len(category_support_strengths),
                    len(category_support_relief_floors),
                    len(category_support_require_thresholds),
                )
                support_values = torch.zeros((risk_values.shape[0], channels), device=risk_values.device, dtype=risk_values.dtype)
                support_count = min(support_values.shape[0], support.shape[0])
                if support_count > 0 and channels > 0:
                    support_values[:support_count, :channels] = support[:support_count, :channels].clamp(0.0, 1.0)
                category_names = ("roof_sky_boundary", "plaque_structure", "tiles_eaves")
                effective_candidates = [risk_values]
                base_blocked = selected_pts_mask & (risk_values > float(sky_risk_threshold))
                relieved_any = torch.zeros_like(selected_pts_mask, dtype=torch.bool)
                active_any = torch.zeros_like(selected_pts_mask, dtype=torch.bool)
                for channel in range(channels):
                    name = category_names[channel] if channel < len(category_names) else f"category_{channel}"
                    threshold = float(category_support_thresholds[channel])
                    strength = min(max(float(category_support_strengths[channel]), 0.0), 1.0)
                    relief_floor = min(max(float(category_support_relief_floors[channel]), 0.0), 1.0)
                    require_threshold = bool(category_support_require_thresholds[channel])
                    channel_support = support_values[:, channel]
                    support_positive = selected_pts_mask & (channel_support > 0.0)
                    eligible_mask = support_positive & (channel_support >= threshold) if require_threshold else support_positive
                    ineligible_mask = support_positive & ~eligible_mask
                    eligible_count += int(eligible_mask.sum().item())
                    ineligible_support_count += int(ineligible_mask.sum().item())
                    eligible_support = torch.where(eligible_mask, channel_support, torch.zeros_like(channel_support))
                    raw_effective = (risk_values * (1.0 - strength * eligible_support)).clamp(0.0, 1.0)
                    floor_effective = (risk_values * relief_floor).clamp(0.0, 1.0)
                    capped_mask = eligible_mask & (raw_effective < floor_effective)
                    floor_capped_count += int(capped_mask.sum().item())
                    channel_effective = torch.where(eligible_mask, torch.maximum(raw_effective, floor_effective), risk_values)
                    effective_candidates.append(channel_effective)
                    channel_relieved = base_blocked & (channel_effective <= float(sky_risk_threshold)) & eligible_mask
                    relieved_any = relieved_any | channel_relieved
                    active_any = active_any | eligible_mask
                    category_stats[f"sky_densify_risk_d15_{name}_eligible_points"] = int(eligible_mask.sum().item())
                    category_stats[f"sky_densify_risk_d15_{name}_relieved"] = int(channel_relieved.sum().item())
                    category_stats[f"sky_densify_risk_d15_{name}_floor_capped"] = int(capped_mask.sum().item())
                effective_risk = torch.stack(effective_candidates, dim=0).min(dim=0).values
                relieved_count = int(relieved_any.sum().item())
                if active_any.any():
                    effective_mean = float(effective_risk[active_any].mean().detach().item())
            else:
                support_values = torch.zeros_like(risk_values)
                support_flat = support.reshape(-1)
                support_count = min(support_values.shape[0], support_flat.shape[0])
                if support_count > 0:
                    support_values[:support_count] = support_flat[:support_count].clamp(0.0, 1.0)
                threshold = float(structure_support_threshold)
                support_positive = selected_pts_mask & (support_values > 0.0)
                eligible_mask = support_positive
                if structure_support_relief_require_threshold:
                    eligible_mask = support_positive & (support_values >= threshold)
                    ineligible_support_count = int((support_positive & ~eligible_mask).sum().item())
                eligible_count = int(eligible_mask.sum().item())
                eligible_support = torch.where(eligible_mask, support_values, torch.zeros_like(support_values))
                strength = min(max(float(structure_support_strength), 0.0), 1.0)
                raw_effective = (risk_values * (1.0 - strength * eligible_support)).clamp(0.0, 1.0)
                relief_floor = min(max(float(structure_support_relief_floor), 0.0), 1.0)
                if relief_floor > 0.0:
                    floor_effective = (risk_values * relief_floor).clamp(0.0, 1.0)
                    capped_mask = selected_pts_mask & (raw_effective < floor_effective)
                    floor_capped_count = int(capped_mask.sum().item())
                    effective_risk = torch.maximum(raw_effective, floor_effective)
                else:
                    effective_risk = raw_effective
                base_blocked = selected_pts_mask & (risk_values > float(sky_risk_threshold))
                relieved_mask = base_blocked & (effective_risk <= float(sky_risk_threshold)) & (support_values >= threshold)
                relieved_count = int(relieved_mask.sum().item())
                active_mask = selected_pts_mask & (eligible_support > 0.0)
                if active_mask.any():
                    effective_mean = float(effective_risk[active_mask].mean().detach().item())
        blocked_mask = selected_pts_mask & (effective_risk > float(sky_risk_threshold))
        return selected_pts_mask & ~blocked_mask, int(blocked_mask.sum().item()), relieved_count, effective_mean, eligible_count, ineligible_support_count, floor_capped_count, category_stats

    def build_inherited_history_buffers(self, selected_pts_mask, repeat_count=1, inherit_children=False, inherit_decay=1.0, inherit_denom_cap=0, inherit_scope="all"):
        if not inherit_children:
            return {}, 0, 0.0, 0, 0
        selected_pts_mask = selected_pts_mask.detach().to(device=self.get_xyz.device).bool().reshape(-1)
        selected_count = int(selected_pts_mask.sum().item())
        if selected_count <= 0:
            return {}, 0, 0.0, 0, 0
        repeat_count = max(int(repeat_count), 1)
        child_count = selected_count * repeat_count
        decay = max(float(inherit_decay), 0.0)
        denom_cap = int(inherit_denom_cap)
        scope = str(inherit_scope)
        if scope not in ("all", "support_only"):
            raise ValueError(f"Unknown sky_densify_risk_structure_support_inherit_scope: {scope}")

        def _select_buffer(buffer, is_denom=False):
            if buffer is None or buffer.numel() <= 0 or buffer.shape[0] < selected_pts_mask.shape[0]:
                return None
            selected = buffer[:selected_pts_mask.shape[0]][selected_pts_mask].detach().clone()
            selected = selected.repeat(repeat_count, 1)
            if is_denom and denom_cap > 0:
                selected = selected.clamp(max=float(denom_cap))
            elif not is_denom:
                selected = selected * decay
            return selected

        inherited = {
            "new_structure_support_accum": _select_buffer(self.structure_support_accum),
            "new_structure_support_denom": _select_buffer(self.structure_support_denom, is_denom=True),
            "new_structure_support_max": _select_buffer(self.structure_support_max),
        }
        risk_children = 0
        reset_children = 0
        if scope == "all":
            inherited.update({
                "new_sky_risk_accum": _select_buffer(self.sky_risk_accum),
                "new_sky_risk_denom": _select_buffer(self.sky_risk_denom, is_denom=True),
                "new_sky_risk_max": _select_buffer(self.sky_risk_max),
                "new_sky_reset_risk_accum": _select_buffer(self.sky_reset_risk_accum),
                "new_sky_reset_risk_denom": _select_buffer(self.sky_reset_risk_denom, is_denom=True),
                "new_sky_reset_risk_max": _select_buffer(self.sky_reset_risk_max),
            })
            risk_children = child_count
            reset_children = child_count
        support_buffer = inherited["new_structure_support_max"]
        support_mean = float(support_buffer.mean().detach().item()) if support_buffer is not None and support_buffer.numel() > 0 else 0.0
        return inherited, child_count, support_mean, risk_children, reset_children

    def densify_and_split(
        self,
        grads,
        grad_threshold,
        scene_extent,
        N=2,
        max_new_points=0,
        max_total_points=0,
        sky_risk=None,
        sky_risk_threshold=1.1,
        structure_support=None,
        structure_support_threshold=0.20,
        structure_support_strength=1.0,
        structure_support_densify_relief=False,
        structure_support_inherit_children=False,
        structure_support_inherit_decay=1.0,
        structure_support_inherit_denom_cap=0,
        structure_support_inherit_scope="all",
        structure_support_relief_floor=0.0,
        structure_support_relief_require_threshold=False,
        category_support_thresholds=None,
        category_support_strengths=None,
        category_support_relief_floors=None,
        category_support_require_thresholds=None,
        d25_boundary_lifecycle=False,
        d25_boundary_min_observations=2,
        d25_boundary_risk_threshold=0.50,
        d25_boundary_support_threshold=0.20,
        d25_boundary_support_strength=1.0,
    ):
        n_init_points = self.get_xyz.shape[0]
        blocked_count = 0
        relieved_count = 0
        effective_mean = 0.0
        relief_eligible_count = 0
        relief_ineligible_count = 0
        relief_floor_capped_count = 0
        d25_stats = {}
        remaining_total = max_total_points - n_init_points if max_total_points and max_total_points > 0 else None
        if remaining_total is not None and remaining_total <= 0:
            return 0, blocked_count, relieved_count, effective_mean, 0, 0.0, 0, 0, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, {}, d25_stats
        if max_new_points and max_new_points > 0:
            allowed_new_points = max_new_points
            if remaining_total is not None:
                allowed_new_points = min(allowed_new_points, remaining_total)
        else:
            allowed_new_points = remaining_total
        if allowed_new_points is not None:
            allowed_selected_points = allowed_new_points // N
            if allowed_selected_points <= 0:
                return 0, blocked_count, relieved_count, effective_mean, 0, 0.0, 0, 0, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, {}, d25_stats
        else:
            allowed_selected_points = 0

        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        selected_pts_mask, blocked_count, relieved_count, effective_mean, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats = self.apply_sky_risk_filter(
            selected_pts_mask,
            sky_risk,
            sky_risk_threshold,
            structure_support=structure_support,
            structure_support_threshold=structure_support_threshold,
            structure_support_strength=structure_support_strength,
            structure_support_densify_relief=structure_support_densify_relief,
            structure_support_relief_floor=structure_support_relief_floor,
            structure_support_relief_require_threshold=structure_support_relief_require_threshold,
            category_support_thresholds=category_support_thresholds,
            category_support_strengths=category_support_strengths,
            category_support_relief_floors=category_support_relief_floors,
            category_support_require_thresholds=category_support_require_thresholds,
        )
        if d25_boundary_lifecycle:
            selected_pts_mask, d25_blocked, d25_relieved, d25_risk_mean, d25_support_mean, d25_observed = self.apply_boundary_risk_filter(
                selected_pts_mask,
                d25_boundary_min_observations,
                d25_boundary_risk_threshold,
                d25_boundary_support_threshold,
                d25_boundary_support_strength,
            )
            d25_stats = {
                "d25_boundary_observed_points": d25_observed.sum().to(dtype=self.get_xyz.dtype),
                "d25_boundary_risk_mean": d25_risk_mean[d25_observed].mean().detach() if d25_observed.any() else torch.zeros((), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_support_mean": d25_support_mean[d25_observed].mean().detach() if d25_observed.any() else torch.zeros((), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_split_blocked": torch.as_tensor(float(d25_blocked), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_split_support_relieved": torch.as_tensor(float(d25_relieved), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
            }
        selected_pts_mask = self.cap_densification_mask(selected_pts_mask, padded_grad, allowed_selected_points)
        selected_count = int(selected_pts_mask.sum().item())
        if selected_count == 0:
            return 0, blocked_count, relieved_count, effective_mean, 0, 0.0, 0, 0, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats, d25_stats

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:,:1])], dim=-1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_dc2 = self._features_dc2[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_features_rest2 = self._features_rest2[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_weights_for_frequency_angle = self._weights_for_frequency_angle[selected_pts_mask].repeat(N,1)
        new_frequency_lengths = self._frequency_lengths[selected_pts_mask].repeat(N,1)
        new_phases = self._phases[selected_pts_mask].repeat(N,1)
        if self.gabor_split_mode == "preserve_texture":
            new_frequency_lengths, new_phases = transport_split_texture(
                self._xyz[selected_pts_mask].repeat(N,1),
                self.get_scaling[selected_pts_mask].repeat(N,1), new_rotation,
                new_frequency_lengths, new_phases, new_xyz, torch.exp(new_scaling))
        inherited_buffers, inherited_children, inherited_support_mean, inherited_risk_children, inherited_reset_children = self.build_inherited_history_buffers(
            selected_pts_mask,
            repeat_count=N,
            inherit_children=structure_support_inherit_children,
            inherit_decay=structure_support_inherit_decay,
            inherit_denom_cap=structure_support_inherit_denom_cap,
            inherit_scope=structure_support_inherit_scope,
        )

        self.densification_postfix(
            new_xyz, 
            new_features_dc, 
            new_features_dc2, 
            new_features_rest, 
            new_features_rest2, 
            new_opacity, 
            new_weights_for_frequency_angle, 
            new_frequency_lengths, 
            new_phases,
            new_scaling,
            new_rotation,
            **inherited_buffers,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_count, device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        return N * selected_count, blocked_count, relieved_count, effective_mean, inherited_children, inherited_support_mean, inherited_risk_children, inherited_reset_children, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats, d25_stats

    def densify_and_clone(
        self,
        grads,
        grad_threshold,
        scene_extent,
        max_new_points=0,
        max_total_points=0,
        sky_risk=None,
        sky_risk_threshold=1.1,
        structure_support=None,
        structure_support_threshold=0.20,
        structure_support_strength=1.0,
        structure_support_densify_relief=False,
        structure_support_inherit_children=False,
        structure_support_inherit_decay=1.0,
        structure_support_inherit_denom_cap=0,
        structure_support_inherit_scope="all",
        structure_support_relief_floor=0.0,
        structure_support_relief_require_threshold=False,
        category_support_thresholds=None,
        category_support_strengths=None,
        category_support_relief_floors=None,
        category_support_require_thresholds=None,
        d25_boundary_lifecycle=False,
        d25_boundary_min_observations=2,
        d25_boundary_risk_threshold=0.50,
        d25_boundary_support_threshold=0.20,
        d25_boundary_support_strength=1.0,
        clone_min_opacity=0.,
    ):
        n_init_points = self.get_xyz.shape[0]
        blocked_count = 0
        relieved_count = 0
        effective_mean = 0.0
        relief_eligible_count = 0
        relief_ineligible_count = 0
        relief_floor_capped_count = 0
        d25_stats = {}
        remaining_total = max_total_points - n_init_points if max_total_points and max_total_points > 0 else None
        if remaining_total is not None and remaining_total <= 0:
            return 0, blocked_count, relieved_count, effective_mean, 0, 0.0, 0, 0, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, {}, d25_stats
        if max_new_points and max_new_points > 0:
            allowed_new_points = max_new_points
            if remaining_total is not None:
                allowed_new_points = min(allowed_new_points, remaining_total)
        else:
            allowed_new_points = remaining_total or 0

        # Extract points that satisfy the gradient condition
        grad_norm = torch.norm(grads, dim=-1)
        selected_pts_mask = torch.where(grad_norm >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        selected_pts_mask, blocked_count, relieved_count, effective_mean, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats = self.apply_sky_risk_filter(
            selected_pts_mask,
            sky_risk,
            sky_risk_threshold,
            structure_support=structure_support,
            structure_support_threshold=structure_support_threshold,
            structure_support_strength=structure_support_strength,
            structure_support_densify_relief=structure_support_densify_relief,
            structure_support_relief_floor=structure_support_relief_floor,
            structure_support_relief_require_threshold=structure_support_relief_require_threshold,
            category_support_thresholds=category_support_thresholds,
            category_support_strengths=category_support_strengths,
            category_support_relief_floors=category_support_relief_floors,
            category_support_require_thresholds=category_support_require_thresholds,
        )
        if d25_boundary_lifecycle:
            selected_pts_mask, d25_blocked, d25_relieved, d25_risk_mean, d25_support_mean, d25_observed = self.apply_boundary_risk_filter(
                selected_pts_mask,
                d25_boundary_min_observations,
                d25_boundary_risk_threshold,
                d25_boundary_support_threshold,
                d25_boundary_support_strength,
            )
            d25_stats = {
                "d25_boundary_observed_points": d25_observed.sum().to(dtype=self.get_xyz.dtype),
                "d25_boundary_risk_mean": d25_risk_mean[d25_observed].mean().detach() if d25_observed.any() else torch.zeros((), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_support_mean": d25_support_mean[d25_observed].mean().detach() if d25_observed.any() else torch.zeros((), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_clone_blocked": torch.as_tensor(float(d25_blocked), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
                "d25_boundary_clone_support_relieved": torch.as_tensor(float(d25_relieved), device=self.get_xyz.device, dtype=self.get_xyz.dtype),
            }
        share = getattr(self, "share_clone_opacity", False)
        budget = getattr(self, "budget_clone_opacity", False)
        if budget:
            from utils.gabor_receiver import budget_clone_logits
            parent, child, viable = budget_clone_logits(self._opacity.detach(), clone_min_opacity)
            selected_pts_mask &= viable
        elif share:
            from utils.gabor_receiver import shared_clone_logits
            parent = child = shared_clone_logits(self._opacity.detach())
            # Keep the unsplit parent if both copies would be culled immediately.
            selected_pts_mask &= child.sigmoid().flatten() >= clone_min_opacity
        selected_pts_mask = self.cap_densification_mask(selected_pts_mask, grad_norm, allowed_new_points)
        selected_count = int(selected_pts_mask.sum().item())
        if selected_count == 0:
            return 0, blocked_count, relieved_count, effective_mean, 0, 0.0, 0, 0, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats, d25_stats

        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_dc2 = self._features_dc2[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_features_rest2 = self._features_rest2[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        if share or budget:
            new_opacities = child[selected_pts_mask]
            with torch.no_grad():
                self._opacity[selected_pts_mask] = parent[selected_pts_mask]
        new_weights_for_frequency_angle = self._weights_for_frequency_angle[selected_pts_mask]
        new_frequency_lengths = self._frequency_lengths[selected_pts_mask]
        new_phases = self._phases[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        inherited_buffers, inherited_children, inherited_support_mean, inherited_risk_children, inherited_reset_children = self.build_inherited_history_buffers(
            selected_pts_mask,
            repeat_count=1,
            inherit_children=structure_support_inherit_children,
            inherit_decay=structure_support_inherit_decay,
            inherit_denom_cap=structure_support_inherit_denom_cap,
            inherit_scope=structure_support_inherit_scope,
        )

        self.densification_postfix(
            new_xyz,
            new_features_dc,
            new_features_dc2,
            new_features_rest,
            new_features_rest2,
            new_opacities,
            new_weights_for_frequency_angle,
            new_frequency_lengths,
            new_phases,
            new_scaling,
            new_rotation,
            **inherited_buffers,
        )
        return selected_count, blocked_count, relieved_count, effective_mean, inherited_children, inherited_support_mean, inherited_risk_children, inherited_reset_children, relief_eligible_count, relief_ineligible_count, relief_floor_capped_count, category_stats, d25_stats

    def densify_and_prune(
        self,
        max_grad,
        min_opacity,
        extent,
        max_screen_size,
        max_new_points=0,
        max_total_points=0,
        sky_risk_enabled=False,
        sky_risk_clone_threshold=1.1,
        sky_risk_split_threshold=1.1,
        sky_risk_prune=False,
        sky_risk_prune_threshold=1.1,
        sky_risk_prune_opacity=0.03,
        sky_risk_min_observations=1,
        sky_risk_score_mode="mean",
        sky_risk_max_weight=0.5,
        iteration=None,
        sky_risk_opacity_reset=False,
        sky_risk_opacity_reset_start_iter=0,
        sky_risk_opacity_reset_interval=500,
        sky_risk_opacity_reset_threshold=0.50,
        sky_risk_opacity_reset_min_opacity=0.20,
        sky_risk_opacity_reset_target=0.03,
        sky_risk_opacity_reset_min_scale_frac=0.01,
        sky_risk_opacity_reset_max_frac=0.005,
        sky_risk_opacity_reset_max_points=2000,
        sky_risk_edge_aware_reset=False,
        sky_risk_edge_aware_reset_min_far_risk=0.50,
        sky_risk_edge_aware_reset_min_observations=2,
        sky_risk_edge_aware_reset_target=0.03,
        sky_risk_edge_aware_reset_min_opacity=0.20,
        sky_risk_edge_aware_reset_min_scale_frac=0.01,
        sky_risk_edge_aware_reset_max_frac=0.003,
        sky_risk_edge_aware_reset_max_points=1000,
        structure_support_enabled=False,
        structure_support=None,
        structure_support_threshold=0.20,
        structure_support_strength=1.0,
        structure_support_min_observations=2,
        structure_support_mode="max",
        structure_support_reset_source="same",
        structure_support_reset_veto=False,
        structure_support_densify_relief=False,
        structure_support_inherit_children=False,
        structure_support_inherit_decay=1.0,
        structure_support_inherit_denom_cap=0,
        structure_support_inherit_scope="all",
        structure_support_relief_floor=0.0,
        structure_support_relief_require_threshold=False,
        category_support_thresholds=None,
        category_support_strengths=None,
        category_support_relief_floors=None,
        category_support_require_thresholds=None,
        d25_boundary_lifecycle=False,
        d25_boundary_min_observations=2,
        d25_boundary_clone_threshold=0.50,
        d25_boundary_split_threshold=0.50,
        d25_boundary_support_threshold=0.20,
        d25_boundary_support_strength=1.0,
        d25_boundary_opacity_reset=False,
        d25_boundary_reset_start_iter=1500,
        d25_boundary_reset_interval=500,
        d25_boundary_reset_threshold=0.65,
        d25_boundary_reset_min_opacity=0.20,
        d25_boundary_reset_target=0.03,
        d25_boundary_reset_min_scale_frac=0.01,
        d25_boundary_reset_max_frac=0.001,
        d25_boundary_reset_max_points=256,
        d25_boundary_reset_support_veto=True,
        skip_boundary_reset=False,
    ):
        device = self.get_xyz.device
        dtype = self.get_xyz.dtype
        stats = {
            "sky_densify_risk_enabled": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_observed_points": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_max": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_score_mode_max": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_score_mode_mean_plus_max": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_max_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_max_value": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_clone_blocked": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_split_blocked": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_pruned": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_opacity_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_scale_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_opacity_reset_score_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_observed_points": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_opacity_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_scale_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_score_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_candidates_before_structure": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_structure_protected_candidates": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_edge_aware_reset_structure_support_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_observed_points": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_clone_structure_relieved": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_split_structure_relieved": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_effective_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_inherited_children": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_inherited_mean": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_clone_structure_inherited": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_split_structure_inherited": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_reset_source_none": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_reset_source_same": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_inherit_scope_all": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_support_inherit_scope_support_only": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_inherited_children": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_reset_inherited_children": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_relief_eligible_points": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_relief_ineligible_support_points": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_relief_floor_capped": torch.zeros((), device=device, dtype=dtype),
            "sky_densify_risk_structure_relief_effective_mean": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_enabled": torch.as_tensor(float(bool(d25_boundary_lifecycle)), device=device, dtype=dtype),
            "d25_boundary_observed_points": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_risk_mean": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_support_mean": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_clone_blocked": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_split_blocked": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_clone_support_relieved": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_split_support_relieved": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_skipped_global_reset": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_candidates": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_support_vetoed": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_applied": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_risk_mean": torch.zeros((), device=device, dtype=dtype),
            "d25_boundary_reset_support_mean": torch.zeros((), device=device, dtype=dtype),
        }
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        reset_source = str(structure_support_reset_source)
        if reset_source not in ("same", "none"):
            raise ValueError(f"Unknown sky_densify_risk_structure_support_reset_source: {reset_source}")
        if reset_source == "none":
            stats["sky_densify_risk_structure_support_reset_source_none"] = torch.ones((), device=device, dtype=dtype)
        else:
            stats["sky_densify_risk_structure_support_reset_source_same"] = torch.ones((), device=device, dtype=dtype)
        inherit_scope = str(structure_support_inherit_scope)
        if inherit_scope not in ("all", "support_only"):
            raise ValueError(f"Unknown sky_densify_risk_structure_support_inherit_scope: {inherit_scope}")
        if inherit_scope == "support_only":
            stats["sky_densify_risk_structure_support_inherit_scope_support_only"] = torch.ones((), device=device, dtype=dtype)
        else:
            stats["sky_densify_risk_structure_support_inherit_scope_all"] = torch.ones((), device=device, dtype=dtype)

        sky_risk = None
        if structure_support_enabled:
            required_support_observations = max(int(structure_support_min_observations), 1)
            if structure_support is None:
                structure_support = self.get_structure_support(required_support_observations, structure_support_mode)
            structure_support = structure_support.detach().to(device=device, dtype=dtype)
            if structure_support.dim() == 1:
                structure_support = structure_support.reshape(-1, 1)
            else:
                structure_support = structure_support.reshape(structure_support.shape[0], -1)
            structure_support_scalar = structure_support.max(dim=1).values if structure_support.shape[1] > 1 else structure_support.reshape(-1)
            if self.structure_support_denom.numel() > 0:
                support_observed = self.structure_support_denom >= required_support_observations
                support_observed_points = support_observed.any(dim=1) if support_observed.dim() > 1 else support_observed.reshape(-1)
                stats["sky_densify_risk_structure_support_observed_points"] = support_observed_points.sum().to(dtype=dtype)
                if support_observed_points.any():
                    stats["sky_densify_risk_structure_support_mean"] = structure_support_scalar[support_observed_points].mean().detach()
        if sky_risk_enabled:
            stats["sky_densify_risk_enabled"] = torch.ones((), device=device, dtype=dtype)
            if sky_risk_score_mode == "max":
                stats["sky_densify_risk_score_mode_max"] = torch.ones((), device=device, dtype=dtype)
            elif sky_risk_score_mode == "mean_plus_max":
                stats["sky_densify_risk_score_mode_mean_plus_max"] = torch.ones((), device=device, dtype=dtype)
            required_observations = max(int(sky_risk_min_observations), 1)
            sky_risk = self.get_sky_risk(required_observations, sky_risk_score_mode, sky_risk_max_weight).reshape(-1)
            sky_observed = (self.sky_risk_denom.reshape(-1) >= required_observations)
            observed_points = sky_observed.sum().to(dtype=dtype)
            stats["sky_densify_risk_observed_points"] = observed_points
            if sky_observed.any():
                observed_risk = sky_risk[sky_observed]
                observed_max_risk = self.sky_risk_max.reshape(-1)[sky_observed]
                stats["sky_densify_risk_mean"] = observed_risk.mean().detach()
                stats["sky_densify_risk_max"] = observed_risk.max().detach()
                stats["sky_densify_risk_max_mean"] = observed_max_risk.mean().detach()
                stats["sky_densify_risk_max_value"] = observed_max_risk.max().detach()
            if sky_risk_prune and float(sky_risk_prune_threshold) <= 1.0:
                risk_prune_mask = sky_observed & (sky_risk >= float(sky_risk_prune_threshold)) & (self.get_opacity.reshape(-1) < float(sky_risk_prune_opacity))
                risk_pruned = int(risk_prune_mask.sum().item())
                stats["sky_densify_risk_pruned"] = torch.as_tensor(float(risk_pruned), device=device, dtype=dtype)
                if risk_pruned > 0:
                    valid_points_mask = ~risk_prune_mask
                    self.prune_points(risk_prune_mask)
                    grads = grads[valid_points_mask]
                    sky_risk = sky_risk[valid_points_mask]
                    if structure_support_enabled and structure_support is not None:
                        structure_support = structure_support[valid_points_mask]
            interval = int(sky_risk_opacity_reset_interval)
            if (
                sky_risk_opacity_reset
                and iteration is not None
                and int(iteration) >= int(sky_risk_opacity_reset_start_iter)
                and interval > 0
                and int(iteration) % interval == 0
            ):
                reset_stats = self.reset_sky_risk_opacity(
                    sky_risk,
                    sky_risk_opacity_reset_threshold,
                    sky_risk_opacity_reset_min_opacity,
                    sky_risk_opacity_reset_target,
                    float(extent) * float(sky_risk_opacity_reset_min_scale_frac),
                    sky_risk_opacity_reset_max_frac,
                    sky_risk_opacity_reset_max_points,
                )
                stats.update(reset_stats)
            reset_observations = max(int(sky_risk_edge_aware_reset_min_observations), 1)
            if self.sky_reset_risk_denom.numel() > 0:
                sky_reset_observed = self.sky_reset_risk_denom.reshape(-1) >= reset_observations
                stats["sky_densify_risk_edge_aware_reset_observed_points"] = sky_reset_observed.sum().to(dtype=dtype)
            edge_interval = int(sky_risk_opacity_reset_interval)
            if (
                sky_risk_edge_aware_reset
                and iteration is not None
                and int(iteration) >= int(sky_risk_opacity_reset_start_iter)
                and edge_interval > 0
                and int(iteration) % edge_interval == 0
            ):
                reset_risk = self.get_sky_reset_risk(reset_observations).reshape(-1)
                reset_structure_support = structure_support if structure_support_enabled else None
                if reset_structure_support is not None and reset_structure_support.dim() > 1:
                    reset_structure_support = reset_structure_support.max(dim=1).values
                reset_veto_enabled = structure_support_enabled and structure_support_reset_veto
                if reset_source == "none":
                    reset_structure_support = None
                    reset_veto_enabled = False
                reset_stats = self.reset_edge_aware_sky_risk_opacity(
                    reset_risk,
                    sky_risk_edge_aware_reset_min_far_risk,
                    sky_risk_edge_aware_reset_min_opacity,
                    sky_risk_edge_aware_reset_target,
                    float(extent) * float(sky_risk_edge_aware_reset_min_scale_frac),
                    sky_risk_edge_aware_reset_max_frac,
                    sky_risk_edge_aware_reset_max_points,
                    structure_support=reset_structure_support,
                    structure_support_threshold=structure_support_threshold,
                    structure_support_strength=structure_support_strength,
                    structure_support_reset_veto=reset_veto_enabled,
                )
                stats.update(reset_stats)

        if d25_boundary_lifecycle:
            d25_risk_mean, d25_support_mean, d25_observed = self.get_boundary_history(d25_boundary_min_observations)
            stats["d25_boundary_observed_points"] = d25_observed.sum().to(dtype=dtype)
            if d25_observed.any():
                stats["d25_boundary_risk_mean"] = d25_risk_mean[d25_observed].mean().detach()
                stats["d25_boundary_support_mean"] = d25_support_mean[d25_observed].mean().detach()
            reset_interval = int(d25_boundary_reset_interval)
            if (
                d25_boundary_opacity_reset
                and iteration is not None
                and int(iteration) >= int(d25_boundary_reset_start_iter)
                and reset_interval > 0
                and int(iteration) % reset_interval == 0
            ):
                if skip_boundary_reset:
                    stats["d25_boundary_reset_skipped_global_reset"] = torch.ones((), device=device, dtype=dtype)
                else:
                    reset_stats = self.reset_boundary_risk_opacity(
                        min_observations=d25_boundary_min_observations,
                        risk_threshold=d25_boundary_reset_threshold,
                        support_threshold=d25_boundary_support_threshold,
                        min_opacity=d25_boundary_reset_min_opacity,
                        target_opacity=d25_boundary_reset_target,
                        min_scale=float(extent) * float(d25_boundary_reset_min_scale_frac),
                        max_frac=d25_boundary_reset_max_frac,
                        max_points=d25_boundary_reset_max_points,
                        support_veto=d25_boundary_reset_support_veto,
                    )
                    stats.update(reset_stats)

        cloned, clone_blocked, clone_relieved, clone_effective_mean, clone_inherited, clone_inherited_mean, clone_risk_inherited, clone_reset_inherited, clone_relief_eligible, clone_relief_ineligible, clone_relief_floor_capped, clone_category_stats, clone_d25_stats = self.densify_and_clone(
            grads,
            max_grad,
            extent,
            max_new_points,
            max_total_points,
            sky_risk=sky_risk,
            sky_risk_threshold=sky_risk_clone_threshold,
            clone_min_opacity=min_opacity,
            structure_support=structure_support if structure_support_enabled else None,
            structure_support_threshold=structure_support_threshold,
            structure_support_strength=structure_support_strength,
            structure_support_densify_relief=structure_support_enabled and structure_support_densify_relief,
            structure_support_inherit_children=structure_support_inherit_children,
            structure_support_inherit_decay=structure_support_inherit_decay,
            structure_support_inherit_denom_cap=structure_support_inherit_denom_cap,
            structure_support_inherit_scope=inherit_scope,
            structure_support_relief_floor=structure_support_relief_floor,
            structure_support_relief_require_threshold=structure_support_relief_require_threshold,
            category_support_thresholds=category_support_thresholds,
            category_support_strengths=category_support_strengths,
            category_support_relief_floors=category_support_relief_floors,
            category_support_require_thresholds=category_support_require_thresholds,
            d25_boundary_lifecycle=d25_boundary_lifecycle,
            d25_boundary_min_observations=d25_boundary_min_observations,
            d25_boundary_risk_threshold=d25_boundary_clone_threshold,
            d25_boundary_support_threshold=d25_boundary_support_threshold,
            d25_boundary_support_strength=d25_boundary_support_strength,
        )
        remaining_new_points = max(max_new_points - cloned, 0) if max_new_points and max_new_points > 0 else 0
        split_blocked = 0
        split_relieved = 0
        split_effective_mean = 0.0
        split_inherited = 0
        split_inherited_mean = 0.0
        split_risk_inherited = 0
        split_reset_inherited = 0
        split_relief_eligible = 0
        split_relief_ineligible = 0
        split_relief_floor_capped = 0
        split_category_stats = {}
        split_d25_stats = {}
        if not (max_new_points and max_new_points > 0 and remaining_new_points <= 0):
            _, split_blocked, split_relieved, split_effective_mean, split_inherited, split_inherited_mean, split_risk_inherited, split_reset_inherited, split_relief_eligible, split_relief_ineligible, split_relief_floor_capped, split_category_stats, split_d25_stats = self.densify_and_split(
                grads,
                max_grad,
                extent,
                max_new_points=remaining_new_points,
                max_total_points=max_total_points,
                sky_risk=sky_risk,
                sky_risk_threshold=sky_risk_split_threshold,
                structure_support=structure_support if structure_support_enabled else None,
                structure_support_threshold=structure_support_threshold,
                structure_support_strength=structure_support_strength,
                structure_support_densify_relief=structure_support_enabled and structure_support_densify_relief,
                structure_support_inherit_children=structure_support_inherit_children,
                structure_support_inherit_decay=structure_support_inherit_decay,
                structure_support_inherit_denom_cap=structure_support_inherit_denom_cap,
                structure_support_inherit_scope=inherit_scope,
                structure_support_relief_floor=structure_support_relief_floor,
                structure_support_relief_require_threshold=structure_support_relief_require_threshold,
                category_support_thresholds=category_support_thresholds,
                category_support_strengths=category_support_strengths,
                category_support_relief_floors=category_support_relief_floors,
                category_support_require_thresholds=category_support_require_thresholds,
                d25_boundary_lifecycle=d25_boundary_lifecycle,
                d25_boundary_min_observations=d25_boundary_min_observations,
                d25_boundary_risk_threshold=d25_boundary_split_threshold,
                d25_boundary_support_threshold=d25_boundary_support_threshold,
                d25_boundary_support_strength=d25_boundary_support_strength,
            )
        for stat_name in ("d25_boundary_observed_points", "d25_boundary_risk_mean", "d25_boundary_support_mean"):
            values = [entry[stat_name] for entry in (clone_d25_stats, split_d25_stats) if stat_name in entry]
            if values:
                stats[stat_name] = torch.stack(values).max()
        for stat_name in ("d25_boundary_clone_blocked", "d25_boundary_clone_support_relieved"):
            if stat_name in clone_d25_stats:
                stats[stat_name] = clone_d25_stats[stat_name]
        for stat_name in ("d25_boundary_split_blocked", "d25_boundary_split_support_relieved"):
            if stat_name in split_d25_stats:
                stats[stat_name] = split_d25_stats[stat_name]
        stats["sky_densify_risk_clone_blocked"] = torch.as_tensor(float(clone_blocked), device=device, dtype=dtype)
        stats["sky_densify_risk_split_blocked"] = torch.as_tensor(float(split_blocked), device=device, dtype=dtype)
        stats["sky_densify_risk_clone_structure_relieved"] = torch.as_tensor(float(clone_relieved), device=device, dtype=dtype)
        stats["sky_densify_risk_split_structure_relieved"] = torch.as_tensor(float(split_relieved), device=device, dtype=dtype)
        stats["sky_densify_risk_clone_structure_inherited"] = torch.as_tensor(float(clone_inherited), device=device, dtype=dtype)
        stats["sky_densify_risk_split_structure_inherited"] = torch.as_tensor(float(split_inherited), device=device, dtype=dtype)
        inherited_children = clone_inherited + split_inherited
        stats["sky_densify_risk_structure_support_inherited_children"] = torch.as_tensor(float(inherited_children), device=device, dtype=dtype)
        stats["sky_densify_risk_inherited_children"] = torch.as_tensor(float(clone_risk_inherited + split_risk_inherited), device=device, dtype=dtype)
        stats["sky_densify_risk_reset_inherited_children"] = torch.as_tensor(float(clone_reset_inherited + split_reset_inherited), device=device, dtype=dtype)
        stats["sky_densify_risk_structure_relief_eligible_points"] = torch.as_tensor(float(clone_relief_eligible + split_relief_eligible), device=device, dtype=dtype)
        stats["sky_densify_risk_structure_relief_ineligible_support_points"] = torch.as_tensor(float(clone_relief_ineligible + split_relief_ineligible), device=device, dtype=dtype)
        stats["sky_densify_risk_structure_relief_floor_capped"] = torch.as_tensor(float(clone_relief_floor_capped + split_relief_floor_capped), device=device, dtype=dtype)
        for stat_name in set(clone_category_stats.keys()) | set(split_category_stats.keys()):
            stats[stat_name] = torch.as_tensor(float(clone_category_stats.get(stat_name, 0) + split_category_stats.get(stat_name, 0)), device=device, dtype=dtype)
        inherited_means = [value for value in (clone_inherited_mean, split_inherited_mean) if value > 0.0]
        if inherited_means:
            stats["sky_densify_risk_structure_support_inherited_mean"] = torch.as_tensor(sum(inherited_means) / len(inherited_means), device=device, dtype=dtype)
        effective_means = [value for value in (clone_effective_mean, split_effective_mean) if value > 0.0]
        if effective_means:
            effective_mean_value = sum(effective_means) / len(effective_means)
            stats["sky_densify_risk_structure_effective_mean"] = torch.as_tensor(effective_mean_value, device=device, dtype=dtype)
            stats["sky_densify_risk_structure_relief_effective_mean"] = torch.as_tensor(effective_mean_value, device=device, dtype=dtype)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()
        return stats

    def add_densification_stats(self, viewspace_point_tensor, update_filter, gradient_weights=None):
        gradient_norm = torch.norm(viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True)
        if gradient_weights is not None:
            weights = gradient_weights.detach().to(device=gradient_norm.device, dtype=gradient_norm.dtype)
            if weights.ndim == 1:
                weights = weights[:, None]
            if weights.shape != self.xyz_gradient_accum.shape:
                raise ValueError(
                    "gradient_weights must have shape "
                    f"{tuple(self.xyz_gradient_accum.shape)}, got {tuple(weights.shape)}"
                )
            if not torch.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("gradient_weights must be finite and non-negative")
            gradient_norm = gradient_norm * weights[update_filter]
        self.xyz_gradient_accum[update_filter] += gradient_norm
        self.denom[update_filter] += 1
