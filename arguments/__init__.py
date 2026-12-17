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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                elif t == list:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, nargs='+', type=int if value and isinstance(value[0], int) else str)
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                elif t == list:
                    group.add_argument("--" + key, default=value, nargs='+', type=int if value and isinstance(value[0], int) else str)
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

def training_resolution(requested, checkpoint, default):
    """Fresh runs use the native grid. A resumed run inherits its recorded grid."""
    if requested is not None:
        return requested
    if checkpoint:
        import ast
        from pathlib import Path
        config = Path(checkpoint).parent / "cfg_args"
        if config.is_file():
            saved = ast.parse(config.read_text(), mode="eval").body
            for keyword in saved.keywords:
                if keyword.arg == "resolution":
                    return int(ast.literal_eval(keyword.value))
        # Standalone legacy checkpoints predate the native default.
        return -1
    return default


class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 0
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = 1
        self._white_background = False
        self.weight_maps = ""
        self.weight_map_scale = 1.0
        self.image_sampling_weights = ""
        self.image_loss_weights = ""
        self.data_device = "cuda"
        self.eval = False
        self.render_items = ['RGB', 'Alpha', 'Normal', 'Depth', 'Edge', 'Curvature']
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 0.0
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 10_000
        self.gabor_surface_scale = False
        self.gabor_track_position = False
        self.gabor_track_scale = False
        self.gabor_track_scale_recover = False
        self.gabor_track_direction = False
        self.gabor_track_all_rays = False
        self.gabor_track_support = False
        self.gabor_track_support_refresh = False
        self.gabor_track_support_density = False
        self.gabor_track_support_blend = False
        self.gabor_preserve_structure_grad = False
        self.gabor_track_transfer = False
        self.gabor_xyz_impulse_rms = 0.0
        self.gabor_track_all_seeds = False
        self.gabor_visibility_weight = 0.0
        self.gabor_seed_fit = False
        self.gabor_receiver_fit = False
        self.gabor_visibility_scale = False
        self.gabor_conflict_guard = False
        self.gabor_reprojection_band = False
        self.gabor_shared_support = False
        self.gabor_bounded_seed_fit = False
        self.gabor_share_clone_opacity = False
        self.gabor_budget_clone_opacity = False
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.weights_for_frequency_angle_lr = 0.001
        self.frequency_lengths_lr = 0.001
        self.phases_lr = 0.001
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.lambda_edge = 0.0
        self.lambda_gabor_angle = 0.0
        self.gabor_angle_bins = 4
        self.gabor_edge_threshold = 0.25
        self.gabor_angle_softness = 1.0
        self.gabor_subject_weighted = False
        self.gabor_angle_start_iter = 0
        self.gabor_angle_warmup_iters = 0
        self.gabor_angle_warmup_schedule = "linear"
        self.lambda_gabor_kernel_consistency = 0.0
        self.gabor_kernel_consistency_start_iter = 0
        self.gabor_kernel_consistency_warmup_iters = 0
        self.gabor_kernel_consistency_warmup_schedule = "linear"
        self.gabor_kernel_consistency_neighbors = 4
        self.gabor_kernel_consistency_max_points = 2048
        self.lambda_hfleak = 0.0
        self.hfleak_start_iter = 0
        self.hfleak_warmup_iters = 0
        self.hfleak_warmup_schedule = "linear"
        self.hfleak_low_bands = 1
        self.hfleak_h_percentile = 90.0
        self.hfleak_error_percentile = 90.0
        self.hfleak_weight_threshold = 0.5
        self.hfleak_lowconf_threshold = 0.5
        self.hfleak_shell_inner_pixels = 7
        self.hfleak_shell_outer_pixels = 24
        self.hfleak_min_gate_pixels = 16
        self.hfleak_error_weight = True
        self.hfleak_variant = "legacy"
        self.hfleak_blob_open_pixels = 1
        self.hfleak_blob_dilate_pixels = 0
        self.hfleak_core_protect_pixels = 12
        self.hfleak_max_gate_frac = 0.02
        self.hfleak_gate_mode = "and"
        self.hfleak_c1_edge_percentile = 85.0
        self.hfleak_c1_edge_dilate_pixels = 1
        self.hfleak_c1_edge_soft_width = 0.15
        self.hfleak_c1_min_edge_protect = 0.25
        self.hfleak_c1_core_dilate_pixels = 5
        self.hfleak_c1_protect_strength = 1.0
        self.hfleak_c3_edge_percentile = 85.0
        self.hfleak_c3_edge_dilate_pixels = 1
        self.hfleak_c3_edge_soft_width = 0.15
        self.hfleak_c3_min_edge_protect = 0.25
        self.hfleak_c3_core_dilate_pixels = 5
        self.hfleak_c3_shell_protect_strength = 1.0
        self.hfleak_c3_lowconf_protect_strength = 0.0
        self.hfleak_c3_texture_confidence_threshold = 0.5
        self.hfleak_c3b_lowconf_expand_pixels = 1
        self.hfleak_c3b_lowconf_expand_h_percentile = 85.0
        self.hfleak_c3b_lowconf_expand_error_percentile = 85.0
        self.hfleak_c3b_texture_keep_floor = 0.20
        self.hfleak_c3b_shell_protect_strength = 1.0
        self.hfleak_sky_edge_percentile = 70.0
        self.hfleak_sky_edge_dilate_pixels = 2
        self.hfleak_sky_low_edge_percentile = 60.0
        self.hfleak_sky_texture_window = 9
        self.hfleak_sky_texture_percentile = 60.0
        self.hfleak_sky_outer_pixels = 48
        self.hfleak_sky_expand_pixels = 1
        self.hfleak_sky_h_percentile = 90.0
        self.hfleak_sky_error_percentile = 90.0
        self.hfleak_sky_expand_h_percentile = 85.0
        self.hfleak_sky_expand_error_percentile = 85.0
        self.hfleak_sky_min_gate_pixels = 16
        self.hfleak_sky_max_gate_frac = 0.02
        self.lambda_sky_band = 0.0
        self.sky_band_start_iter = 0
        self.sky_band_warmup_iters = 0
        self.sky_band_warmup_schedule = "linear"
        self.sky_band_min_bands = 1
        self.sky_band_weight_threshold = 0.5
        self.sky_band_lowconf_threshold = 0.5
        self.sky_band_outer_pixels = 48
        self.sky_band_edge_percentile = 70.0
        self.sky_band_edge_dilate_pixels = 2
        self.sky_band_low_edge_percentile = 60.0
        self.sky_band_texture_window = 9
        self.sky_band_texture_percentile = 60.0
        self.sky_band_variant = "legacy"
        self.sky_band_inner_pixels = 0
        self.sky_band_subject_protect_pixels = 0
        self.sky_band_structure_protect_percentile = 100.0
        self.sky_band_structure_protect_dilate_pixels = 0
        self.sky_band_texture_protect_percentile = 100.0
        self.sky_band_texture_protect_dilate_pixels = 0
        self.sky_band_prior_open_pixels = 0
        self.sky_band_prior_max_frac = 0.0
        self.sky_band_cap_mode = "skip"
        self.sky_band_cap_scale_floor = 0.0
        self.sky_band_min_pixels = 16
        self.sky_band_min_points = 16
        self.sky_band_max_point_frac = 0.02
        self.sky_band_alpha_start = 0.75
        self.sky_band_alpha_end = 1.75
        self.sky_band_w05_protect = False
        self.sky_band_w05_protect_threshold = 0.05
        self.sky_band_w05_protect_dilate_pixels = 0
        self.sky_band_d3_protect = False
        self.sky_band_d3_protect_dilate_pixels = 3
        self.sky_band_d3_protect_blur_pixels = 1
        self.sky_band_d3_protect_strength = 0.50
        self.sky_band_d3_protect_threshold = 0.0
        self.lambda_sky_band_opacity_scale = 0.0
        self.sky_band_opacity_scale_start_iter = 0
        self.sky_band_opacity_scale_warmup_iters = 0
        self.sky_band_opacity_scale_warmup_schedule = "linear"
        self.sky_band_opacity_weight = 1.0
        self.sky_band_scale_weight = 0.10
        self.sky_band_scale_target = 0.015
        self.sky_densify_risk = False
        self.sky_densify_risk_start_iter = 0
        self.sky_densify_risk_min_observations = 2
        self.sky_densify_risk_clone_threshold = 1.1
        self.sky_densify_risk_split_threshold = 1.1
        self.sky_densify_risk_score_mode = "mean"
        self.sky_densify_risk_max_weight = 0.5
        self.sky_densify_risk_d3_protect = False
        self.sky_densify_risk_d3_protect_dilate_pixels = 3
        self.sky_densify_risk_d3_protect_blur_pixels = 1
        self.sky_densify_risk_d3_protect_strength = 0.75
        self.sky_densify_risk_prune = False
        self.sky_densify_risk_prune_threshold = 1.1
        self.sky_densify_risk_prune_opacity = 0.03
        self.sky_densify_risk_opacity_reset = False
        self.sky_densify_risk_opacity_reset_start_iter = 0
        self.sky_densify_risk_opacity_reset_interval = 500
        self.sky_densify_risk_opacity_reset_threshold = 0.50
        self.sky_densify_risk_opacity_reset_min_opacity = 0.20
        self.sky_densify_risk_opacity_reset_target = 0.03
        self.sky_densify_risk_opacity_reset_min_scale_frac = 0.01
        self.sky_densify_risk_opacity_reset_max_frac = 0.005
        self.sky_densify_risk_opacity_reset_max_points = 2000
        self.sky_densify_risk_edge_aware_reset = False
        self.sky_densify_risk_edge_aware_reset_protect_threshold = 0.05
        self.sky_densify_risk_edge_aware_reset_min_far_risk = 0.50
        self.sky_densify_risk_edge_aware_reset_min_observations = 2
        self.sky_densify_risk_edge_aware_reset_target = 0.03
        self.sky_densify_risk_edge_aware_reset_min_opacity = 0.20
        self.sky_densify_risk_edge_aware_reset_min_scale_frac = 0.01
        self.sky_densify_risk_edge_aware_reset_max_frac = 0.003
        self.sky_densify_risk_edge_aware_reset_max_points = 1000
        self.sky_densify_risk_structure_support = False
        self.sky_densify_risk_structure_support_source = "protect_seed"
        self.sky_densify_risk_structure_support_edge_min_percentile = -1.0
        self.sky_densify_risk_structure_support_texture_min_percentile = -1.0
        self.sky_densify_risk_structure_support_threshold = 0.20
        self.sky_densify_risk_structure_support_strength = 1.0
        self.sky_densify_risk_structure_support_min_observations = 2
        self.sky_densify_risk_structure_support_mode = "max"
        self.sky_densify_risk_structure_support_reset_source = "same"
        self.sky_densify_risk_structure_support_reset_veto = True
        self.sky_densify_risk_structure_support_densify_relief = True
        self.sky_densify_risk_structure_support_global_reset = False
        self.sky_densify_risk_structure_support_dilate_pixels = 0
        self.sky_densify_risk_structure_support_blur_pixels = 0
        self.sky_densify_risk_structure_support_inherit_children = False
        self.sky_densify_risk_structure_support_inherit_decay = 1.0
        self.sky_densify_risk_structure_support_inherit_denom_cap = 0
        self.sky_densify_risk_structure_support_inherit_scope = "all"
        self.sky_densify_risk_structure_support_relief_floor = 0.0
        self.sky_densify_risk_structure_support_relief_require_threshold = False
        self.w06_subject_densify = False
        self.w06_subject_densify_start_iter = 0
        self.w06_subject_densify_warmup_iters = 1000
        self.w06_subject_densify_warmup_schedule = "linear"
        self.w06_subject_densify_subject_weight = 2.0
        self.w06_subject_densify_background_weight = 0.25
        # W06-B1 maps are authored with a 0.12 background floor and 1.0 subject core.
        self.w06_subject_densify_map_floor = 0.12
        self.w06_subject_densify_map_ceiling = 1.0
        self.w06_subject_densify_min_pixels = 64
        self.w06_subject_densify_min_points = 16
        self.w06_subject_densify_mode = "gradient_scale"
        self.d14_spatial_relief = False
        self.d14_crop_spec = ""
        self.d14_relief_categories = "roof_sky_boundary,plaque_structure,tiles_eaves"
        self.d14_roof_sky_boundary_strength = 0.35
        self.d14_plaque_structure_strength = 1.0
        self.d14_tiles_eaves_strength = 0.75
        self.d14_edge_percentile = 70.0
        self.d14_texture_percentile = 60.0
        self.d14_texture_window = 9
        self.d14_support_dilate_pixels = 1
        self.d14_support_blur_pixels = 0
        self.d14_tiles_sky_prior_max = 0.35
        self.d14_min_mask_pixels = 16
        self.d15_category_relief = False
        self.d15_category_names = "roof_sky_boundary,plaque_structure,tiles_eaves"
        self.d15_category_support_mode = "max"
        self.d15_category_support_min_observations = 2
        self.d15_category_support_inherit_children = True
        self.d15_category_support_inherit_decay = 1.0
        self.d15_category_support_inherit_denom_cap = 0
        self.d15_category_support_inherit_scope = "support_only"
        self.d15_category_support_thresholds = "0.25,0.05,0.50"
        self.d15_category_support_strengths = "0.35,1.0,0.65"
        self.d15_category_relief_floors = "0.75,0.05,0.65"
        self.d15_category_require_thresholds = "true,false,true"
        self.d15_roof_strength = 0.35
        self.d15_plaque_strength = 1.0
        self.d15_tiles_strength = 0.75
        self.d15_roof_edge_percentile = 70.0
        self.d15_plaque_edge_percentile = 65.0
        self.d15_plaque_texture_percentile = 55.0
        self.d15_tiles_edge_percentile = 80.0
        self.d15_tiles_texture_percentile = 101.0
        self.d15_texture_window = 9
        self.d15_support_dilate_pixels = 0
        self.d15_support_blur_pixels = 0
        self.d15_tiles_sky_prior_max = 0.25
        self.d15_min_mask_pixels = 16
        self.lambda_d16_alpha_edge = 0.0
        self.d16_alpha_edge_start_iter = 0
        self.d16_alpha_edge_warmup_iters = 0
        self.d16_alpha_edge_warmup_schedule = "linear"
        self.d16_alpha_edge_categories = "roof_sky_boundary,plaque_structure,tiles_eaves"
        self.d16_alpha_edge_percentile = 80.0
        self.d16_gt_edge_percentile = 80.0
        self.d16_edge_tolerance_pixels = 2
        self.d16_edge_dilate_pixels = 0
        self.d16_edge_blur_pixels = 0
        self.d16_edge_min_mask_pixels = 16
        self.d16_alpha_precision_weight = 1.0
        self.d16_alpha_recall_weight = 1.0
        self.d16_row_profile_weight = 0.25
        self.d16_category_weights = "1.0,1.0,1.0"
        self.d16_alpha_edge_subject_weighted = False
        self.d16_alpha_edge_use_crop_masks = True
        self.lambda_d17_projected_structure = 0.0
        self.d17_projected_structure_start_iter = 0
        self.d17_projected_structure_warmup_iters = 0
        self.d17_projected_structure_warmup_schedule = "linear"
        self.d17_projected_structure_categories = "roof_sky_boundary,plaque_structure,tiles_eaves"
        self.d17_edge_percentile = 80.0
        self.d17_gt_edge_percentile = 80.0
        self.d17_edge_tolerance_pixels = 2
        self.d17_edge_dilate_pixels = 0
        self.d17_edge_blur_pixels = 0
        self.d17_min_mask_pixels = 16
        self.d17_max_shift_pixels = 16
        self.d17_shift_temperature = 0.02
        self.d17_category_weights = "1.0,1.0,1.0"
        self.d17_edge_f1_weight = 1.0
        self.d17_zero_profile_weight = 0.5
        self.d17_row_shift_weight = 1.0
        self.d17_col_profile_weight = 0.0
        self.d17_orientation_weight = 0.0
        self.d17_category_row_shift_weights = "1.0,0.25,0.5"
        self.d17_category_col_profile_weights = "0.0,0.5,1.0"
        self.d17_category_orientation_weights = "0.0,0.5,0.75"
        self.d17_projected_structure_subject_weighted = False
        self.d17_projected_structure_use_crop_masks = True
        self.d18_boundary_responsibility = False
        self.d18_boundary_categories = "roof_sky_boundary"
        self.d18_boundary_start_iter = 0
        self.d18_boundary_min_mask_pixels = 16
        self.d18_boundary_edge_percentile = 80.0
        self.d18_boundary_gt_edge_percentile = 80.0
        self.d18_boundary_tolerance_pixels = 2
        self.d18_boundary_max_shift_pixels = 16
        self.d18_boundary_shift_temperature = 0.02
        self.d18_boundary_shift_deadzone_pixels = 2.0
        self.d18_boundary_min_abs_shift_pixels = 4.0
        self.d18_boundary_risk_strength = 1.0
        self.d18_boundary_support_strength = 1.0
        self.d18_boundary_risk_to_reset = True
        self.d18_boundary_risk_to_sky_risk = False
        self.d18_boundary_support_to_structure = True
        self.d18_boundary_min_points = 16
        self.d18_boundary_use_crop_masks = True
        self.d18_boundary_subject_weighted = False
        # D25: multi-view boundary evidence controls Gaussian lifecycle.
        self.d25_boundary_lifecycle = False
        self.d25_boundary_start_iter = 0
        self.d25_boundary_categories = "roof_sky_boundary"
        self.d25_boundary_min_observed_points = 16
        self.d25_boundary_min_points = 16  # Backward-compatible alias for early local D25 drafts.
        self.d25_boundary_min_observations = 2
        self.d25_boundary_clone_threshold = 0.50
        self.d25_boundary_split_threshold = 0.50
        self.d25_boundary_support_threshold = 0.20
        self.d25_boundary_support_strength = 1.0
        self.d25_boundary_opacity_reset = False
        self.d25_boundary_reset_start_iter = 1500
        self.d25_boundary_reset_interval = 500
        self.d25_boundary_reset_threshold = 0.65
        self.d25_boundary_reset_min_opacity = 0.20
        self.d25_boundary_reset_target = 0.03
        self.d25_boundary_reset_min_scale_frac = 0.01
        self.d25_boundary_reset_max_frac = 0.001
        self.d25_boundary_reset_max_points = 256
        self.d25_boundary_reset_support_veto = True
        self.lambda_d18_boundary_point_pull = 0.0
        self.d18_boundary_point_pull_start_iter = 0
        self.d18_boundary_point_pull_warmup_iters = 0
        self.d18_boundary_point_pull_warmup_schedule = "linear"
        self.d18_boundary_point_pull_max_points = 2048
        self.d18_boundary_point_pull_shift_scale = 1.0
        self.d18_boundary_point_pull_stopgrad_responsibility = True
        self.lambda_d19_boundary_point_pull = 0.0
        self.d19_boundary_point_pull_start_iter = 0
        self.d19_boundary_point_pull_warmup_iters = 0
        self.d19_boundary_point_pull_warmup_schedule = "linear"
        self.d19_boundary_categories = "roof_sky_boundary"
        self.d19_boundary_point_pull_min_points = 16
        self.d19_boundary_point_pull_max_points = 512
        self.d19_boundary_point_pull_responsibility_threshold = 0.10
        self.d19_boundary_point_pull_min_abs_shift_pixels = 4.0
        self.d19_boundary_point_pull_max_abs_shift_pixels = 16.0
        self.d19_boundary_point_pull_shift_scale = 0.03
        self.d19_boundary_point_pull_max_pull_pixels = 0.35
        self.d19_boundary_point_pull_stopgrad_responsibility = True
        self.d19_boundary_use_crop_masks = True
        self.d19_boundary_subject_weighted = False
        self.d19_skip_sign_validation = False
        # D20: crop-local correction gating
        self.d20_gating_enabled = False
        self.d20_gating_reference_json = ""
        self.d20_gating_edge_dens_tolerance = 0.95
        self.d20_gating_higherr_dens_tolerance = 1.10
        self.d20_gating_check_every_n_iters = 10
        self.d20_gating_warmup_iters = 100
        self.d20_gating_mode = "soft"
        self.d20_gating_soft_width = 0.10
        self.d20_gating_crops = ""
        # D21: crop-local roof/sky HF guard
        self.d21_roofhf_guard_enabled = False
        self.d21_roofhf_guard_crops = ""
        self.lambda_d21_roofhf_guard = 0.0
        self.d21_roofhf_guard_start_iter = 0
        self.d21_roofhf_guard_warmup_iters = 50
        self.d21_roofhf_guard_warmup_schedule = "linear"
        self.d21_roofhf_guard_min_points = 16
        self.sky_densify_risk_min_pixels = 16
        self.sky_densify_risk_min_points = 16
        # D22 high-error region HF suppression
        self.lambda_d22_higherr_hf_suppression = 0.0
        self.d22_higherr_hf_crops = ""
        self.d22_higherr_hf_error_percentile = 95
        self.d22_higherr_hf_start_iter = 0
        self.d22_higherr_hf_warmup_iters = 100
        self.d22_higherr_hf_warmup_schedule = "linear"
        self.d22_higherr_hf_min_points = 8
        self.d22_higherr_hf_reference_json = ""
        self.d22_higherr_hf_loss_mode = "mean"
        self.d22_higherr_hf_frequency_threshold = 0.9
        self.d22_higherr_hf_targeting_mode = "exact"
        self.d22_higherr_hf_debug = False
        # D23 sky/roof color-pollution suppression
        self.lambda_d23_sky_pollution = 0.0
        self.d23_sky_pollution_crops = ""
        self.d23_sky_pollution_reference_json = ""
        self.d23_sky_pollution_targeting_mode = "exact"
        self.d23_sky_pollution_start_iter = 0
        self.d23_sky_pollution_warmup_iters = 50
        self.d23_sky_pollution_warmup_schedule = "linear"
        self.d23_sky_pollution_green_margin = 0.03
        self.d23_sky_pollution_dark_margin = 0.03
        self.d23_sky_pollution_blue_margin = 0.03
        self.d23_sky_pollution_chroma_eps = 0.05
        self.d23_sky_pollution_green_weight = 1.0
        self.d23_sky_pollution_dark_weight = 0.5
        self.d23_sky_pollution_blue_weight = 0.5
        self.d23_sky_pollution_chroma_weight = 0.25
        self.d23_sky_pollution_min_pixels = 16
        self.d23_sky_pollution_debug = False
        self.render_test_after_training = False
        self.render_test_limit = 0
        self.gabor_split_mode = "preserve_texture"  # legacy is only for explicit comparisons
        self.gabor_frequency_initial_cutoff = 0.0625  # cycles/pixel, all orientations
        self.hfleak_lowpass_cutoff = 0.125
        self.gabor_confidence_frequency_cutoff = 0.125
        self.lambda_gabor_confidence = 0.001
        self.gabor_frequency_warmup = False
        self.gabor_gate_detach_geometry = False
        self.gabor_frequency_warmup_start_iter = 0
        self.gabor_frequency_warmup_end_iter = 7000
        self.gabor_frequency_min_bands = 1
        self.gabor_frequency_schedule = "cosine"
        self.gabor_confidence_gate = False  # obsolete GT-conditioned forward; fails explicitly
        self.gabor_confidence_regularizer = False
        self.gabor_confidence_subject_threshold = 0.5
        self.gabor_confidence_erode_pixels = 5
        self.gabor_confidence_exclusion_pixels = 7
        self.gabor_confidence_mode = "hard"
        self.gabor_confidence_soft_width = 0.15
        self.gabor_confidence_soft_floor = 0.05
        self.gabor_confidence_soft_dilate_pixels = 3
        self.gabor_confidence_structure_gate = False
        self.gabor_confidence_structure_weight = 1.0
        self.gabor_confidence_structure_threshold = 0.20
        self.gabor_confidence_structure_width = 0.30
        self.gabor_confidence_structure_floor = 0.25
        self.gabor_confidence_structure_dilate_pixels = 1
        self.gabor_confidence_high_band_floor = 0.0
        self.gabor_confidence_asym_boundary = False
        self.gabor_confidence_inside_band_weight = 1.0
        self.gabor_confidence_outside_band_weight = 1.0
        self.gabor_confidence_shell_inner_pixels = 7
        self.gabor_confidence_shell_outer_pixels = 24
        self.gabor_confidence_shell_strength = 0.25
        self.gabor_confidence_shell_floor = 0.70
        self.gabor_confidence_shell_blur_pixels = 3
        self.gabor_confidence_band_gate = False
        self.gabor_confidence_band_alpha_start = 0.75
        self.gabor_confidence_band_alpha_end = 1.75
        # Legacy parser fields retained to detect incompatible configurations.
        self.gabor_freq_band_decoupling = False
        self.gabor_progressive_bands = [0, 1]
        self.gabor_structure_bands = [2, 3]
        self.gabor_confidence_start_iter = 0
        self.gabor_confidence_warmup_iters = 0
        self.gabor_confidence_warmup_schedule = "linear"
        self.lambda_dist = 0.0
        self.dist_start_iter = 3001
        self.dist_warmup_iters = 0
        self.dist_warmup_schedule = "linear"
        self.dist_mask_mode = "none"
        self.dist_mask_floor = 0.0
        self.dist_mask_threshold = 0.0
        self.dist_structure_protect = False
        self.dist_structure_source = "gt_edge_hf"
        self.dist_structure_edge_percentile = 75.0
        self.dist_structure_hf_percentile = 75.0
        self.dist_structure_protect_strength = 0.5
        self.dist_structure_soft_width = 0.15
        self.dist_structure_blur_pixels = 9
        self.lambda_normal = 0.05
        self.normal_start_iter = 7001
        self.normal_warmup_iters = 0
        self.normal_warmup_schedule = "linear"
        self.normal_mask_mode = "none"
        self.normal_mask_floor = 0.0
        self.normal_mask_threshold = 0.0
        self.regularizer_mask_min_pixels = 16
        self.opacity_cull = 0.05

        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 0 # Omitting densification!
        self.densify_grad_threshold = 0.0002
        self.safe_stop = False
        self.max_points = 0
        self.max_gpu_mem_gb = 0.0
        self.save_on_safe_stop = False
        self.stop_on_training_exception = False
        self.max_point_growth_per_densify = 0
        self.max_point_growth_ratio_per_densify = 0.0
        self.max_total_points = 0
        self.max_new_points_per_densify = 0
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
