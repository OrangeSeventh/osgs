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
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud, focal2fov, fov2focal
from utils.general_utils import strip_symmetric, build_scaling_rotation
import torch.nn.functional as F
from scene.dataset_readers import storePly
import cv2
# from pytorch3d.ops.points_normals import estimate_pointcloud_normals
import random
from utils.loss_utils import patch_norm_mse_loss, ranking_loss, cons_loss
import random
import torchvision
from sklearn.linear_model import LinearRegression


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        # ===== 置信度感知初始化的超参数 =====
        # 控制匹配点评分中深度误差和重投影误差的权重比
        self.init_lambda_depth = 0.6
        self.init_lambda_reproj = 0.4
        # 判断射线夹角是否足够大（角度过小时三角化不可靠）
        self.init_min_ray_angle_deg = 1.5
        # 控制两条最近点之间gap比例的置信度衰减速度
        self.init_gap_ratio_sigma = 0.05
        # 低于此置信度的匹配点直接过滤掉
        self.init_min_conf = 0.05
        # 是否启用置信度感知初始化（将匹配质量映射到不透明度和缩放参数）
        self.init_use_original_loss = True
        self.init_conf_aware_primitives = False
        # 只保留score低于此阈值的匹配点用于初始化
        self.init_score_keep_threshold = 0.1
        # 置信度感知初始化：不透明度范围
        self.init_conf_opacity_min = 0.05
        self.init_conf_opacity_max = 0.2
        # 置信度感知初始化：缩放乘数范围（高置信度→更小的高斯）
        self.init_conf_scale_mult_min = 0.85
        self.init_conf_scale_mult_max = 1.15
        # ==========
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        
        scal = self.scaling_activation(self._scaling)
        if hasattr(self, "bg_scaling") and self.bg_scaling.shape[0]>0:
            bg_scal = self.scaling_activation(self.bg_scaling)
            scal = torch.cat([scal, bg_scal])
        
        return scal
    
    @property
    def get_rotation(self):
        # print(self._rotation)
        rot = self.rotation_activation(self._rotation)
        if hasattr(self, "bg_rotation") and self.bg_rotation.shape[0]>0:
            bg_rot = self.rotation_activation(self.bg_rotation)
            rot = torch.cat([rot, bg_rot])
        
        return rot
    
    @property
    def get_xyz(self):
        xyz = self._rayo + self._rayd * self._zval
        if hasattr(self, "bg_xyz") and self.bg_xyz.shape[0]>0:
            xyz = torch.cat([xyz, self.bg_xyz])
        
        return xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        
        if hasattr(self, "bg_features_dc") and self.bg_features_dc.shape[0]>0:
            features_dc = torch.cat([features_dc, self.bg_features_dc])
            features_rest = torch.cat([features_rest, self.bg_features_rest])
        
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        
        opa = self.opacity_activation(self._opacity)
        if hasattr(self, "bg_opacity") and self.bg_opacity.shape[0]>0:
            bg_opa = self.opacity_activation(self.bg_opacity)
            opa = torch.cat ([opa, bg_opa])
        
        return opa
    
    # 周期性压低不透明度以抑制过拟合，factor 通常设为 0.99（新增）
    def opacity_decay(self, factor=0.99):
        # opacity = self.get_opacity * factor
        self._opacity.data = self.inverse_opacity_activation(self.opacity_activation(self._opacity)*factor)
        self.bg_opacity.data = self.inverse_opacity_activation(self.opacity_activation(self.bg_opacity)*factor)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
            
    def get_z_val(self):
        state_dict = {}
        for key, vgs in self.view_gs.items():
            state_dict[key] = {}
            for key1, v in vgs["match_infos"].items():
                state_dict[key][key1] = v["z_val"].data
            
        return state_dict
    
    def load_z_val(self, state_dicts):
        for key in self.view_gs.keys():
            for key1, v in self.view_gs[key]["match_infos"].items():
                self.view_gs[key]["match_infos"][key1]["z_val"] = nn.Parameter(state_dicts[key][key1], requires_grad=True)
    
    # ----- SCGaussian原版：基于匹配点的重投影损失（来自基线论文） -----
    def get_matchloss_from_base(self):
        
        # key0, key1 = random.sample(list(self.view_gs.keys()), 2)
        
        keys = list(self.view_gs.keys())
        loss_state = {}
        
        match_loss = 0
        for ik, key0 in enumerate(keys[:-1]):
            for key1 in keys[ik+1:]:
                if key1 not in self.view_gs[key0]["match_infos"] or key0 not in self.view_gs[key1]["match_infos"]:
                    continue
        
                intr0, w2c0 = self.view_gs[key0]["intr"], self.view_gs[key0]["w2c"]
                intr1, w2c1 = self.view_gs[key1]["intr"], self.view_gs[key1]["w2c"]
            
                width, height = self.view_gs[key0]["width"], self.view_gs[key0]["height"]
                
                rayso0 = self.view_gs[key0]["match_infos"][key1]["rays_o"]
                raysd0 = self.view_gs[key0]["match_infos"][key1]["rays_d"]
                zvald0 = self.view_gs[key0]["match_infos"][key1]["z_val"]
                
                # 没用到
                cam_rays_d0  = self.view_gs[key0]["match_infos"][key1]["cam_rays_d"]
                depth0 = zvald0.squeeze(-1) * cam_rays_d0[:, 2]
                
                uv0 = self.view_gs[key0]["match_infos"][key1]["uv"].permute(1, 0)
                mask0 = self.view_gs[key0]["match_infos"][key1]["blender_mask"]
                
                rayso1 = self.view_gs[key1]["match_infos"][key0]["rays_o"]
                raysd1 = self.view_gs[key1]["match_infos"][key0]["rays_d"]
                zvald1 = self.view_gs[key1]["match_infos"][key0]["z_val"]
                
                #
                cam_rays_d1  = self.view_gs[key1]["match_infos"][key0]["cam_rays_d"]
                depth1 = zvald1.squeeze(-1) * cam_rays_d1[:, 2]
                
                uv1 = self.view_gs[key1]["match_infos"][key0]["uv"].permute(1, 0)
                mask1 = self.view_gs[key1]["match_infos"][key0]["blender_mask"]
                
                valid_mask = (mask0 * mask1) > 0
                
                # 世界坐标系中的点坐标
                world_pts0 = (rayso0 + raysd0 * zvald0).permute(1, 0)
                world_pts1 = (rayso1 + raysd1 * zvald1).permute(1, 0)
                
                # 公式(9)
                # 将world_pts0转换到key1相机坐标系 
                cam_pts_0to1 = torch.matmul(w2c1, torch.cat([world_pts0, torch.ones_like(world_pts0[:1])]))[:3]
                # 再转到像素坐标系
                xyz_0to1 = torch.matmul(intr1, cam_pts_0to1)
                depth_0to1 = xyz_0to1[2]
                # 投影 SCGaussian中的π操作
                xy_0to1 = xyz_0to1[:2] / (xyz_0to1[2:] + 1e-8)
                mask_0to1 = (xy_0to1[0] > 0) & (xy_0to1[0] < width) & (xy_0to1[1] > 0) & (xy_0to1[1] < height)
                
                cam_pts_1to0 = torch.matmul(w2c0, torch.cat([world_pts1, torch.ones_like(world_pts1[:1])]))[:3]
                xyz_1to0 = torch.matmul(intr0, cam_pts_1to0)
                depth_1to0 = xyz_1to0[2]
                xy_1to0 = xyz_1to0[:2] / (xyz_1to0[2:] + 1e-8)
                mask_1to0 = (xy_1to0[0] > 0) & (xy_1to0[0] < width) & (xy_1to0[1] > 0) & (xy_1to0[1] < height)
                
                # match_loss = (((xy_0to1 - xy1).abs()[:, mask_0to1]/ torch.tensor([width, height]).type_as(xy1).reshape(2, 1)).mean() + ((xy_1to0 - xy0).abs()[:, mask_1to0]) / torch.tensor([width, height]).type_as(xy1).reshape(2, 1))
                
                ml_0t1 = ((xy_0to1 - uv1).abs() / torch.tensor([width, height]).type_as(uv1).reshape(2, 1)).mean(dim=0) # + (depth_0to1 - depth1).abs()
                ml_1t0 = ((xy_1to0 - uv0).abs() / torch.tensor([width, height]).type_as(uv0).reshape(2, 1)).mean(dim=0) # + (depth_1to0 - depth0).abs()
                
                if key0 not in loss_state:
                    loss_state[key0] = {}
                if key1 not in loss_state:
                    loss_state[key1] = {}
                loss_state[key0][key1] = ml_0t1 #+ (depth_0to1 - depth1).abs() / depth1
                loss_state[key1][key0] = ml_1t0 #+ (depth_1to0 - depth0).abs() / depth0
                
                match_loss += ml_0t1[valid_mask].mean() + ml_1t0[valid_mask].mean()
                # match_loss += ml_0t1.mean() + ml_1t0.mean()
        
        return match_loss, loss_state
    
    # 匹配损失函数，支持原版和改进版两种模式（通过 init_use_original_loss 开关控制）
    # 原版：绝对深度误差 + 简单mean，与师兄 sxproj/ours 一致
    # 改进版：相对深度误差 + 置信度加权 + 重投影误差
    def get_matchloss_from_base_my(self):
        
        keys = list(self.view_gs.keys())
        loss_state = {}
        
        match_loss = 0 if self.init_use_original_loss else torch.tensor(0.0, device=self.view_gs[keys[0]]["intr"].device)
        
        for ik, key0 in enumerate(keys[:-1]):
            for key1 in keys[ik+1:]:
                if key1 not in self.view_gs[key0]["match_infos"] or key0 not in self.view_gs[key1]["match_infos"]:
                    continue
        
                intr0, w2c0 = self.view_gs[key0]["intr"], self.view_gs[key0]["w2c"]
                intr1, w2c1 = self.view_gs[key1]["intr"], self.view_gs[key1]["w2c"]
            
                width, height = self.view_gs[key0]["width"], self.view_gs[key0]["height"]
                
                rayso0 = self.view_gs[key0]["match_infos"][key1]["rays_o"]
                raysd0 = self.view_gs[key0]["match_infos"][key1]["rays_d"]
                zvald0 = self.view_gs[key0]["match_infos"][key1]["z_val"]
                
                uv0 = self.view_gs[key0]["match_infos"][key1]["uv"].permute(1, 0)
                mask0 = self.view_gs[key0]["match_infos"][key1]["blender_mask"]
                
                rayso1 = self.view_gs[key1]["match_infos"][key0]["rays_o"]
                raysd1 = self.view_gs[key1]["match_infos"][key0]["rays_d"]
                zvald1 = self.view_gs[key1]["match_infos"][key0]["z_val"]
                
                uv1 = self.view_gs[key1]["match_infos"][key0]["uv"].permute(1, 0)
                mask1 = self.view_gs[key1]["match_infos"][key0]["blender_mask"]
                
                valid_mask = (mask0 * mask1) > 0
                
                # 世界坐标系中的点坐标
                world_pts0 = (rayso0 + raysd0 * zvald0).permute(1, 0)
                world_pts1 = (rayso1 + raysd1 * zvald1).permute(1, 0)
                
                src_ps, dst_ps = self.get_closet_points(rayso0, raysd0, rayso1, raysd1)
            
                src_gt_depth = torch.linalg.norm(rayso0 - src_ps, dim=1)
                dst_gt_depth = torch.linalg.norm(rayso1 - dst_ps, dim=1)

                if self.init_use_original_loss:
                    # ===== 原版逻辑（绝对深度误差 + 简单mean） =====
                    src_depth_losses = torch.abs(zvald0.permute(1, 0).squeeze(0) - src_gt_depth)
                    dst_depth_losses = torch.abs(zvald1.permute(1, 0).squeeze(0) - dst_gt_depth)
                    relative_depth_loss = src_depth_losses + dst_depth_losses

                    # 公式(9)：重投影（仅用于mask，不参与loss_state）
                    cam_pts_0to1 = torch.matmul(w2c1, torch.cat([world_pts0, torch.ones_like(world_pts0[:1])]))[:3]
                    xyz_0to1 = torch.matmul(intr1, cam_pts_0to1)
                    xy_0to1 = xyz_0to1[:2] / (xyz_0to1[2:] + 1e-8)

                    cam_pts_1to0 = torch.matmul(w2c0, torch.cat([world_pts1, torch.ones_like(world_pts1[:1])]))[:3]
                    xyz_1to0 = torch.matmul(intr0, cam_pts_1to0)
                    xy_1to0 = xyz_1to0[:2] / (xyz_1to0[2:] + 1e-8)

                    if key0 not in loss_state:
                        loss_state[key0] = {}
                    if key1 not in loss_state:
                        loss_state[key1] = {}
                    loss_state[key0][key1] = src_depth_losses
                    loss_state[key1][key0] = dst_depth_losses

                    match_loss += relative_depth_loss[valid_mask].mean()
                else:
                    # ===== 改进版逻辑（相对深度误差 + 置信度加权 + 重投影误差） =====
                    norm_wh = torch.tensor([width, height]).type_as(uv0).reshape(2, 1)
                    src_depth_losses = torch.abs(zvald0.permute(1, 0).squeeze(0) - src_gt_depth) / (src_gt_depth + 1e-6)
                    dst_depth_losses = torch.abs(zvald1.permute(1, 0).squeeze(0) - dst_gt_depth) / (dst_gt_depth + 1e-6)

                    cam_pts_0to1 = torch.matmul(w2c1, torch.cat([world_pts0, torch.ones_like(world_pts0[:1])]))[:3]
                    xyz_0to1 = torch.matmul(intr1, cam_pts_0to1)
                    depth_0to1 = xyz_0to1[2]
                    xy_0to1 = xyz_0to1[:2] / (xyz_0to1[2:] + 1e-8)
                    mask_0to1 = (xy_0to1[0] > 0) & (xy_0to1[0] < width) & (xy_0to1[1] > 0) & (xy_0to1[1] < height)

                    cam_pts_1to0 = torch.matmul(w2c0, torch.cat([world_pts1, torch.ones_like(world_pts1[:1])]))[:3]
                    xyz_1to0 = torch.matmul(intr0, cam_pts_1to0)
                    depth_1to0 = xyz_1to0[2]
                    xy_1to0 = xyz_1to0[:2] / (xyz_1to0[2:] + 1e-8)
                    mask_1to0 = (xy_1to0[0] > 0) & (xy_1to0[0] < width) & (xy_1to0[1] > 0) & (xy_1to0[1] < height)

                    reproj_loss_0 = ((xy_0to1 - uv1).abs() / norm_wh).mean(dim=0)
                    reproj_loss_1 = ((xy_1to0 - uv0).abs() / norm_wh).mean(dim=0)

                    angle_conf, gap_conf = self.get_init_match_confidence(
                        raysd0, raysd1, src_ps, dst_ps, src_gt_depth, dst_gt_depth,
                    )
                    pair_conf = angle_conf * gap_conf

                    score_0 = self.init_lambda_depth * src_depth_losses + self.init_lambda_reproj * reproj_loss_0
                    score_1 = self.init_lambda_depth * dst_depth_losses + self.init_lambda_reproj * reproj_loss_1

                    valid_mask_0 = valid_mask & mask_0to1 & torch.isfinite(score_0) & (pair_conf >= self.init_min_conf)
                    valid_mask_1 = valid_mask & mask_1to0 & torch.isfinite(score_1) & (pair_conf >= self.init_min_conf)
                    invalid_fill_0 = torch.full_like(score_0, 1e3)
                    invalid_fill_1 = torch.full_like(score_1, 1e3)

                    if key0 not in loss_state:
                        loss_state[key0] = {}
                    if key1 not in loss_state:
                        loss_state[key1] = {}
                    loss_state[key0][key1] = torch.where(valid_mask_0, score_0, invalid_fill_0)
                    loss_state[key1][key0] = torch.where(valid_mask_1, score_1, invalid_fill_1)

                    if valid_mask_0.any():
                        weights_0 = pair_conf[valid_mask_0]
                        match_loss += (score_0[valid_mask_0] * weights_0).sum() / (weights_0.sum() + 1e-8)
                    if valid_mask_1.any():
                        weights_1 = pair_conf[valid_mask_1]
                        match_loss += (score_1[valid_mask_1] * weights_1).sum() / (weights_1.sum() + 1e-8)
                
        
        return match_loss, loss_state
    
    
    
    # 求两条三维射线的最近点对（用于计算几何一致深度）（新增）
    # 建立线性方程组 [src_d, -dst_d, mid_d] * [src_t, dst_t, mid_t]^T = dst_o - src_o
    # 其中 mid_d = cross(src_d, dst_d)，然后用最小二乘求解
    def get_closet_points(self, src_os, src_ds, dst_os, dst_ds):
        # Find the closest points of the two lines.
        # - src_p = src_o + src_t * src_d is the closest point in src line.
        # - dst_p = dst_o + dst_t * dst_d is the closest point in dst line.
        # - src_p + mid_t * mid_d == dst_p connects the two points, this expands to:
        #   src_o + src_t * src_d + mid_t * mid_d == dst_o + dst_t * dst_d
        # - mid_d = cross(src_d, dst_d).
        #
        # Solve the following linear system:
        #   src_t * src_d - dst_t * dst_d + mid_t * mid_d == dst_o - src_o
        #   ┌                  ┐ ┌       ┐   ┌       ┐   ┌       ┐
        #   │  │     │     │   │ │ src_t │   │   │   │   │   │   │
        #   │src_d -dst_d mid_d│ │ dst_t │ = │ dst_o │ - │ src_o │
        #   │  │     │     │   │ │ mid_t │   │   │   │   │   │   │
        #   └                  ┘ └       ┘   └       ┘   └       ┘
        src_ds = src_ds / (torch.norm(src_ds, dim=1, keepdim=True) + 1e-8)
        dst_ds = dst_ds / (torch.norm(dst_ds, dim=1, keepdim=True) + 1e-8)

        mid_ds = torch.cross(src_ds, dst_ds, dim=1)
        mid_ds = mid_ds / (torch.norm(mid_ds, dim=1, keepdim=True) + 1e-8)

        lhs = torch.stack((src_ds, -dst_ds, mid_ds), dim=-1)  # Shape: (N, 3, 3)
        rhs = dst_os - src_os  # Shape: (N, 3)

        if self.init_use_original_loss:
            results = torch.linalg.solve(lhs, rhs.unsqueeze(-1))  # Shape: (N, 3, 1)
        else:
            results = torch.linalg.lstsq(lhs, rhs.unsqueeze(-1)).solution  # Shape: (N, 3, 1)
        results = results.squeeze(-1)  # Shape: (N, 3)
        src_ts, dst_ts, mid_ts = results[:, 0], results[:, 1], results[:, 2]

        src_ps = src_os + src_ts.unsqueeze(-1) * src_ds  # Closest points on src line
        dst_ps = dst_os + dst_ts.unsqueeze(-1) * dst_ds  # Closest points on dst line
        
        return src_ps, dst_ps # n, 3

    # 计算每对匹配点的置信度（新增）
    # angle_conf：射线夹角越大、越接近 90° 则三角化越可靠，置信度越高
    # gap_conf：最近点对之间的gap与深度比值越小，几何一致性越好，置信度越高
    def get_init_match_confidence(self, src_ds, dst_ds, src_ps, dst_ps, src_gt_depth, dst_gt_depth):
        src_ds = src_ds / (torch.norm(src_ds, dim=1, keepdim=True) + 1e-8)
        dst_ds = dst_ds / (torch.norm(dst_ds, dim=1, keepdim=True) + 1e-8)

        cos_theta = torch.sum(src_ds * dst_ds, dim=1).abs().clamp(max=1.0 - 1e-6)
        sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta * cos_theta, min=1e-8))
        min_sin = float(np.sin(np.deg2rad(self.init_min_ray_angle_deg)))
        angle_conf = ((sin_theta - min_sin) / max(1.0 - min_sin, 1e-6)).clamp(0.0, 1.0)

        line_gap = torch.linalg.norm(src_ps - dst_ps, dim=1)
        depth_scale = 0.5 * (src_gt_depth + dst_gt_depth)
        gap_ratio = line_gap / (depth_scale + 1e-6)
        gap_conf = torch.exp(-gap_ratio / max(self.init_gap_ratio_sigma, 1e-6))

        return angle_conf, gap_conf

    # 将匹配点的综合评分（越低越好）线性映射到 [0,1] 置信度（新增）
    # score < threshold 的点置信度接近 1，score >= threshold 的点置信度为 0
    def score_to_init_confidence(self, scores):
        threshold = max(float(self.init_score_keep_threshold), 1e-6)
        conf = 1.0 - torch.clamp(scores / threshold, min=0.0, max=1.0)
        return conf
    
    # 利用 MVSFormer 估计的稠密深度图监督匹配点深度（新增）
    # 通过 grid_sample 从深度图中插值出每个匹配像素对应的深度，
    # 与最近点法算出的几何深度做 L1 损失
    def get_matchloss_from_relative_depth(self, cam0, depth0, cam1, depth1, loss_state):
        intr0, w2c0, img_name0 = cam0.intr, cam0.w2c, cam0.image_name
        
        width, height = self.view_gs[img_name0]["width"], self.view_gs[img_name0]["height"]
        
        relative_depth_loss = 0.0
        for img_name1, match_data in self.view_gs[img_name0]["match_infos"].items():
            rayso0 = match_data["rays_o"]
            raysd0 = match_data["rays_d"]
            
            rayso1 = self.view_gs[img_name1]["match_infos"][img_name0]["rays_o"]
            raysd1 = self.view_gs[img_name1]["match_infos"][img_name0]["rays_d"]
            
            src_ps, dst_ps = self.get_closet_points(rayso0, raysd0, rayso1, raysd1)
            
            src_gt_depth = torch.linalg.norm(rayso0 - src_ps, dim=1)
            dst_gt_depth = torch.linalg.norm(rayso1 - dst_ps, dim=1)
            # print('src_gt_depth.shape', src_gt_depth.shape)
            # 通过坐标映射 得到src_depth图像中的深度值
            xy0 = match_data["uv"]  # uv 坐标是从图像中的匹配点
            # 1. 计算下采样比例
            scale_x = 1 / 8  # 宽度缩小比例
            scale_y = 1 / 8  # 高度缩小比例

            # 2. 对 uv 坐标进行下采样
            scaled_xy0 = xy0 * torch.tensor([scale_x, scale_y], device=xy0.device)

            # 3. 转换为0到1的坐标范围
            scaled_xy0_normalized = scaled_xy0 / torch.tensor([504, 378], device=xy0.device)

            # 4. 生成一个与深度图大小相同的网格
            grid0 = scaled_xy0_normalized.view(1, -1, 1, 2)  # 扩展为(1, N, 1, 2)的格式

            # 5. 使用 grid_sample 进行双线性插值
            depth0_resized = depth0.unsqueeze(0)  # 增加 batch 维度
            match_depth0 = F.grid_sample(depth0_resized, grid0, mode='bilinear', align_corners=False)

            # 6. 结果转换为 N 个匹配点的深度
            match_depth0 = match_depth0.squeeze()  # 去掉多余的维度

            # 打印调试信息
            # print("scaled_xy0.shape:", scaled_xy0.shape)
            # print("scaled_xy0_normalized.shape:", scaled_xy0_normalized.shape)
            # print("match_depth0.shape:", match_depth0.shape)
            # print("match_depth0", match_depth0)
            
            # 第二张
            xy1 = self.view_gs[img_name1]["match_infos"][img_name0]["uv"]
            scaled_xy1 = xy1 * torch.tensor([scale_x, scale_y], device=xy1.device)
            scaled_xy1_normalized = scaled_xy1 / torch.tensor([504, 378], device=xy1.device)
            grid1 = scaled_xy1_normalized.view(1, -1, 1, 2)  # 扩展为(1, N, 1, 2)的格式
            depth1_resized = depth1.unsqueeze(0)  # 增加 batch 维度
            match_depth1 = F.grid_sample(depth1_resized, grid1, mode='bilinear', align_corners=False)
            match_depth1 = match_depth1.squeeze()

            # print('match_depth0', match_depth0)
            # print('src_gt_depth', src_gt_depth)
            
            src_depth_losses = torch.abs(match_depth0 - src_gt_depth) 
            dst_depth_losses = torch.abs(match_depth1 - dst_gt_depth)
            
            relative_depth_loss += 0.5 * (src_depth_losses.mean() + dst_depth_losses.mean())
        # print('myloss', relative_depth_loss)
                
        return relative_depth_loss/ len(self.view_gs[img_name0]["match_infos"])
            
    ################## my adding ###################
    
    def get_matchloss_from_renderdepth(self, cam0, depth0, loss_state):
        intr0, w2c0, img_name0 = cam0.intr, cam0.w2c, cam0.image_name
       
        width, height = self.view_gs[img_name0]["width"], self.view_gs[img_name0]["height"]
        
        depth0 = depth0.squeeze(0)
        
        match_loss = 0
        for img_name1, match_data in self.view_gs[img_name0]["match_infos"].items():
            
            mask0 = self.view_gs[img_name0]["match_infos"][img_name1]["blender_mask"]
            mask1 = self.view_gs[img_name1]["match_infos"][img_name0]["blender_mask"]
            valid_mask = (mask0 * mask1) > 0
            
            xy0 = match_data["uv"]
            norm_x = (xy0[:, 0] / width) * 2 - 1
            norm_y = (xy0[:, 1] / height) * 2 - 1
            norm_grid0 = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0).unsqueeze(0)
            match_depth0 = F.grid_sample(depth0.unsqueeze(0).unsqueeze(0), norm_grid0, mode="bilinear")# 通过F.grid_sample函数 从深度图中采样对应的深度值
            match_depth0 = match_depth0.reshape(-1)
            
            rayso0, raysd0, cam_rays_d0 = match_data["rays_o"], match_data["rays_d"], match_data["cam_rays_d"]
            zval0 = (match_depth0 / cam_rays_d0[:, 2]).unsqueeze(-1)
            world_pts0 = (rayso0 + raysd0 * zval0).permute(1, 0)# 通过将射线起点和射线方向乘以深度值 得到世界坐标系中的匹配点
            
            # 计算第二个相机的匹配点
            intr1, w2c1 = self.view_gs[img_name1]["intr"], self.view_gs[img_name1]["w2c"]
            
            cam_pts_0to1 = torch.matmul(w2c1, torch.cat([world_pts0, torch.ones_like(world_pts0[:1])]))[:3]
            xyz_0to1 = torch.matmul(intr1, cam_pts_0to1)
            depth_0to1 = xyz_0to1[2]
            xy_0to1 = xyz_0to1[:2] / (xyz_0to1[2:] + 1e-8)
            mask_0to1 = (xy_0to1[0] > 0) & (xy_0to1[0] < width) & (xy_0to1[1] > 0) & (xy_0to1[1] < height)
            
            xy1 = self.view_gs[img_name1]["match_infos"][img_name0]["uv"].permute(1, 0)# 从第二个相机的匹配数据中提取的UV坐标
            
            # ls_mask = (loss_state[img_name0][img_name1] < 0.1).float()
            
            match_loss_curr = ((xy_0to1 - xy1).abs() / torch.tensor([width, height]).type_as(xy1).reshape(2, 1)).mean(dim=0)
            # match_loss += (match_loss_curr * mask_0to1.float() * ls_mask).sum() / ((mask_0to1.float() * ls_mask).sum() + 1e-8)
            match_loss += (match_loss_curr * mask_0to1.float() * valid_mask.float()).sum() / ((mask_0to1.float() * valid_mask.float()).sum() + 1e-8)
        
        return match_loss
        
    def create_from_mono(self, cams, match_data, spatial_lr_scale):
        self.spatial_lr_scale = spatial_lr_scale
        
        self.match_data = match_data
        
        self.view_gs = {}
        
        for ci, cam in enumerate(cams):
            image, image_name, R, T, FovX, FovY = cam.image, cam.image_name, cam.R, cam.T, cam.FovX, cam.FovY
            near_far = torch.tensor(cam.near_far).float().cuda()
            image = torch.from_numpy(np.array(image)).float().cuda() / 255.0    # (h, w, 3)
            height, width = image.shape[:2]
            if cam.blendermask is not None:
                blender_mask = torch.tensor(cam.blendermask).float().cuda()
            else:
                blender_mask = torch.ones_like(image[..., 0])
            
            fx, fy = fov2focal(FovX, width), fov2focal(FovY, height)
            cx, cy = width / 2.0, height / 2.0
            intr = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]).float().cuda()
            
            R = torch.tensor(R).float().cuda()
            T = torch.tensor(T).float().cuda()
            w2c = torch.zeros((4, 4)).float().cuda()
            w2c[:3, :3] = R.transpose(0, 1)
            w2c[:3, 3] = T
            w2c[3, 3] = 1.0
            
            match_infos = {}
            
            for cj in range(len(cams)):
                if cj == ci:
                    continue
                image_name1 = cams[cj].image_name
                if image_name not in match_data or image_name1 not in match_data[image_name]:
                    continue
                match_pixel = torch.tensor(match_data[image_name][image_name1]).type_as(image)  # (n, 2) (0, 1)
                pixels_x = match_pixel[:, 0] * width
                pixels_y = match_pixel[:, 1] * height
                uv = torch.stack([pixels_x, pixels_y], dim=-1)
                
                norm_grid = (match_pixel * 2 - 1).unsqueeze(0).unsqueeze(0)
                warp_color = F.grid_sample(image.permute(2, 0, 1).unsqueeze(0), norm_grid, mode="bilinear")
                warp_color = warp_color.reshape(3, -1).permute(1, 0)
                
                warp_mask = F.grid_sample(blender_mask.unsqueeze(0).unsqueeze(0), norm_grid, mode="bilinear")
                warp_mask = warp_mask.reshape(-1)
                # 射线方向 投影
                homo_pixel = torch.stack([pixels_x, pixels_y, torch.ones_like(pixels_y)], dim=-1).float()  # n, 3
                p = torch.matmul(intr.inverse()[None, :3, :3], homo_pixel[:, :, None]).squeeze() # n, 3
                rays_d = p / (torch.linalg.norm(p, ord=2, dim=-1, keepdim=True) + 1e-8)    # n, 3
                # 将射线 从相机反变换到世界
                # rays_d 是每个射线的方向向量，表示从相机坐标系转换到世界坐标系后的方向
                rays_d = torch.matmul(w2c.inverse()[None, :3, :3], rays_d[:, :, None]).squeeze()  # n, 3
                # 计算射线的原点 eg. 相机在世界坐标系中的位置
                # expend 使得每个射线都有一个共同的原点
                rays_o = w2c.inverse()[None, :3, 3].expand(rays_d.shape) # n, 3
                
                # 将射线方向 rays_d 从世界坐标系转换回相机坐标系
                cam_rays_d = torch.matmul(w2c[None, :3, :3], rays_d[:, :, None]).squeeze()
                # z_val = (warp_depth.reshape(-1) / (cam_rays_d[:, 2] + 1e-8)).unsqueeze(-1)
                
                # 生成一个随机的深度值 z_val 并将其设置为一个可以进行梯度更新的 
                z_val = torch.rand(cam_rays_d.shape[0], 1).type_as(cam_rays_d) * (near_far[1] - near_far[0]) + near_far[0]
                z_val = nn.Parameter(z_val.requires_grad_(True))
                
                match_infos[image_name1] = {}
                match_infos[image_name1]["z_val"] = z_val
                match_infos[image_name1]["rays_o"] = rays_o
                match_infos[image_name1]["rays_d"] = rays_d
                match_infos[image_name1]["cam_rays_d"] = cam_rays_d
                match_infos[image_name1]["color"] = warp_color
                match_infos[image_name1]["uv"] = uv
                match_infos[image_name1]["match_pixel"] = match_pixel
                match_infos[image_name1]["blender_mask"] = warp_mask
            
            self.view_gs[image_name] = {
                "image_color": image,
                "intr": intr,
                "w2c": w2c,
                "height": height,
                "width": width,
                "match_infos": match_infos,
                "near_far": near_far
            }
            
    def create_from_pcd(self, min_loss_state):
        
        intrs = []
        w2cs = []
        img_colors = []
        sparse_depths = []
        near_fars = []
        
        colors = []
        points = []
        rayos = []
        rayds = []
        zvals = []
        init_confidences = []
        
        exist_keys = []
        
        for idx, (key, vgs) in enumerate(self.view_gs.items()):
            
            exist_keys.append(key)
            
            intrs.append(vgs["intr"])
            w2cs.append(vgs["w2c"])
            img_colors.append(vgs["image_color"].reshape(vgs["height"], vgs["width"], 3).permute(2, 0, 1))
            near_fars.append(vgs["near_far"])
            
            view_num_points = 0
            sparse_depth = torch.zeros(vgs["height"], vgs["width"]).type_as(vgs["image_color"])
            for key1, v in vgs["match_infos"].items():
                
                # if key1 in exist_keys:
                #     continue
                
                selected_scores = None
                if min_loss_state is not None:
                    pair_scores = min_loss_state[key][key1]
                    vmask = pair_scores < self.init_score_keep_threshold
                    selected_scores = pair_scores[vmask]
                else:
                    vmask = torch.ones_like(v["rays_o"][..., 0]) > 0
                # print("vmask.num:", vmask.float().sum())
                
                rayso = v["rays_o"][vmask]
                raysd = v["rays_d"][vmask]
                z_val = v["z_val"][vmask]
                color = v["color"][vmask]
                uv = v["uv"][vmask]
                cam_rays_d = v["cam_rays_d"][vmask]
                
                depth = z_val.squeeze(-1) * cam_rays_d[:, 2]
                sparse_depth[(uv[:, 1].clamp(0, vgs["height"]-1).to(torch.int64), uv[:, 0].clamp(0, vgs["width"]-1).to(torch.int64))] = depth
                
                xyz = rayso + raysd * z_val
                
                points.append(xyz)
                colors.append(color)
                rayos.append(rayso)
                rayds.append(raysd)
                zvals.append(z_val)
                if self.init_conf_aware_primitives:
                    if selected_scores is not None:
                        init_confidences.append(self.score_to_init_confidence(selected_scores).reshape(-1))
                    else:
                        init_confidences.append(torch.ones_like(z_val.reshape(-1)))
                view_num_points += z_val.shape[0]
            
            sparse_depths.append(sparse_depth)
        
        self.intrs = torch.stack(intrs)
        self.w2cs = torch.stack(w2cs)
        self.sparse_depths = torch.stack(sparse_depths)
        self.img_colors = torch.stack(img_colors)
        self.masks = self.sparse_depths > 0
        self.near_fars = torch.stack(near_fars)
        
        self.curr_scale = 1
        self.curr_patch_size = 5
        
        colors = torch.cat(colors)
        points = torch.cat(points)
        rayos = torch.cat(rayos)
        rayds = torch.cat(rayds)
        zvals = torch.cat(zvals)
        init_confidences = torch.cat(init_confidences) if self.init_conf_aware_primitives and len(init_confidences) > 0 else None
        
        fused_color = RGB2SH(colors)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", zvals.shape[0])

        dist2 = torch.clamp_min(distCUDA2(points), 0.0000001)
        base_scales = torch.sqrt(dist2)[..., None].repeat(1, 3)
        # 置信度感知初始化（新增）：用匹配置信度调整高斯的初始缩放和不透明度
        # 置信度高的点 → 缩放偏小（init_conf_scale_mult_min）、不透明度偏高（init_conf_opacity_max）
        # 置信度低的点 → 缩放偏大、不透明度偏低，相当于"质量差的点初始更模糊"
        if init_confidences is not None:
            init_confidences = init_confidences.clamp(0.0, 1.0).unsqueeze(-1)
            scale_mult = self.init_conf_scale_mult_max - init_confidences * (
                self.init_conf_scale_mult_max - self.init_conf_scale_mult_min
            )
            scales = torch.log(base_scales * scale_mult)
        else:
            scales = torch.log(base_scales)
        rots = torch.zeros((zvals.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        if init_confidences is not None:
            opacity_probs = self.init_conf_opacity_min + init_confidences * (
                self.init_conf_opacity_max - self.init_conf_opacity_min
            )
            opacity_probs = opacity_probs.clamp(1e-4, 1.0 - 1e-4)
            opacities = inverse_sigmoid(opacity_probs)
            print(
                "Init confidence stats:",
                f"mean={init_confidences.mean().item():.4f}",
                f"min={init_confidences.min().item():.4f}",
                f"max={init_confidences.max().item():.4f}",
            )
        else:
            opacities = inverse_sigmoid(0.1 * torch.ones((zvals.shape[0], 1), dtype=torch.float, device="cuda"))

        # self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._zval = nn.Parameter(zvals.requires_grad_(True))
        self._rayo = rayos
        self._rayd = rayds
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        self.bg_xyz = nn.Parameter(torch.empty(0).cuda())
        self.bg_features_dc = nn.Parameter(torch.empty(0).cuda())
        self.bg_features_rest = nn.Parameter(torch.empty(0).cuda())
        self.bg_scaling = nn.Parameter(torch.empty(0).cuda())
        self.bg_rotation = nn.Parameter(torch.empty(0).cuda())
        self.bg_opacity = nn.Parameter(torch.empty(0).cuda())
        
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup_init(self, training_args=None, ratio=1.0):
        if isinstance(training_args, (int, float)):
            ratio = float(training_args)
            training_args = None

        if training_args is not None:
            self.init_lambda_depth = getattr(training_args, "init_lambda_depth", self.init_lambda_depth)
            self.init_lambda_reproj = getattr(training_args, "init_lambda_reproj", self.init_lambda_reproj)
            self.init_min_ray_angle_deg = getattr(training_args, "init_min_ray_angle_deg", self.init_min_ray_angle_deg)
            self.init_gap_ratio_sigma = getattr(training_args, "init_gap_ratio_sigma", self.init_gap_ratio_sigma)
            self.init_min_conf = getattr(training_args, "init_min_conf", self.init_min_conf)
            self.init_use_original_loss = getattr(training_args, "init_use_original_loss", self.init_use_original_loss)
            self.init_conf_aware_primitives = getattr(training_args, "init_conf_aware_primitives", self.init_conf_aware_primitives)
            self.init_score_keep_threshold = getattr(training_args, "init_score_keep_threshold", self.init_score_keep_threshold)
            self.init_conf_opacity_min = getattr(training_args, "init_conf_opacity_min", self.init_conf_opacity_min)
            self.init_conf_opacity_max = getattr(training_args, "init_conf_opacity_max", self.init_conf_opacity_max)
            self.init_conf_scale_mult_min = getattr(training_args, "init_conf_scale_mult_min", self.init_conf_scale_mult_min)
            self.init_conf_scale_mult_max = getattr(training_args, "init_conf_scale_mult_max", self.init_conf_scale_mult_max)

        l_init = []
        print("len(self.view_gs):", len(self.view_gs))
        for key, vgs in self.view_gs.items():
            
            l_init.append({'params': [v["z_val"] for k, v in vgs["match_infos"].items()], 'lr': 0.5*ratio, "name": f"z_val_{key}"})
            
        self.optimizer_init = torch.optim.Adam(l_init, lr=0.0, eps=1e-15)
        
    def update_learning_rate_init(self, ratio):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer_init.param_groups:
            if "z_val" in param_group["name"]:
                lr = param_group['lr']
                param_group['lr'] = lr * ratio

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        
        # print(self._opacity.shape)

        l = [
            {'params': [self._zval], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "zval"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        
        l_bg = [
            {'params': [self.bg_xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "bg_xyz"},
            {'params': [self.bg_features_dc], 'lr': training_args.feature_lr, "name": "bg_f_dc"},
            {'params': [self.bg_features_rest], 'lr': training_args.feature_lr / 20.0, "name": "bg_f_rest"},
            {'params': [self.bg_opacity], 'lr': training_args.opacity_lr, "name": "bg_opacity"},
            {'params': [self.bg_scaling], 'lr': training_args.scaling_lr, "name": "bg_scaling"},
            {'params': [self.bg_rotation], 'lr': training_args.rotation_lr, "name": "bg_rotation"}
        ]
        self.optimizer_bg = torch.optim.Adam(l_bg, lr=0.0, eps=1e-15)
        
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "zval":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr
            
        for param_group in self.optimizer_bg.param_groups:
            if param_group["name"] == "bg_xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                break

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        for i in range(self._zval.shape[1]):
            l.append('zval_{}'.format(i))
        for i in range(self._rayo.shape[1]):
            l.append('rayo_{}'.format(i))
        for i in range(self._rayd.shape[1]):
            l.append('rayd_{}'.format(i))
        return l
    
    def construct_list_of_attributes_bg(self):
        l = ['bx', 'by', 'bz', 'bnx', 'bny', 'bnz']
        # All channels except the 3 DC
        for i in range(self.bg_features_dc.shape[1]*self.bg_features_dc.shape[2]):
            l.append('bf_dc_{}'.format(i))
        for i in range(self.bg_features_rest.shape[1]*self.bg_features_rest.shape[2]):
            l.append('bf_rest_{}'.format(i))
        l.append('bopacity')
        for i in range(self.bg_scaling.shape[1]):
            l.append('bscale_{}'.format(i))
        for i in range(self.bg_rotation.shape[1]):
            l.append('brot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        # xyz = self._xyz.detach().cpu().numpy()
        xyz = (self._rayo + self._rayd * self._zval).detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        zval = self._zval.detach().cpu().numpy()
        rayo = self._rayo.detach().cpu().numpy()
        rayd = self._rayd.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation, zval, rayo, rayd), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)
        
        if self.bg_xyz.shape[0]>0:
            bg_xyz = self.bg_xyz.detach().cpu().numpy()
            bg_normals = np.zeros_like(bg_xyz)
            bg_dc = self.bg_features_dc.transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            bg_rest = self.bg_features_rest.transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            bg_opacity = self.bg_opacity.detach().cpu().numpy()
            bg_scale = self.bg_scaling.detach().cpu().numpy()
            bg_rotation = self.bg_rotation.detach().cpu().numpy()
            bg_dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes_bg()]
            bg_elements = np.empty(bg_xyz.shape[0], dtype=bg_dtype_full)
            bg_attributes = np.concatenate((bg_xyz, bg_normals, bg_dc, bg_rest, bg_opacity, bg_scale, bg_rotation), axis=1)
            bg_elements[:] = list(map(tuple, bg_attributes))
            bg_el = PlyElement.describe(bg_elements, 'vertex')
            PlyData([bg_el]).write(os.path.join(os.path.dirname(path), "point_cloud_bg.ply"))
        
        if self.bg_xyz.shape[0]>0:
            all_xyz = np.concatenate([xyz, bg_xyz])
            all_color = np.concatenate([f_dc, bg_dc])
        else:
            all_xyz = xyz
            all_color = f_dc
        # storePly(os.path.join(os.path.dirname(path), "point_cloud_color.ply"), all_xyz, all_color * 255)
        
    def save_ply_at_matchpoint(self, path):
        dirname = os.path.dirname(path)
        mkdir_p(dirname)
        
        xyzs = []
        colors = []
        
        # print(len(self.view_gs.items()))
        for key, vgs in self.view_gs.items():
            sparse_depth = torch.zeros(vgs["height"], vgs["width"]).float().cuda()
            for key1, v in vgs["match_infos"].items():
                # print(len(vgs["match_infos"].items()))
                rayso = v["rays_o"]
                raysd = v["rays_d"]
                z_val = v["z_val"]
                color = v["color"]
                xyz = rayso + raysd * z_val
                xyzs.append(xyz)
                colors.append(color)
                
                uv = v["uv"]
                cam_rays_d = v["cam_rays_d"]
                
                depth = z_val.squeeze(-1) * cam_rays_d[:, 2]
                sparse_depth[(uv[:, 1].clamp(0, vgs["height"]-1).to(torch.int64), uv[:, 0].clamp(0, vgs["width"]-1).to(torch.int64))] = depth
                # print(vgs["height"]-1, vgs["width"]-1)
                # print(uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max())
                # print(sparse_depth[(uv[:, 1].clamp(0, vgs["height"]-1).to(torch.int64), uv[:, 0].clamp(0, vgs["width"]-1).to(torch.int64))])
            np.save(os.path.join(dirname, f"{key}.npy"), sparse_depth.detach().cpu().numpy())
            sparse_depth = (sparse_depth - sparse_depth.min()) / (sparse_depth.max() - sparse_depth.min())
            torchvision.utils.save_image(sparse_depth, os.path.join(dirname, f"sparsedepth_{key}.png"))
        
        xyz = torch.cat(xyzs)
        color = torch.cat(colors)
                
        storePly(path, xyz.detach().cpu().numpy(), color.detach().cpu().numpy() * 255)

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new[:self._zval.shape[0]], "opacity", self.optimizer)
        self._opacity = optimizable_tensors["opacity"]
        if self.bg_opacity.shape[0]>0:
            # print("self.bg_opacity:", self.bg_opacity.shape, opacities_new.shape)
            optimizable_tensors_bg = self.replace_tensor_to_optimizer(opacities_new[self._zval.shape[0]:], "bg_opacity", self.optimizer_bg)
            self.bg_opacity = optimizable_tensors_bg["bg_opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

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
            
        zval_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("zval")]
        zval_names = sorted(zval_names, key = lambda x: int(x.split('_')[-1]))
        zval = np.zeros((xyz.shape[0], len(zval_names)))
        for idx, attr_name in enumerate(zval_names):
            zval[:, idx] = np.asarray(plydata.elements[0][attr_name])
            
        rayo_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rayo")]
        rayo_names = sorted(rayo_names, key = lambda x: int(x.split('_')[-1]))
        rayo = np.zeros((xyz.shape[0], len(rayo_names)))
        for idx, attr_name in enumerate(rayo_names):
            rayo[:, idx] = np.asarray(plydata.elements[0][attr_name])
            
        rayd_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rayd")]
        rayd_names = sorted(rayd_names, key = lambda x: int(x.split('_')[-1]))
        rayd = np.zeros((xyz.shape[0], len(rayd_names)))
        for idx, attr_name in enumerate(rayd_names):
            rayd[:, idx] = np.asarray(plydata.elements[0][attr_name])

        # self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        self._zval = nn.Parameter(torch.tensor(zval, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rayo = torch.tensor(rayo, dtype=torch.float, device="cuda")
        self._rayd = torch.tensor(rayd, dtype=torch.float, device="cuda")

        self.active_sh_degree = self.max_sh_degree
        
        if os.path.exists(os.path.join(os.path.dirname(path), "point_cloud_bg.ply")):
            plydata = PlyData.read(os.path.join(os.path.dirname(path), "point_cloud_bg.ply"))

            bg_xyz = np.stack((np.asarray(plydata.elements[0]["bx"]),
                            np.asarray(plydata.elements[0]["by"]),
                            np.asarray(plydata.elements[0]["bz"])),  axis=1)
            bg_opacities = np.asarray(plydata.elements[0]["bopacity"])[..., np.newaxis]

            bg_features_dc = np.zeros((bg_xyz.shape[0], 3, 1))
            bg_features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["bf_dc_0"])
            bg_features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["bf_dc_1"])
            bg_features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["bf_dc_2"])

            bg_extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("bf_rest_")]
            bg_extra_f_names = sorted(bg_extra_f_names, key = lambda x: int(x.split('_')[-1]))
            assert len(bg_extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
            bg_features_extra = np.zeros((bg_xyz.shape[0], len(bg_extra_f_names)))
            for idx, attr_name in enumerate(bg_extra_f_names):
                bg_features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
            # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
            bg_features_extra = bg_features_extra.reshape((bg_features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

            bg_scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("bscale_")]
            bg_scale_names = sorted(bg_scale_names, key = lambda x: int(x.split('_')[-1]))
            bg_scales = np.zeros((bg_xyz.shape[0], len(bg_scale_names)))
            for idx, attr_name in enumerate(bg_scale_names):
                bg_scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

            bg_rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("brot")]
            bg_rot_names = sorted(bg_rot_names, key = lambda x: int(x.split('_')[-1]))
            bg_rots = np.zeros((bg_xyz.shape[0], len(bg_rot_names)))
            for idx, attr_name in enumerate(bg_rot_names):
                bg_rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
                
            self.bg_xyz = nn.Parameter(torch.tensor(bg_xyz, dtype=torch.float, device="cuda").requires_grad_(True))
            self.bg_features_dc = nn.Parameter(torch.tensor(bg_features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
            self.bg_features_rest = nn.Parameter(torch.tensor(bg_features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
            self.bg_opacity = nn.Parameter(torch.tensor(bg_opacities, dtype=torch.float, device="cuda").requires_grad_(True))
            self.bg_scaling = nn.Parameter(torch.tensor(bg_scales, dtype=torch.float, device="cuda").requires_grad_(True))
            self.bg_rotation = nn.Parameter(torch.tensor(bg_rots, dtype=torch.float, device="cuda").requires_grad_(True))

    def replace_tensor_to_optimizer(self, tensor, name, optimizer):
        optimizable_tensors = {}
        for group in optimizer.param_groups:
            if group["name"] == name:
                stored_state = optimizer.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask, optimizer):
        optimizable_tensors = {}
        for group in optimizer.param_groups:
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask[:self._zval.shape[0]], self.optimizer)
        optimizable_tensors_bg = self._prune_optimizer(valid_points_mask[self._zval.shape[0]:], self.optimizer_bg)

        # optimizable_tensors = self._prune_optimizer(valid_points_mask, self.optimizer)
        # optimizable_tensors_bg = self._prune_optimizer(valid_points_mask, self.optimizer_bg)

        self._rayo = self._rayo[valid_points_mask[:self._zval.shape[0]]]
        self._rayd = self._rayd[valid_points_mask[:self._zval.shape[0]]]
        
        # self._rayo = self._rayo[valid_points_mask]
        # self._rayd = self._rayd[valid_points_mask]
        
        self._zval = optimizable_tensors["zval"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        
        self.bg_xyz = optimizable_tensors_bg["bg_xyz"]
        self.bg_features_dc = optimizable_tensors_bg["bg_f_dc"]
        self.bg_features_rest = optimizable_tensors_bg["bg_f_rest"]
        self.bg_opacity = optimizable_tensors_bg["bg_opacity"]
        self.bg_scaling = optimizable_tensors_bg["bg_scaling"]
        self.bg_rotation = optimizable_tensors_bg["bg_rotation"]
        
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict, optimizer):
        optimizable_tensors = {}
        for group in optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation):
        d = {"bg_xyz": new_xyz,
        "bg_f_dc": new_features_dc,
        "bg_f_rest": new_features_rest,
        "bg_opacity": new_opacities,
        "bg_scaling" : new_scaling,
        "bg_rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d, self.optimizer_bg)
        self.bg_xyz = optimizable_tensors["bg_xyz"]
        self.bg_features_dc = optimizable_tensors["bg_f_dc"]
        self.bg_features_rest = optimizable_tensors["bg_f_rest"]
        self.bg_opacity = optimizable_tensors["bg_opacity"]
        self.bg_scaling = optimizable_tensors["bg_scaling"]
        self.bg_rotation = optimizable_tensors["bg_rotation"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # print('n_init_points', self.get_xyz.shape[0])
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(torch.cat([self._rotation, self.bg_rotation])[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = torch.cat([self._rotation, self.bg_rotation])[selected_pts_mask].repeat(N,1)
        new_features_dc = torch.cat([self._features_dc, self.bg_features_dc])[selected_pts_mask].repeat(N,1,1)
        new_features_rest = torch.cat([self._features_rest, self.bg_features_rest])[selected_pts_mask].repeat(N,1,1)
        new_opacity = torch.cat([self._opacity, self.bg_opacity])[selected_pts_mask].repeat(N,1)
        
        
        # new_opacity = inverse_sigmoid(self.get_opacity[selected_pts_mask] * 0.8).repeat(N, 1)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation)

        split_num = selected_pts_mask.sum()
        print('split_num', split_num)
        # change scaling and don't prune ray gs
        # new_scaling_ = self._scaling.clone()
        # new_scaling_[selected_pts_mask[:self._zval.shape[0]]] /= 0.8*N
        # optimizable_tensors = self.replace_tensor_to_optimizer(new_scaling_, "scaling", self.optimizer)
        # self._scaling = optimizable_tensors["scaling"]
        selected_pts_mask[:self._zval.shape[0]] = False
        
        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * split_num, device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        # print("clone selected_pts_mask:", selected_pts_mask.float().mean().item())
        
        new_xyz = self.get_xyz[selected_pts_mask]
        new_features_dc = torch.cat([self._features_dc, self.bg_features_dc])[selected_pts_mask]
        new_features_rest = torch.cat([self._features_rest, self.bg_features_rest])[selected_pts_mask]
        new_opacities = torch.cat([self._opacity, self.bg_opacity])[selected_pts_mask]
        new_scaling = torch.cat([self._scaling, self.bg_scaling])[selected_pts_mask]
        new_rotation = torch.cat([self._rotation, self.bg_rotation])[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation)
        
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > 1.5 * max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.2 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        prune_mask[:self._zval.shape[0]] = False
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
