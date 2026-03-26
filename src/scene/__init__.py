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
from scene.cameras import Camera
import torch
import numpy as np
import os
import random
import json
from tqdm import tqdm
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
# from scene.gaussian_model_xyz import GaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from utils.virtual_poses import generate_pseudo_poses_llff
from utils.graphics_utils import getWorld2View, focal2fov
from utils.warp_utils import Warper

class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        self.virtual_cameras = {}  # 虚拟视角相机列表，用于提供未见视角的深度先验（新增）

        print("os.path.join(args.source_path:", os.path.join(args.source_path))
        if "Waymo" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["Waymo"](args.source_path, args.images, args.eval)
        elif "basketball" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["Basketball"](args.source_path, args.images, args.eval)
        elif "Scannet" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["Scannet"](args.source_path, args.images, args.eval)
        elif "Tanks" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["Tanks"](args.source_path, args.images, args.eval)
        elif "360" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["Mip360"](args.source_path, args.images, args.eval)
        elif "dtu" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["DTU"](args.source_path, args.images, args.eval)
        elif os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](
                args.source_path,
                args.images,
                args.eval,
                mvs_config_path=args.mvs_config,
                n_sparse=args.n_sparse,
            )
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
        else:
            assert False, "Could not recognize scene type!"

        if not self.loaded_iter:
            # with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
            #     dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args, mvs="train")
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

            # print(self.train_cameras[resolution_scale][0].K is None)
            # 生成虚拟视角深度先验（新增）
            # multi_source_prior=True 时走多视角一致性路径（generateConsistentVirtualCams），
            # 否则走原版单视角 warping 路径；consistency_min_views 和 consistency_rel_tol 控制一致性过滤强度
            self.virtual_cameras[resolution_scale] = self.generateVirtualCams(
                self.train_cameras[resolution_scale],
                v_num=args.virtual_view_count,
                pose_r_scale=args.virtual_pose_r_scale,
                multi_source_prior=getattr(args, "virtual_multi_source_prior", False),
                consistency_min_views=getattr(args, "virtual_consistency_min_views", 2),
                consistency_rel_tol=getattr(args, "virtual_consistency_rel_tol", 0.1),
                single_view_fallback=getattr(args, "virtual_single_view_fallback", False),
                fallback_confidence=getattr(args, "virtual_fallback_confidence", 0.12),
                inpaint=True,
            )

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            # self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
            self.gaussians.create_from_mono(scene_info.base_cameras, scene_info.match_data, self.cameras_extent)

    # add
    def generateVirtualCams(
        self,
        input_cams,
        v_num=360,
        batch_size=24,
        use_mask=False,
        inpaint=False,
        pose_r_scale=2.0,
        multi_source_prior=False,
        consistency_min_views=2,
        consistency_rel_tol=0.1,
        single_view_fallback=False,
        fallback_confidence=0.12,
    ):
        print('Train view num: ', len(input_cams))

        if v_num <= 0:
            print("Virtual view prior disabled because virtual_view_count <= 0")
            return []

        if multi_source_prior:
            return self.generateConsistentVirtualCams(
                input_cams,
                v_num=v_num,
                pose_r_scale=pose_r_scale,
                consistency_min_views=consistency_min_views,
                consistency_rel_tol=consistency_rel_tol,
                single_view_fallback=single_view_fallback,
                fallback_confidence=fallback_confidence,
            )

        input_imgs, mvs_depths, input_extrs, input_intrs, \
        target_extrs, target_intrs = self.prepare_data(input_cams, v_num, pose_r_scale)
        # split into batches
        input_batches = create_batches(input_imgs, mvs_depths, input_extrs, input_intrs, batch_size=batch_size)
        target_batches = create_batches(target_intrs, target_extrs, batch_size=batch_size)

        warper = Warper()
        warped_depths = []
        with torch.no_grad():
            for (input_imgs_batch, mvs_depths_batch, input_extrs_batch, input_intrs_batch), (target_intrs_batch, target_extrs_batch) \
                in tqdm(zip(input_batches, target_batches), desc="Unseen view prior", unit="batch", total=len(input_batches)):
                torch.cuda.empty_cache()
                warped_depth = warper.forward_warp(input_imgs_batch, mvs_depths_batch, input_extrs_batch, target_extrs_batch, input_intrs_batch, target_intrs_batch)
                warped_depths.append(warped_depth.cpu())
        warped_depths = torch.cat(warped_depths, dim=0)
        warped_masks = torch.isfinite(warped_depths) & (warped_depths > 1e-6)

        virtual_cams = []
        # if inpaint:
        #     simple_lama = SimpleLama() # use Lama for inpainting if needed
        for i in range(v_num):
            id = len(input_cams) + i
            R, T = target_extrs[i, :3, :3].cpu().numpy().transpose(), target_extrs[i, :3, 3].cpu().numpy()
            focal_length_x, focal_length_y = target_intrs[i][0,0], target_intrs[i][1,1]
            H, W = input_cams[0].image_height, input_cams[0].image_width
            FovY = focal2fov(focal_length_y, H)
            FovX = focal2fov(focal_length_x, W)
            # warped_img = warped_frames[i]

            loaded_mask = None
            dtumask = None
            blendermask = None

            virtual_cam = Camera(colmap_id=None, R=R, T=T, gt_alpha_mask=loaded_mask, dtumask=dtumask, blendermask=blendermask,
                                FoVx=FovX, FoVy=FovY, near_far=None, height_in=None, width_in=None,
                                image=input_imgs[i],
                                image_name='virtual_'+str(i), uid=id, data_device='cpu',
                                K=target_intrs[i].cpu().numpy(), mvs_depth=warped_depths[i].cpu().numpy(),
                                mask=warped_masks[i].squeeze(0).cpu().numpy(), is_virtual=True)
            virtual_cams.append(virtual_cam)
        return virtual_cams

    # 多视角一致性虚拟相机生成（新增，替换原版单视角 warping）
    # 对每个虚拟视角，汇聚所有训练视角的 warped 深度，用中值+相对误差过滤剔除离群值，
    # 输出带置信度的深度图（confidence_map），供后续深度损失使用
    def generateConsistentVirtualCams(
        self,
        input_cams,
        v_num=360,
        pose_r_scale=2.0,
        consistency_min_views=2,
        consistency_rel_tol=0.1,
        single_view_fallback=False,
        fallback_confidence=0.12,
    ):
        source_ids, target_extrs, target_intrs = self.prepare_virtual_targets(input_cams, v_num, pose_r_scale)
        device_name = 'gpu0' if torch.cuda.is_available() else 'cpu'
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        warper = Warper(device=device_name)

        source_depths = torch.from_numpy(np.stack([cam.mvs_depth for cam in input_cams])).unsqueeze(1).float().to(device)
        source_masks = torch.from_numpy(np.stack([cam.mask for cam in input_cams])).unsqueeze(1).bool().to(device)
        source_extrs = torch.from_numpy(np.stack([getWorld2View(cam.R, cam.T) for cam in input_cams])).float().to(device)
        source_intrs = torch.from_numpy(np.stack([cam.K for cam in input_cams])).float().to(device)
        target_extrs_t = torch.from_numpy(target_extrs).float().to(device)
        target_intrs_t = torch.from_numpy(target_intrs).float().to(device)

        virtual_cams = []
        valid_ratios = []
        confidence_means = []
        with torch.no_grad():
            for i in tqdm(range(v_num), desc="Unseen view prior", unit="view"):
                depth_map, mask_map, confidence_map = self.buildConsistentVirtualDepth(
                    warper,
                    source_depths,
                    source_masks,
                    source_extrs,
                    source_intrs,
                    target_extrs_t[i],
                    target_intrs_t[i],
                    consistency_min_views=consistency_min_views,
                    consistency_rel_tol=consistency_rel_tol,
                    single_view_fallback=single_view_fallback,
                    fallback_confidence=fallback_confidence,
                )

                cam_id = len(input_cams) + i
                R = target_extrs[i, :3, :3].transpose()
                T = target_extrs[i, :3, 3]
                focal_length_x, focal_length_y = target_intrs[i][0, 0], target_intrs[i][1, 1]
                H, W = input_cams[0].image_height, input_cams[0].image_width
                FovY = focal2fov(focal_length_y, H)
                FovX = focal2fov(focal_length_x, W)

                valid_ratios.append(mask_map.float().mean().item())
                if mask_map.any():
                    confidence_means.append(confidence_map[mask_map].mean().item())
                else:
                    confidence_means.append(0.0)

                virtual_cam = Camera(
                    colmap_id=None,
                    R=R,
                    T=T,
                    gt_alpha_mask=None,
                    dtumask=None,
                    blendermask=None,
                    FoVx=FovX,
                    FoVy=FovY,
                    near_far=None,
                    height_in=None,
                    width_in=None,
                    image=input_cams[source_ids[i]].original_image.detach().cpu(),
                    image_name='virtual_' + str(i),
                    uid=cam_id,
                    data_device='cpu',
                    K=target_intrs[i],
                    mvs_depth=depth_map.cpu().numpy(),
                    mask=mask_map.cpu().numpy(),
                    depth_confidence=confidence_map.cpu().numpy(),
                    is_virtual=True,
                )
                virtual_cams.append(virtual_cam)

        print(
            "Consistent virtual prior stats:",
            f"mean_valid_ratio={np.mean(valid_ratios):.4f}",
            f"mean_confidence={np.mean(confidence_means):.4f}",
            f"min_views={consistency_min_views}",
            f"rel_tol={consistency_rel_tol}",
            f"single_view_fallback={single_view_fallback}",
            f"fallback_conf={fallback_confidence}",
        )
        return virtual_cams

    # 核心：构建单个虚拟视角的一致性深度图（新增）
    # 流程：
    #   1. 将所有训练视角的深度 warp 到目标虚拟视角
    #   2. 以各源视角 warped 深度的中值为基准，计算每个像素的相对误差
    #   3. 相对误差 <= consistency_rel_tol 且满足 min_views 票数的像素视为内点
    #   4. 置信度 = 内点比例 × exp(-深度 spread / rel_tol)，反映多视角一致程度
    def buildConsistentVirtualDepth(
        self,
        warper,
        source_depths,
        source_masks,
        source_extrs,
        source_intrs,
        target_extr,
        target_intr,
        consistency_min_views=2,
        consistency_rel_tol=0.1,
        single_view_fallback=False,
        fallback_confidence=0.12,
    ):
        num_sources, _, height, width = source_depths.shape
        target_extrs = target_extr.unsqueeze(0).repeat(num_sources, 1, 1)
        target_intrs = target_intr.unsqueeze(0).repeat(num_sources, 1, 1)
        trans_points = warper.compute_transformed_points(
            source_depths,
            source_extrs,
            target_extrs,
            source_intrs,
            target_intrs,
        )

        proj_xyz = trans_points[..., :, 0]
        proj_depths = proj_xyz[..., 2]
        proj_xy = proj_xyz[..., :2] / (proj_depths.unsqueeze(-1) + 1e-8)
        proj_x = torch.round(proj_xy[..., 0]).long()
        proj_y = torch.round(proj_xy[..., 1]).long()

        valid = source_masks.squeeze(1)
        valid = valid & torch.isfinite(proj_depths) & (proj_depths > 1e-6)
        valid = valid & (proj_x >= 0) & (proj_x < width) & (proj_y >= 0) & (proj_y < height)

        warped_depths = []
        warped_masks = []
        flat_size = height * width
        inf = torch.full((flat_size,), float("inf"), device=source_depths.device)
        for src_idx in range(num_sources):
            flat_depth = inf.clone()
            if valid[src_idx].any():
                flat_idx = (proj_y[src_idx][valid[src_idx]] * width + proj_x[src_idx][valid[src_idx]]).reshape(-1)
                flat_depth.scatter_reduce_(
                    0,
                    flat_idx,
                    proj_depths[src_idx][valid[src_idx]].reshape(-1),
                    reduce="amin",
                    include_self=True,
                )
            depth_map = flat_depth.view(height, width)
            mask_map = torch.isfinite(depth_map)
            warped_depths.append(torch.where(mask_map, depth_map, torch.zeros_like(depth_map)))
            warped_masks.append(mask_map)

        stacked_depths = torch.stack(warped_depths, dim=0)
        stacked_masks = torch.stack(warped_masks, dim=0)
        if not stacked_masks.any():
            zero_depth = torch.zeros((height, width), device=source_depths.device)
            zero_mask = torch.zeros((height, width), dtype=torch.bool, device=source_depths.device)
            zero_conf = torch.zeros((height, width), device=source_depths.device)
            return zero_depth, zero_mask, zero_conf

        depth_nan = stacked_depths.masked_fill(~stacked_masks, float("nan"))
        median_depth = torch.nanmedian(depth_nan, dim=0).values
        median_valid = torch.isfinite(median_depth) & (median_depth > 1e-6)
        rel_error = torch.abs(stacked_depths - median_depth.unsqueeze(0)) / (median_depth.unsqueeze(0) + 1e-6)
        inlier_masks = stacked_masks & median_valid.unsqueeze(0) & torch.isfinite(rel_error) & (rel_error <= consistency_rel_tol)
        inlier_count = inlier_masks.sum(dim=0)
        valid_count = stacked_masks.sum(dim=0)

        inlier_depth_sum = (stacked_depths * inlier_masks.float()).sum(dim=0)
        valid_depth_sum = (stacked_depths * stacked_masks.float()).sum(dim=0)
        final_depth = torch.where(
            inlier_count > 0,
            inlier_depth_sum / inlier_count.clamp_min(1).float(),
            valid_depth_sum / valid_count.clamp_min(1).float(),
        )

        inlier_min = stacked_depths.masked_fill(~inlier_masks, float("inf")).amin(dim=0)
        inlier_max = stacked_depths.masked_fill(~inlier_masks, 0.0).amax(dim=0)
        spread = torch.where(
            inlier_count > 1,
            (inlier_max - inlier_min) / (final_depth + 1e-6),
            torch.zeros_like(final_depth),
        )

        confidence = torch.where(
            valid_count > 0,
            inlier_count.float() / float(num_sources),
            torch.zeros_like(final_depth),
        )
        confidence = confidence * torch.exp(-spread / max(float(consistency_rel_tol), 1e-6))
        if consistency_min_views > 1:
            confidence = confidence * torch.clamp(
                inlier_count.float() / float(consistency_min_views),
                max=1.0,
            )

        confidence = torch.where(
            torch.isfinite(final_depth) & (final_depth > 1e-6),
            confidence.clamp(0.0, 1.0),
            torch.zeros_like(confidence),
        )
        if single_view_fallback and consistency_min_views > 1:
            fallback_mask = (valid_count > 0) & (valid_count < consistency_min_views) & (confidence <= 1e-6)
            fallback_values = torch.full_like(confidence, float(fallback_confidence))
            confidence = torch.where(fallback_mask, fallback_values, confidence)
        final_mask = confidence > 1e-6
        final_depth = torch.where(final_mask, final_depth, torch.zeros_like(final_depth))
        return final_depth, final_mask, confidence

    # add
    def prepare_data(self, input_cams, v_num, pose_r_scale=2.0):
        # choose one source view randomly
        ids = np.random.choice(len(input_cams), v_num, replace=True)
        input_imgs = torch.stack([input_cams[id].original_image for id in ids])
        mvs_depths = torch.from_numpy(np.stack([input_cams[id].mvs_depth for id in ids])).unsqueeze(1)
        # masks = torch.from_numpy(np.stack([input_cams[id].mask for id in ids])).unsqueeze(1)
        input_extrs = torch.from_numpy(np.stack([getWorld2View(input_cams[id].R, input_cams[id].T) for id in ids]))
        input_intrs = torch.from_numpy(np.stack([input_cams[id].K for id in ids]))
        # generate random poses for unseen views

        bds = np.stack([cam.bds for cam in input_cams])
        target_poses = torch.from_numpy(generate_pseudo_poses_llff(input_extrs, bds, n_poses=v_num, r_scale=pose_r_scale))


        target_extrs = torch.from_numpy(np.stack([np.linalg.inv(target_poses[i]) for i in range(target_poses.shape[0])]))
        target_intrs = torch.from_numpy(np.stack([input_cams[0].K] * len(ids)))  # same intrinsics

        return input_imgs.cpu(), mvs_depths.cpu(), input_extrs, input_intrs, target_extrs, target_intrs

    # 为多视角一致性路径准备虚拟目标位姿（新增）
    # 与 prepare_data 的区别：不随机选源图，只输出虚拟视角的外参/内参，源图在外层逐帧处理
    def prepare_virtual_targets(self, input_cams, v_num, pose_r_scale=2.0):
        source_ids = np.random.choice(len(input_cams), v_num, replace=True)
        input_extrs = np.stack([getWorld2View(cam.R, cam.T) for cam in input_cams])
        bounds = np.stack([cam.bds for cam in input_cams])
        target_poses = generate_pseudo_poses_llff(input_extrs, bounds, n_poses=v_num, r_scale=pose_r_scale)
        target_extrs = np.stack([np.linalg.inv(target_poses[i]) for i in range(target_poses.shape[0])]).astype(np.float32)
        target_intrs = np.stack([input_cams[0].K] * v_num).astype(np.float32)
        return source_ids, target_extrs, target_intrs

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def save_init(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "init_point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply_at_matchpoint(os.path.join(point_cloud_path, "point_cloud_matchpoint.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]

    def getVirtualCameras(self, scale=1.0):
        return self.virtual_cameras[scale]


def create_batches(*tensors: torch.Tensor, batch_size: int):
    return list(zip(*[torch.split(tensor, batch_size) for tensor in tensors]))

class VideoScene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0]):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians

        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        print("os.path.join(args.source_path:", os.path.join(args.source_path))
        if "basketball" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["BasketballVideo"](args.source_path)
        elif "Tanks" in args.source_path:
            scene_info = sceneLoadTypeCallbacks["TanksVideo"](args.source_path)
        else:
            scene_info = sceneLoadTypeCallbacks["LLFFVideo"](args.source_path)

        if not self.loaded_iter:
            # with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
            #     dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
        else:
            # self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
            self.gaussians.create_from_mono(scene_info.base_cameras, scene_info.match_data, self.cameras_extent)

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def save_init(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "init_point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply_at_matchpoint(os.path.join(point_cloud_path, "point_cloud_matchpoint.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
