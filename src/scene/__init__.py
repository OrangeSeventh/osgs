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
        #add
        self.virtual_cameras = {} # unseen view virtual cams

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
            self.virtual_cameras[resolution_scale] = self.generateVirtualCams(
                self.train_cameras[resolution_scale],
                v_num=args.virtual_view_count,
                pose_r_scale=args.virtual_pose_r_scale,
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
    def generateVirtualCams(self, input_cams, v_num=360, batch_size=24, use_mask=False, inpaint=False, pose_r_scale=2.0):
        print('Train view num: ', len(input_cams))

        if v_num <= 0:
            print("Virtual view prior disabled because virtual_view_count <= 0")
            return []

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
