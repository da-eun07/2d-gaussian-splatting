#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# render_cameras.py -- render a trained model from an explicit camera list.
# Added in fork da-eun07/2d-gaussian-splatting (see FORK_CHANGES.md).
#

import copy
import json
import os
from argparse import ArgumentParser

import numpy as np
import torch  # noqa: F401

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.mesh_utils import GaussianExtractor


def load_camera_spec(path):
    with open(path) as f:
        cams = json.load(f)["cameras"]
    for c in cams:
        c["orig_transform"] = np.asarray(c["orig_transform"], dtype=np.float32)
        c["R"] = np.asarray(c["R"], dtype=np.float32)
        c["T"] = np.asarray(c["T"], dtype=np.float32)
    return cams


if __name__ == "__main__":
    parser = ArgumentParser(description="Render a 2DGS model from an explicit camera list")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--cameras", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    dataset, iteration, pipe = model.extract(args), args.iteration, pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]

    out_dir = args.out or os.path.join(args.model_path, "rendered")
    os.makedirs(out_dir, exist_ok=True)

    train_cameras = scene.getTrainCameras()
    if len(train_cameras) == 0:
        raise ValueError("no training cameras available as an intrinsics reference")
    reference = train_cameras[0]

    cam_spec = load_camera_spec(args.cameras)
    gauss_extractor = GaussianExtractor(gaussians, render, pipe, bg_color=bg_color)

    viewpoint_stack = []
    for i, entry in enumerate(cam_spec):
        cam = copy.deepcopy(reference)
        cam.orig_transform = entry["orig_transform"]
        cam.R = entry["R"]
        cam.T = entry["T"]
        cam.update()
        cam.image_name = entry.get("name", f"{i:03d}")
        viewpoint_stack.append(cam)

    gauss_extractor.reconstruction(viewpoint_stack)
    gauss_extractor.export_image(out_dir)
    print(f"rendered {len(viewpoint_stack)} view(s) -> {out_dir}")
