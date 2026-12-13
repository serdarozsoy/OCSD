import argparse
import json
import os
import sys
from datetime import datetime
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from tqdm import tqdm

from models.body_models_easymocap.lbs import batch_rodrigues
from models.body_models_easymocap.smpl import SMPLModel

NO_FRAME_NUMBER = 999999


class Logger:
    """Write stdout to the console and to a log file."""

    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def rot6d_to_matrix(rot_6d):
    """
    Converts 6D rotation representation to 3x3 rotation matrix
    using PyTorch.
    """
    rot_6d = rot_6d.view(-1, 3, 2)
    a1 = rot_6d[:, :, 0]
    a2 = rot_6d[:, :, 1]
    b1 = F.normalize(a1)
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def frame_number(frame_file):
    """Frame number from a file name like '000236.json'."""
    digits = ''.join(filter(str.isdigit, frame_file))
    if digits:
        return int(digits)
    print(f"Warning: No digits found in filename '{frame_file}', using {NO_FRAME_NUMBER} as frame number")
    return NO_FRAME_NUMBER


def smpl_joints(body_model, smpl_param):
    """
    World-space SMPL joints (24, 3) of one person.
    Calls lbs directly because SMPLModel.forward of the toolbox returns only vertices.
    """
    params = body_model.check_params(smpl_param)
    poses = body_model.extend_poses(pose2rot=True, **params)
    Rh = batch_rodrigues(params['Rh'])
    Th = params['Th'].unsqueeze(dim=1)
    _, joints, _, _ = body_model.lbs(params['shapes'], poses, body_model.v_template,
                                     body_model.shapedirs, body_model.posedirs,
                                     body_model.J_regressor, body_model.parents,
                                     body_model.weights, pose2rot=True, dtype=body_model.dtype,
                                     use_pose_blending=body_model.use_pose_blending,
                                     use_shape_blending=body_model.use_shape_blending,
                                     J_shaped=body_model.J_shaped, return_vertices=False)
    joints = torch.matmul(joints, Rh.transpose(1, 2)) + Th
    return joints.cpu().numpy().squeeze()


def process_humans(mocap_path_human, body_model, device):
    frame_files = sorted([f for f in os.listdir(mocap_path_human) if f.endswith('.json')])
    print(f"Found {len(frame_files)} human frames.")

    human_list = []
    frame_numbers = []
    for frame_file in tqdm(frame_files):
        with open(join(mocap_path_human, frame_file), 'rb') as file:
            smpl_params = json.load(file)  # one dict per person

        human_joints_list = []
        for smpl_param in smpl_params:
            smpl_param = {key: torch.tensor(value, dtype=torch.float32, device=device) if isinstance(value, list) else value
                          for key, value in smpl_param.items()}
            human_joints_list.append(smpl_joints(body_model, smpl_param))

        human_list.append(human_joints_list)
        frame_numbers.append(frame_number(frame_file))

    # Shape: (num_frames, num_humans, num_joints, 3)
    return np.array(human_list), np.array(frame_numbers)


def process_object(object_frame_path, object_mesh, object_name, folder_name, device):
    frame_files = sorted([f for f in os.listdir(object_frame_path) if f.endswith('.json')])
    print(f"Found {len(frame_files)} object frames for {object_name}.")

    object_list = []
    frame_numbers = []
    for frame_file in frame_files:
        try:
            with open(join(object_frame_path, frame_file), 'rb') as file:
                object_pose = json.load(file)
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON for object {object_name} frame {frame_file} in {folder_name}: {e}")
            continue

        try:
            object_R_6D = torch.from_numpy(np.array(object_pose['object_R'])).to(device).float()
            object_R_mat = rot6d_to_matrix(object_R_6D).cpu().numpy().reshape(3, 3).T
            object_T = np.array(object_pose['object_T']).reshape(1, 3)

            transformed_vertices = object_mesh.vertices.dot(object_R_mat.T) + object_T
            transformed_mesh = trimesh.Trimesh(vertices=transformed_vertices, faces=object_mesh.faces)
        except (IndexError, RuntimeError) as e:
            print(f"Error processing object {object_name} frame {frame_file} in {folder_name}: {e}")
            continue

        object_list.append(transformed_mesh.bounding_box.vertices)
        frame_numbers.append(frame_number(frame_file))

    print(f"Processed {len(object_list)} frames for object {object_name}.")
    return object_list, np.array(frame_numbers)


def main():
    parser = argparse.ArgumentParser(description="Preprocess HOI-M3 into joint and object bounding box files")
    parser.add_argument("--raw_dir", type=str, required=True,
                        help="HOI-M3 folder that contains mocap/ and scanned_object/")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output folder; poses/, objects/ and logs/ are created in it")
    parser.add_argument("--prefix", type=str, default="",
                        help="Only process sequences whose name starts with this, e.g. livingroom")
    parser.add_argument("--smpl_model", type=str, default="models/model_files/smpl/SMPL_NEUTRAL.pkl")
    args = parser.parse_args()

    mocap_root = join(args.raw_dir, 'mocap')
    object_meshes_folder = join(args.raw_dir, 'scanned_object')
    for sub in ['poses', 'objects', 'logs']:
        os.makedirs(join(args.out_dir, sub), exist_ok=True)

    log_file = join(args.out_dir, 'logs', f'data_prep_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    sys.stdout = Logger(log_file)
    print(f"Logging to: {log_file}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    body_model = SMPLModel(model_path=args.smpl_model, device=device)

    folders = sorted([f for f in os.listdir(mocap_root)
                      if os.path.isdir(join(mocap_root, f)) and f.startswith(args.prefix)])
    print(f"Found {len(folders)} sequences in {mocap_root}.")

    for folder_name in folders:
        poses_file_path = join(args.out_dir, 'poses', f'{folder_name}_human_joints.npz')
        objects_file_path = join(args.out_dir, 'objects', f'{folder_name}_objects.npz')

        if os.path.exists(poses_file_path) and os.path.exists(objects_file_path):
            print(f"Skipping folder {folder_name}: Already processed (found {poses_file_path} and {objects_file_path})")
            continue

        print("Processing folder:", folder_name)
        mocap_path_human = join(mocap_root, folder_name, 'smpl')
        mocap_path_object = join(mocap_root, folder_name, 'object')

        # --- Humans ---
        with torch.no_grad():
            human_joints_array, human_frame_numbers = process_humans(mocap_path_human, body_model, device)
        np.savez_compressed(poses_file_path, poses3d=human_joints_array, frame_numbers=human_frame_numbers)
        print(f"Saved human joints for folder {folder_name} to {poses_file_path}.")

        # --- Objects ---
        objects_dict = {}
        for object_name in sorted(os.listdir(mocap_path_object)):
            object_template_path = join(object_meshes_folder, object_name,
                                        object_name + '_simplified_transformed.obj')
            try:
                object_mesh = trimesh.load(object_template_path, process=False)
            except Exception as e:
                print(f"Error loading object mesh for {object_name} at {object_template_path}: {e}")
                continue
            object_mesh.vertices -= object_mesh.vertices.mean(0)

            object_list, object_frame_numbers = process_object(
                join(mocap_path_object, object_name, 'json'), object_mesh, object_name, folder_name, device)
            objects_dict[object_name] = object_list
            objects_dict[f'{object_name}_frame_numbers'] = object_frame_numbers

        np.savez_compressed(objects_file_path, **objects_dict)
        print(f"Saved objects for folder {folder_name} to {objects_file_path}.")


if __name__ == '__main__':
    main()
