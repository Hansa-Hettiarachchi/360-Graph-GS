"""
Convert COLMAP output to camera_info_opencv.json format for use with CNNP and QF graph creation.
"""

import os
import json
import numpy as np
import math
import struct
import collections

# Define COLMAP data structures locally to avoid dependencies
CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])

CAMERA_MODELS = {
    CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
    CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
    CameraModel(model_id=7, model_name="FOV", num_params=5),
    CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
    CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
    CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12)
}

CAMERA_MODEL_IDS = dict([(camera_model.model_id, camera_model) for camera_model in CAMERA_MODELS])

class Image(BaseImage):
    def qvec2rotmat(self):
        return qvec2rotmat(self.qvec)


def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])


def read_next_bytes(fid, num_bytes, format_char_sequence, endian_character="<"):
    """Read and unpack the next bytes from a binary file."""
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def read_intrinsics_text(path):
    """Read cameras.txt file."""
    cameras = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                camera_id = int(elems[0])
                model = elems[1]
                width = int(elems[2])
                height = int(elems[3])
                params = np.array(tuple(map(float, elems[4:])))
                cameras[camera_id] = Camera(id=camera_id, model=model,
                                          width=width, height=height,
                                          params=params)
    return cameras


def read_extrinsics_text(path):
    """Read images.txt file."""
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack([tuple(map(float, elems[0::3])),
                                     tuple(map(float, elems[1::3]))])
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                images[image_id] = Image(
                    id=image_id, qvec=qvec, tvec=tvec,
                    camera_id=camera_id, name=image_name,
                    xys=xys, point3D_ids=point3D_ids)
    return images


def read_intrinsics_binary(path_to_model_file):
    """Read cameras.bin file."""
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, num_bytes=24, format_char_sequence="iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODEL_IDS[camera_properties[1]].model_name
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = CAMERA_MODEL_IDS[model_id].num_params
            params = read_next_bytes(fid, num_bytes=8*num_params, format_char_sequence="d"*num_params)
            cameras[camera_id] = Camera(id=camera_id, model=model_name,
                                      width=width, height=height, params=np.array(params))
        assert len(cameras) == num_cameras
    return cameras


def read_extrinsics_binary(path_to_model_file):
    """Read images.bin file."""
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, num_bytes=64, format_char_sequence="idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            image_name = ""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":
                image_name += current_char.decode("utf-8")
                current_char = read_next_bytes(fid, 1, "c")[0]
            num_points2D = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[0]
            x_y_id_s = read_next_bytes(fid, num_bytes=24*num_points2D, format_char_sequence="ddq"*num_points2D)
            xys = np.column_stack([tuple(map(float, x_y_id_s[0::3])), tuple(map(float, x_y_id_s[1::3]))])
            point3D_ids = np.array(tuple(map(int, x_y_id_s[2::3])))
            images[image_id] = Image(
                id=image_id, qvec=qvec, tvec=tvec,
                camera_id=camera_id, name=image_name,
                xys=xys, point3D_ids=point3D_ids)
    return images


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


# Define VisAnyCamera classes locally to avoid heavy dependencies
class VisAnyCamera:
    def __init__(self, P_c2w, K, FovX, FovY, image_path, image_name, width, height):
        self.P_c2w = P_c2w
        self.K = K
        self.FovX = FovX
        self.FovY = FovY
        self.image_path = image_path
        self.image_name = image_name
        self.width = width
        self.height = height

    def to_dict(self):
        return {
            'P_c2w': self.P_c2w.tolist(),
            'K': self.K.tolist(),
            'FovX': self.FovX,
            'FovY': self.FovY,
            'image_path': self.image_path,
            'image_name': self.image_name,
            'width': self.width,
            'height': self.height
        }


class VisAnyCameraList:
    def __init__(self, coordsys='cv'):
        self.all_camera_list = []
        self.coordsys = coordsys

    def save_to_json(self, target_path, target_name='camera_info_opencv.json'):
        if self.coordsys != 'cv':
            raise Exception('current system is not cv, can not save')
        full_path = os.path.join(target_path, target_name)
        dic_list = [cam.to_dict() for cam in self.all_camera_list]
        with open(full_path, 'w') as f:
            json.dump(dic_list, f, indent=4)
        print(f'successfully saved to {full_path}')


def colmap_to_opencv_json(colmap_path, output_path, images_dir):
    """
    Convert COLMAP sparse reconstruction to camera_info_opencv.json format.
    
    Args:
        colmap_path: Path to COLMAP sparse reconstruction directory (containing cameras.txt, images.txt, points3D.txt)
        output_path: Path where to save camera_info_opencv.json
        images_dir: Path to the images directory
    """
    
    # Check if text or binary format
    cameras_txt_path = os.path.join(colmap_path, "cameras.txt")
    images_txt_path = os.path.join(colmap_path, "images.txt")
    cameras_bin_path = os.path.join(colmap_path, "cameras.bin")
    images_bin_path = os.path.join(colmap_path, "images.bin")
    
    if os.path.exists(cameras_txt_path) and os.path.exists(images_txt_path):
        print("Reading COLMAP text format...")
        cameras = read_intrinsics_text(cameras_txt_path)
        images = read_extrinsics_text(images_txt_path)
    elif os.path.exists(cameras_bin_path) and os.path.exists(images_bin_path):
        print("Reading COLMAP binary format...")
        cameras = read_intrinsics_binary(cameras_bin_path)
        images = read_extrinsics_binary(images_bin_path)
    else:
        raise FileNotFoundError("Could not find COLMAP cameras and images files in either text or binary format")
    
    camera_list = []
    
    # Sort images by ID to ensure consistent ordering
    sorted_images = sorted(images.items(), key=lambda x: x[0])
    
    for image_id, image in sorted_images:
        camera_id = image.camera_id
        camera = cameras[camera_id]
        
        # Get rotation matrix from quaternion
        R = image.qvec2rotmat()
        t = image.tvec.reshape(3, 1)
        
        # Create camera-to-world transformation matrix
        # COLMAP uses world-to-camera, so we need to invert
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = t.flatten()
        
        # Invert to get camera-to-world
        c2w = np.linalg.inv(w2c)
        
        # Extract camera intrinsics
        if camera.model == "PINHOLE":
            fx, fy, cx, cy = camera.params
        elif camera.model == "SIMPLE_PINHOLE":
            f, cx, cy = camera.params
            fx = fy = f
        elif camera.model == "SIMPLE_RADIAL":
            f, cx, cy, k1 = camera.params
            fx = fy = f
        elif camera.model == "RADIAL":
            f, cx, cy, k1, k2 = camera.params
            fx = fy = f
        elif camera.model == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
        elif camera.model == "OPENCV_FISHEYE":
            fx, fy, cx, cy, k1, k2, k3, k4 = camera.params
        else:
            print(f"Warning: Camera model {camera.model} not fully supported, using focal length estimates")
            fx = fy = camera.params[0] if len(camera.params) > 0 else camera.width * 0.7
            cx = camera.width / 2
            cy = camera.height / 2
        
        # Create intrinsic matrix
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])
        
        # Calculate field of view
        fov_x = focal2fov(fx, camera.width)
        fov_y = focal2fov(fy, camera.height)
        
        # Get image name without extension (critical for graph matching!)
        image_name_with_ext = image.name
        image_name_base = os.path.splitext(image_name_with_ext)[0]  # Remove extension
        
        # Create relative path similar to pretrained model format
        # Use a simple relative path format that matches the working example
        relative_image_path = f"dataset/input/{image_name_with_ext}"
        
        # Create camera object matching exact format expected by readCoarsecamJson
        vis_camera = VisAnyCamera(
            P_c2w=c2w,
            K=K,
            FovX=fov_x,
            FovY=fov_y,
            image_path=relative_image_path,  # Use relative path format
            image_name=image_name_base,  # Without extension
            width=int(camera.width),
            height=int(camera.height)
        )
        
        camera_list.append(vis_camera)
    
    # Create camera list and save to JSON
    camera_collection = VisAnyCameraList(coordsys='cv')
    camera_collection.all_camera_list = camera_list
    
    # Save to JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    camera_collection.save_to_json(os.path.dirname(output_path), os.path.basename(output_path))
    
    print(f"Successfully converted {len(camera_list)} cameras to {output_path}")
    return output_path


def create_graph_from_poses(camera_info_json_path, exp_path, match_mode='C', arg_list=[5, 10, 1, False]):
    """
    Create graph using CNNP and QF from camera poses in camera_info_opencv.json
    
    Args:
        camera_info_json_path: Path to camera_info_opencv.json
        exp_path: Experiment path where to save graph files
        match_mode: 'C' for concentric, 'Q' for quadrant filter + concentric
        arg_list: [r=neighbor radius, k=jump num, w=concentric width, s=strict for quadrant filter]
    """
    from match_script import CQ_match
    
    # Create pairs file using poses
    pairs_file_path = os.path.join(exp_path, f'pairs_{match_mode}_graph.txt')
    
    # Use the existing CQ_match function with the dataset path containing camera_info_opencv.json
    dataset_path = os.path.dirname(camera_info_json_path)
    
    # Call CQ_match with the correct parameters
    CQ_match(match_mode, arg_list, dataset_path, pairs_file_path)
    
    print(f"Graph pairs created at: {pairs_file_path}")
    return pairs_file_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert COLMAP to camera_info_opencv.json")
    parser.add_argument("--colmap_path", required=True, help="Path to COLMAP sparse reconstruction")
    parser.add_argument("--output_path", required=True, help="Output path for camera_info_opencv.json")
    parser.add_argument("--images_dir", required=True, help="Path to images directory")
    parser.add_argument("--create_graph", action="store_true", help="Also create graph using CNNP/QF")
    parser.add_argument("--match_mode", default="C", choices=["C", "Q"], help="Graph matching mode")
    parser.add_argument("--arg_r", default=5, type=int, help="Neighbor radius")
    parser.add_argument("--arg_k", default=10, type=int, help="Jump number")
    parser.add_argument("--arg_w", default=1, type=int, help="Concentric width")
    parser.add_argument("--arg_s", action="store_true", help="Strict mode for quadrant filter")
    
    args = parser.parse_args()
    
    # Convert COLMAP to OpenCV JSON
    json_path = colmap_to_opencv_json(args.colmap_path, args.output_path, args.images_dir)
    
    # Optionally create graph
    if args.create_graph:
        exp_path = os.path.dirname(args.output_path)
        create_graph_from_poses(
            json_path, 
            exp_path, 
            args.match_mode, 
            [args.arg_r, args.arg_k, args.arg_w, args.arg_s]
        )
