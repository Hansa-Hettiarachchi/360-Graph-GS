import os
import numpy as np
import struct
from collections import defaultdict
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from read_coarse_cam.waymo_read_cam import readWaymoSceneInfo
from read_coarse_cam.json_read_cam import readCoarsecamJson
from VisAnything.coordEngine.util_camera import visAnyCameraList, visAnyCamera
import networkx as nx
import json

def generate_match_pairs(image_path, match_mode, arg_list, dataset_path, exp_name, dataset_type, waymo_frame=None):
    """
    :param dataset_type:
    :param dataset_path:
    :param exp_name:
    :param image_path:  xxxxx/input
    :param match_mode:  O_neighbor, O_neighborJump, O_jump (these 3 modes have no cam) | C (just concentric match)
     | Q (quadrant filter + concentric match) | E (exhaustive)
    :param arg_list: [r=neighbor radius, k=jump num, w=concentric width, s=strict for quadrant filter]
    :param pair_path:  xxxxx/exp_name/match_mode_pairs.txt
    :return:
    """
    match_file_path = os.path.join(dataset_path, exp_name, f'pairs_{exp_name}.txt')
    if dataset_type == 'ready':  # no coarse camera can be used
        if match_mode in ['C','Q']:
            print(f'Match mode: {match_mode}, saving results to {match_file_path}')
            CQ_match(match_mode, arg_list, dataset_path, match_file_path)
        else:
            print(f'Original Match: {match_file_path}')
            original_match(image_path, match_mode, arg_list, match_file_path)
    else:
        raise Exception('not implement dataset_type')

    return match_file_path

def CQ_match(match_mode, arg_list, dataset_path, output_folder, waymo_frame=None):
    log_path = output_folder[:-4] + '_log.txt'
    graph_path = output_folder[:-4] + '_graphinfo.json'
    cam_infos = readCoarsecamJson(dataset_path)
    
    print("Spherical Wedge Matching...")
    match_pairs, match_pairs_obj, match_pairs_C_obj = concentric_match(cam_infos, r=arg_list[0], k=arg_list[1])
    print(f'matched pairs num: {len(match_pairs)}')
    
    intersection = []
    intersection_obj = []
    quadrant_filtered_pairs = []
    colmap_filtered_pairs = []
    
    if match_mode == 'Q':
        # Step 1: Apply loose mode quadrant filtering
        print("Quadrant filtering (loose mode)...")
        match_pairs_filter, match_pairs_filter_obj = quadrant_filter_match(cam_infos, s=False)  # s=False for loose mode
        print(f'quadrant pairs num: {len(match_pairs_filter)}')
        
        # Step 2: Get intersection of concentric and quadrant filtered pairs
        print("Getting intersection of concentric and quadrant pairs...")
        quadrant_filtered_pairs = [x for x in match_pairs if x in match_pairs_filter]
        quadrant_filtered_obj = [x_obj for x, x_obj in zip(match_pairs, match_pairs_obj) if x in quadrant_filtered_pairs]
        print(f'quadrant filtered intersection: {len(quadrant_filtered_pairs)}')
        
        # Step 3: Apply quadrant-wise COLMAP filtering
        print("COLMAP-based quadrant-wise filtering...")
        # Set up COLMAP sparse directory path
        colmap_base_path = os.path.dirname(dataset_path)
        
        # Try different possible COLMAP sparse directory locations
        possible_sparse_dirs = [
            os.path.join(colmap_base_path, "exhaustive", "sparse", "0"),
            os.path.join(colmap_base_path, "exhaustive", "sparse"),
            os.path.join(colmap_base_path, "sparse", "0"),
            os.path.join(colmap_base_path, "sparse")
        ]
        
        sparse_dir = None
        for dir_path in possible_sparse_dirs:
            # Check for both .txt and .bin formats
            if (os.path.exists(os.path.join(dir_path, "images.txt")) or 
                os.path.exists(os.path.join(dir_path, "images.bin"))):
                sparse_dir = dir_path
                break
        
        if sparse_dir is None:
            print("Warning: COLMAP sparse directory not found, using quadrant filtered pairs")
            colmap_filtered_pairs = quadrant_filtered_pairs
            intersection_obj = quadrant_filtered_obj
        else:
            # Apply quadrant-wise COLMAP filtering to quadrant filtered pairs
            colmap_filtered_pairs = quadrant_wise_colmap_filter_pairs(quadrant_filtered_pairs, cam_infos, sparse_dir)
            intersection_obj = [x_obj for x, x_obj in zip(quadrant_filtered_pairs, quadrant_filtered_obj) 
                              if x in colmap_filtered_pairs]
        
        print(f'COLMAP quadrant-wise filtered pairs num: {len(colmap_filtered_pairs)}')
        
        # Final intersection: COLMAP filtered pairs + consecutive pairs
        intersection = colmap_filtered_pairs
        intersection += [[pair[0].new_name, pair[1].new_name] for pair in match_pairs_C_obj]
        intersection_obj += match_pairs_C_obj
        
    elif match_mode == 'C':
        intersection = match_pairs
        intersection_obj = match_pairs_obj
    
    print(f'final intersection nums: {len(intersection)}')
    img_nums = len(cam_infos)
    dense_pairs = img_nums * (img_nums - 1) / 2
    print(f'img nums/dense pairs: {img_nums}/{dense_pairs}')
    
    with open(output_folder, 'w') as f:
        for item in intersection:
            f.write(item[0] + ' ' + item[1] + '\n')
    
    all_m, unique_m = remove_duplication(input_file=output_folder, output_file=output_folder)
    
    with open(log_path, 'w') as f:
        f.write(f'concentric pairs num: {len(match_pairs)}\n')
        if match_mode == "Q":
            f.write(f'quadrant pairs num (loose mode): {len(match_pairs_filter)}\n')
            f.write(f'quadrant filtered intersection: {len(quadrant_filtered_pairs)}\n')
            f.write(f'COLMAP quadrant-wise filtered pairs num: {len(colmap_filtered_pairs)}\n')
        f.write(f'final intersection nums: {len(intersection)}\n')
        f.write(f'img nums/dense pairs: {img_nums}/{dense_pairs}\n')
        f.write(f'all pairs/unique pairs: {all_m}/{unique_m}\n')

    to_graph(cam_infos, intersection_obj, graph_path)
    return output_folder


def original_match(image_path, match_mode, arg_list, match_file_path):
    print("Original matching ERROR IN GRAPHGS")

def to_graph(cam_info_list, cam_pairs_obj, graph_path, k=0.5):
    edges=[]
    for cam_pair in cam_pairs_obj:
        node1=cam_pair[0].uid
        node2=cam_pair[1].uid
        p_1=cam_pair[0].T[0]
        p_2=cam_pair[1].T[0]
        d_1=cam_pair[0].D[0]
        d_2=cam_pair[1].D[0]
        edge_weight=np.exp(-k*np.linalg.norm(p_1-p_2)) * (1/(np.exp(-2*np.abs(np.dot(d_1,d_2)))) -1)
        edges.append((node1, node2, edge_weight))
    unique_edges=set(edges)
    G=nx.Graph()
    G.add_weighted_edges_from(unique_edges)
    betweenness=nx.betweenness_centrality(G, weight='weight')
    node_count = G.number_of_nodes()
    if node_count != len(cam_info_list):
        print(f'G node : {node_count}/{len(cam_info_list)}')
        raise Exception('graph failed since not 1 connect component')
    
    # for node, centrality in betweenness.items():
    #     print(f'node {node}, bet {centrality}')
    data = nx.readwrite.json_graph.node_link_data(G)
    json_data = json.dumps(data)
    with open(graph_path, 'w') as json_file:
        json_file.write(json_data)
        print(f'save graph to {graph_path}')

    dict_list = [obj.todict() for obj in cam_info_list]

    # 序列化为 JSON 字符串
    cam_json_data = json.dumps(dict_list)
    cam_path=graph_path.replace('graph','cam')
    with open(cam_path, 'w') as json_file:
        json_file.write(cam_json_data)
        print(f'save coarse caminfo to {cam_path}')

def remove_duplication(input_file, output_file):
    # 用于存储图像匹配
    image_matches = set()
    input_lines = 0
    # 读取输入文件，并处理图像匹配
    with open(input_file, 'r') as file:
        for line in file:
            # 提取每行中的图像名称
            input_lines += 1
            image1, image2 = line.strip().split()
            # 对图像名称进行排序
            sorted_images = tuple(sorted([image1, image2]))
            # 将排序后的图像名称添加到集合中
            image_matches.add(sorted_images)
    print(f'all matches: {input_lines}\n')
    print(f'unique matches: {len(image_matches)}')
    image_matches_list = list(image_matches)
    image_matches_list.sort()
    # 将结果写入新的文件
    with open(output_file, 'w') as file:
        for pair in image_matches_list:
            file.write(' '.join(pair) + '\n')

    return input_lines, len(image_matches)

def read_colmap_binary_images(images_bin_path):
    """Read COLMAP images.bin file."""
    name_to_id = {}
    
    if not os.path.exists(images_bin_path):
        return name_to_id
    
    with open(images_bin_path, 'rb') as f:
        num_images = struct.unpack('Q', f.read(8))[0]
        
        for _ in range(num_images):
            image_id = struct.unpack('I', f.read(4))[0]
            
            # Skip quaternion (4 doubles) and translation (3 doubles)
            f.read(7 * 8)
            
            # Skip camera_id and name
            camera_id = struct.unpack('I', f.read(4))[0]
            
            # Read image name
            name_bytes = b''
            while True:
                char = f.read(1)
                if char == b'\0':
                    break
                name_bytes += char
            image_name = name_bytes.decode('utf-8')
            
            name_to_id[image_name] = image_id
            
            # Skip 2D points
            num_points = struct.unpack('Q', f.read(8))[0]
            f.read(num_points * 3 * 8)  # Each point: x, y, point3d_id (3 * 8 bytes)
    
    return name_to_id

def read_colmap_binary_points3d(points3d_bin_path):
    """Read COLMAP points3D.bin file."""
    image_points = defaultdict(set)
    
    if not os.path.exists(points3d_bin_path):
        return image_points
    
    with open(points3d_bin_path, 'rb') as f:
        num_points = struct.unpack('Q', f.read(8))[0]
        
        for _ in range(num_points):
            point_id = struct.unpack('Q', f.read(8))[0]
            
            # Skip XYZ (3 doubles) and RGB (3 bytes) and error (1 double)
            f.read(3 * 8 + 3 + 8)
            
            # Read track
            track_length = struct.unpack('Q', f.read(8))[0]
            for _ in range(track_length):
                image_id = struct.unpack('I', f.read(4))[0]
                point2d_idx = struct.unpack('I', f.read(4))[0]
                image_points[image_id].add(point_id)
    
    return image_points

def load_colmap_data(sparse_dir):
    """Load COLMAP data once for multiple queries. Supports both .txt and .bin formats."""
    
    # Check for binary files first, then text files
    images_bin = os.path.join(sparse_dir, "images.bin")
    points3d_bin = os.path.join(sparse_dir, "points3D.bin")
    images_txt = os.path.join(sparse_dir, "images.txt")
    points3d_txt = os.path.join(sparse_dir, "points3D.txt")
    
    name_to_id = {}
    image_points = defaultdict(set)
    
    if os.path.exists(images_bin) and os.path.exists(points3d_bin):
        print("Loading COLMAP binary format...")
        name_to_id = read_colmap_binary_images(images_bin)
        image_points = read_colmap_binary_points3d(points3d_bin)
    elif os.path.exists(images_txt) and os.path.exists(points3d_txt):
        print("Loading COLMAP text format...")
        # Parse images.txt
        with open(images_txt, 'r') as f:
            lines = f.readlines()
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('#') or line == '':
                i += 1
                continue
            
            parts = line.split()
            if len(parts) >= 10:
                try:
                    image_id = int(parts[0])
                    filename = parts[-1]
                    name_to_id[filename] = image_id
                    i += 2  # Skip next line
                except ValueError:
                    i += 1
            else:
                i += 1
        
        # Parse points3D.txt
        with open(points3d_txt, 'r') as f:
            for line in f:
                if line.startswith('#') or line.strip() == '':
                    continue
                
                parts = line.strip().split()
                if len(parts) < 8:
                    continue
                
                point_id = int(parts[0])
                track_data = parts[8:]
                
                for i in range(0, len(track_data), 2):
                    if i + 1 < len(track_data):
                        try:
                            image_id = int(track_data[i])
                            image_points[image_id].add(point_id)
                        except ValueError:
                            continue
    else:
        print(f"Warning: COLMAP files not found in {sparse_dir}")
        return {}, defaultdict(set)
    
    return name_to_id, image_points

def get_common_points(image1, image2, name_to_id, image_points):
    """Get number of common points between two images."""
    
    if image1 not in name_to_id or image2 not in name_to_id:
        return 0
    
    id1 = name_to_id[image1]
    id2 = name_to_id[image2]
    
    if id1 not in image_points or id2 not in image_points:
        return 0
    
    return len(image_points[id1] & image_points[id2])

def quadrant_wise_colmap_filter_pairs(pairs, cam_infos, sparse_dir):
    """
    Filter pairs based on COLMAP similarity within each position quadrant group.
    
    Args:
        pairs: List of image pairs [(img1, img2), ...]
        cam_infos: List of camera info objects
        sparse_dir: Path to COLMAP sparse reconstruction directory
        
    Returns:
        List of filtered pairs that pass quadrant-wise similarity filtering
    """
    print(f"Loading COLMAP data from {sparse_dir}...")
    name_to_id, image_points = load_colmap_data(sparse_dir)
    
    if not name_to_id:
        print("No COLMAP data found, returning all pairs")
        return pairs
    
    # Create mapping from image name to camera info
    name_to_cam = {cam.new_name: cam for cam in cam_infos}
    
    # Group pairs by position quadrant
    quadrant_groups = defaultdict(list)
    pair_quadrants = {}
    
    for pair in pairs:
        if isinstance(pair, list):
            img1_name, img2_name = pair[0], pair[1]
        else:
            img1_name, img2_name = pair
            
        # Find corresponding camera objects
        if img1_name in name_to_cam and img2_name in name_to_cam:
            cam_i = name_to_cam[img1_name]
            cam_j = name_to_cam[img2_name]
            
            # Calculate position quadrant for this pair
            pos_i = cam_i.T[0]
            pos_j = cam_j.T[0]
            dir_i = cam_i.D[0]
            dir_j = cam_j.D[0]
            pos_quadrant, dir_quadrant = cal_embedding(pos_i, pos_j, dir_i, dir_j, cam_i.P_c2w, cam_j.P_c2w)
            
            # Group by position quadrant
            quadrant_groups[pos_quadrant].append(pair)
            pair_quadrants[tuple(pair) if isinstance(pair, list) else pair] = pos_quadrant
    
    print(f"Grouped pairs into {len(quadrant_groups)} position quadrants")
    for q_id, q_pairs in quadrant_groups.items():
        print(f"  Position quadrant {q_id}: {len(q_pairs)} pairs")
    
    # Apply COLMAP filtering within each quadrant group
    all_filtered_pairs = []
    quadrant_stats = {}
    
    for pos_quadrant, quadrant_pairs in quadrant_groups.items():
        if len(quadrant_pairs) == 0:
            continue
            
        print(f"\nFiltering position quadrant {pos_quadrant} ({len(quadrant_pairs)} pairs)...")
        
        # Calculate common points for all pairs in this quadrant
        pair_points_map = {}
        common_points_list = []
        
        for pair in quadrant_pairs:
            if isinstance(pair, list):
                img1_name, img2_name = pair[0], pair[1]
                pair_key = (img1_name, img2_name)
            else:
                img1_name, img2_name = pair
                pair_key = pair
                
            common_points = get_common_points(img1_name, img2_name, name_to_id, image_points)
            pair_points_map[pair_key] = common_points
            common_points_list.append(common_points)
        
        if not common_points_list:
            continue
            
        # Calculate statistics for this quadrant
        common_points_array = np.array(common_points_list)
        mean_points = np.mean(common_points_array)
        median_points = np.median(common_points_array)
        std_points = np.std(common_points_array)
        
        # IQR-based lower-tail outlier detection
        # Remove pairs with significantly fewer common points (lower outliers only)
        Q1 = np.percentile(common_points_array, 25)
        Q3 = np.percentile(common_points_array, 75)
        IQR = Q3 - Q1
        
        # Calculate lower outlier threshold (keep all high values, remove low outliers)
        lower_outlier_threshold = Q1 - (1.5 * IQR)

        # Ensure minimum threshold of at least 4 common points
        final_threshold = max(4, lower_outlier_threshold)
        
        print(f"  Quadrant {pos_quadrant} IQR stats: Q1={Q1:.1f}, Q3={Q3:.1f}, IQR={IQR:.1f}")
        print(f"  Lower outlier threshold: {final_threshold:.1f} (removes pairs significantly below Q1)")
        
        # Filter pairs in this quadrant
        quadrant_filtered_pairs = []
        for pair in quadrant_pairs:
            if isinstance(pair, list):
                pair_key = (pair[0], pair[1])
            else:
                pair_key = pair
                
            if pair_points_map[pair_key] >= final_threshold:
                quadrant_filtered_pairs.append(pair)
        
        # Store statistics
        quadrant_stats[pos_quadrant] = {
            'total_pairs': len(quadrant_pairs),
            'filtered_pairs': len(quadrant_filtered_pairs),
            'mean_points': mean_points,
            'median_points': median_points,
            'std_points': std_points,
            'threshold': final_threshold,
            'retention_rate': len(quadrant_filtered_pairs) / len(quadrant_pairs) * 100
        }
        
        all_filtered_pairs.extend(quadrant_filtered_pairs)
        
        print(f"  Quadrant {pos_quadrant}: {len(quadrant_filtered_pairs)}/{len(quadrant_pairs)} pairs kept "
              f"(mean: {mean_points:.1f}, threshold: {final_threshold:.1f})")
    
    # Print overall statistics
    total_input_pairs = len(pairs)
    total_output_pairs = len(all_filtered_pairs)
    overall_retention = total_output_pairs / total_input_pairs * 100 if total_input_pairs > 0 else 0
    
    print(f"\nQuadrant-wise COLMAP filtering summary:")
    print(f"  Total input pairs: {total_input_pairs}")
    print(f"  Total output pairs: {total_output_pairs}")
    print(f"  Overall retention rate: {overall_retention:.1f}%")
    
    for q_id, stats in quadrant_stats.items():
        print(f"  Quadrant {q_id}: {stats['filtered_pairs']}/{stats['total_pairs']} "
              f"({stats['retention_rate']:.1f}% retention)")
    
    return all_filtered_pairs

### Second step: filter based on quadrant
def quadrant_filter_match(cam_info_list, s=False):
    match_pairs = []
    for i in range(len(cam_info_list)):
        for j in range(len(cam_info_list)):
            cam_i = cam_info_list[i]
            cam_j = cam_info_list[j]
            pos_i = cam_i.T[0]
            pos_j = cam_j.T[0]
            dir_i = cam_i.D[0]
            dir_j = cam_j.D[0]
            pos_quadrant, dir_quadrant = cal_embedding(pos_i, pos_j, dir_i, dir_j, cam_i.P_c2w, cam_j.P_c2w)
            if pd_match(pos_quadrant, dir_quadrant, s):
                match_pairs.append(get_match_info(cam_i, cam_j))
                # print([cam_i.uid, cam_j.uid])
    match_pairs_name=[[pair[0].new_name, pair[1].new_name] for pair in match_pairs]
    return match_pairs_name, match_pairs


# def get_match_info(cam_1, cam_2):
#     return [cam_1.new_name, cam_2.new_name]

def get_match_info(cam_1, cam_2):
    return [cam_1, cam_2]


def pd_match(quadrant_pos, quadrant_dir, strict):
    match_list_v1 = [
        [7], [7, 8], [5, 6], [6], [3], [3, 4], [1, 2], [2]
    ]
    match_list_v2 = [
        [2, 3, 6, 7], [2, 3, 4, 6, 7, 8], [1, 2, 3, 5, 6, 7], [2, 3, 6, 7],
        [2, 3, 6, 7], [2, 3, 4, 6, 7, 8], [1, 2, 3, 5, 6, 7], [2, 3, 6, 7]
    ]
    match_list = []
    if strict:
        match_list = match_list_v1
    else:
        match_list = match_list_v2
    if quadrant_dir in match_list[quadrant_pos - 1]:
        return True
    else:
        return False


def dir_emb2quadrant(dir_emb):
    """
    :param dir_emb:     [dot,cross_x,cross_y]
    :return:
    """
    quadrant_list = [4, 1, 8, 5, 3, 2, 7, 6]
    return quadrant_list[dir_emb]


def pos_emb2quadrant(pos_emb):
    """
    :param pos_emb:   [x,y,z]
    :return:
    """
    quadrant_list = [8, 7, 4, 3, 5, 6, 1, 2]
    return quadrant_list[pos_emb]


def cal_embedding(pos_i, pos_j, dir_i, dir_j, P_c2w_i=None, P_c2w_j=None):
    #delta_pos = pos_j - pos_i

    P_w2c_i = np.linalg.inv(P_c2w_i)
    Pj_in_ci = P_w2c_i @ P_c2w_j

    Tj_in_ci = Pj_in_ci[:3, 3] 

    bi_vector = np.where(Tj_in_ci > 0, 1, 0)
    bi_vector_str = np.array2string(bi_vector, separator='')[1:-1].replace(' ', '').replace('\n', '')

    position_embedding = int(bi_vector_str, 2)

    position_q = pos_emb2quadrant(position_embedding)

    dot_ans = np.dot(dir_i, dir_j)
    cross_ans = np.cross(dir_i, dir_j)

    bi_dot = np.where(dot_ans > 0, 1, 0)

    bi_cross = np.where(cross_ans > 0, 1, 0)

    bi_dot_str = str(bi_dot)

    bi_cross_str = np.array2string(bi_cross, separator='')[1:-1].replace(' ', '').replace('\n', '')[:2]
    dir_str = bi_dot_str + bi_cross_str

    direction_embedding = int(dir_str, 2)
    direction_q = dir_emb2quadrant(direction_embedding)

    return position_q, direction_q


### Wedge-based matching helper functions (from generate_camera_pairs.py)
def compute_object_center_from_cameras(camera_positions):
    """Compute object center as centroid of camera positions."""
    return np.mean(camera_positions, axis=0)


def compute_equatorial_plane(camera_positions, object_center):
    """Compute the equatorial plane from camera positions using PCA."""
    centered_cameras = camera_positions - object_center
    
    pca = PCA(n_components=3)
    pca.fit(centered_cameras)
    
    normal = pca.components_[2]
    if normal[2] < 0:
        normal = -normal
    
    basis_u = pca.components_[0]
    basis_v = pca.components_[1]
    
    basis_u = basis_u / np.linalg.norm(basis_u)
    basis_v = basis_v / np.linalg.norm(basis_v)
    
    basis_v = basis_v - np.dot(basis_v, basis_u) * basis_u
    basis_v = basis_v / np.linalg.norm(basis_v)
    
    return {
        'normal': normal,
        'basis_u': basis_u,
        'basis_v': basis_v,
        'center': object_center
    }


def project_to_equatorial_plane(camera_positions, equatorial_plane):
    """Project camera positions onto the equatorial plane."""
    centered = camera_positions - equatorial_plane['center']
    normal = equatorial_plane['normal']
    projections_3d = centered - np.outer(np.dot(centered, normal), normal)
    
    u = np.dot(projections_3d, equatorial_plane['basis_u'])
    v = np.dot(projections_3d, equatorial_plane['basis_v'])
    
    return np.column_stack([u, v])


def compute_azimuth_in_equatorial_plane(camera_positions, equatorial_plane):
    """Compute azimuth angles from camera positions projected onto equatorial plane."""
    projected_2d = project_to_equatorial_plane(camera_positions, equatorial_plane)
    
    u = projected_2d[:, 0]
    v = projected_2d[:, 1]
    azimuth_rad = np.arctan2(v, u)
    azimuth_deg = np.degrees(azimuth_rad)
    
    azimuth_deg = np.where(azimuth_deg < 0, azimuth_deg + 360, azimuth_deg)
    
    return azimuth_deg


def detect_edge_cameras(azimuth, num_wedges=20, threshold_degrees=2.0):
    """Detect cameras that are near wedge boundaries."""
    wedge_size = 360.0 / num_wedges
    edge_mask = np.zeros(len(azimuth), dtype=bool)
    
    for i in range(num_wedges):
        boundary_angle = i * wedge_size
        distances = np.minimum(
            np.abs(azimuth - boundary_angle),
            np.abs(azimuth - boundary_angle + 360),
            np.abs(azimuth - boundary_angle - 360)
        )
        edge_mask |= distances < threshold_degrees
    
    return edge_mask


def assign_edge_camera_by_neighbors(camera_idx, camera_positions, wedge_assignments, num_neighbors=5):
    """Assign an edge camera to a wedge based on its spatial neighbors."""
    distances = np.linalg.norm(camera_positions - camera_positions[camera_idx], axis=1)
    neighbor_indices = np.argsort(distances)[1:num_neighbors+1]
    neighbor_wedges = wedge_assignments[neighbor_indices]
    unique_wedges, counts = np.unique(neighbor_wedges, return_counts=True)
    return unique_wedges[np.argmax(counts)]


def assign_wedges(azimuth, num_wedges=30, camera_positions=None, edge_threshold=2.0, use_spatial_neighbors=True):
    """Assign cameras to wedges based on azimuth angles, with edge handling."""
    wedge_size = 360.0 / num_wedges
    
    wedge_ids = np.floor(azimuth / wedge_size).astype(int)
    wedge_ids = np.where(wedge_ids >= num_wedges, 0, wedge_ids)
    
    edge_mask = detect_edge_cameras(azimuth, num_wedges, edge_threshold)
    num_edge_cameras = np.sum(edge_mask)
    
    if use_spatial_neighbors and camera_positions is not None and num_edge_cameras > 0:
        edge_indices = np.where(edge_mask)[0]
        for edge_idx in edge_indices:
            wedge_ids[edge_idx] = assign_edge_camera_by_neighbors(
                edge_idx, camera_positions, wedge_ids
            )
    
    return {
        'wedge_assignments': wedge_ids,
        'edge_cameras': edge_mask,
        'num_edge_cameras': num_edge_cameras
    }


def compute_wedge_distance(wedge_i, wedge_j, num_wedges):
    """Compute circular wedge distance between two cameras."""
    diff = abs(wedge_i - wedge_j)
    return min(diff, num_wedges - diff)


def compute_neighbor_weight(wedge_distance, max_distance=5):
    """Compute weight using raised-cosine formula."""
    if wedge_distance > max_distance:
        return 0.0
    weight = (1.0 + np.cos(np.pi * wedge_distance / max_distance)) / 2.0
    return weight


### First step: wedge-based matching (replaces concentric_match)
def concentric_match(cam_info_list, r, k):
    """
    Wedge-based camera matching using equatorial plane projection.
    
    Args:
        cam_info_list: List of CameraInfo objects
        r: Maximum wedge distance for neighbors (maps to max_distance)
        k: Number of wedges (maps to num_wedges, or use default if k < 10)
        w: Consecutive pair width (unused in wedge-based approach, kept for compatibility)
    
    Returns:
        match_pairs_name: List of [name1, name2] pairs
        match_pairs: List of [cam_obj1, cam_obj2] pairs (all pairs)
        match_pairs_C: List of [cam_obj1, cam_obj2] pairs (consecutive pairs, wedge distance=1)
    """
    if len(cam_info_list) < 2:
        return [], [], []
    
    # Extract camera positions from cam_info_list
    camera_positions = np.array([cam.T[0] for cam in cam_info_list])
    image_names = [cam.new_name for cam in cam_info_list]
    
    # Map parameters: 
    # - If k >= 10, treat it as num_wedges, otherwise use default 30
    # - r maps to max_distance (wedge distance threshold)
    num_wedges = k 
    max_distance = r 
    
    print(f"Wedge-based matching: {len(cam_info_list)} cameras, {num_wedges} wedges, max_distance={max_distance}")
    
    # Compute object center
    object_center = compute_object_center_from_cameras(camera_positions)
    
    # Compute equatorial plane using PCA
    equatorial_plane = compute_equatorial_plane(camera_positions, object_center)
    
    # Compute azimuth angles
    azimuth = compute_azimuth_in_equatorial_plane(camera_positions, equatorial_plane)
    
    # Assign cameras to wedges
    centered_cameras = camera_positions - object_center
    wedge_result = assign_wedges(
        azimuth,
        num_wedges=num_wedges,
        camera_positions=centered_cameras,
        edge_threshold=2.0,
        use_spatial_neighbors=True
    )
    wedge_assignments = wedge_result['wedge_assignments']
    
    if wedge_result['num_edge_cameras'] > 0:
        print(f"  Detected {wedge_result['num_edge_cameras']} edge cameras (reassigned based on spatial neighbors)")
    
    # Generate all neighbor pairs based on wedge distance
    match_pairs = []
    match_pairs_C = []
    
    num_cameras = len(cam_info_list)
    for i in range(num_cameras):
        for j in range(i + 1, num_cameras):
            wedge_i = wedge_assignments[i]
            wedge_j = wedge_assignments[j]
            distance = compute_wedge_distance(wedge_i, wedge_j, num_wedges)
            weight = compute_neighbor_weight(distance, max_distance)
            
            if weight > 0.0:
                pair_obj = get_match_info(cam_info_list[i], cam_info_list[j])
                match_pairs.append(pair_obj)
                
                # Consecutive pairs: wedge distance = 1 (closest neighbors)
                if distance == 1:
                    match_pairs_C.append(pair_obj)
    
    # Convert to name pairs
    match_pairs_name = [[pair[0].new_name, pair[1].new_name] for pair in match_pairs]
    
    print(f"Generated {len(match_pairs)} total pairs, {len(match_pairs_C)} consecutive pairs (wedge distance=1)")
    
    return match_pairs_name, match_pairs, match_pairs_C


if __name__ == "__main__":
    remove_duplication(input_file='test_pairs.txt', output_file='test_pairs2.txt')