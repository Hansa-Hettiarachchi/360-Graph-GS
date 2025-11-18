#!/usr/bin/env python3
"""
Generate camera neighbor pairs from COLMAP data.
This script extracts only the necessary functions to output camera pairs as text.
"""

import argparse
import os
import sys
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """Convert quaternion (QW, QX, QY, QZ) to rotation matrix."""
    norm = np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)
    qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
    
    R = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx*qx + qy*qy)]
    ])
    return R


def load_camera_poses(images_path):
    """Load camera poses from COLMAP images.txt file."""
    image_ids = []
    quaternions = []
    translations = []
    image_names = []
    camera_ids = []
    
    with open(images_path, 'r') as f:
        lines = f.readlines()
        
        i = 0
        while i < len(lines) and (lines[i].startswith('#') or lines[i].strip() == ''):
            i += 1
        
        while i < len(lines):
            line = lines[i].strip()
            if line == '' or line.startswith('#'):
                i += 1
                continue
                
            parts = line.split()
            if len(parts) >= 10:
                image_id = int(parts[0])
                qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
                camera_id = int(parts[8])
                image_name = parts[9]
                
                image_ids.append(image_id)
                quaternions.append([qw, qx, qy, qz])
                translations.append([tx, ty, tz])
                image_names.append(image_name)
                camera_ids.append(camera_id)
            
            i += 1
            
            if i < len(lines):
                i += 1
    
    quaternions = np.array(quaternions)
    translations = np.array(translations)
    
    camera_positions = []
    for i in range(len(quaternions)):
        R = quaternion_to_rotation_matrix(quaternions[i][0], quaternions[i][1], 
                                         quaternions[i][2], quaternions[i][3])
        t = translations[i]
        camera_pos = -R.T @ t
        camera_positions.append(camera_pos)
    
    camera_positions = np.array(camera_positions)
    
    return {
        'image_ids': image_ids,
        'camera_positions': camera_positions,
        'image_names': image_names
    }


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


def assign_wedges(azimuth, num_wedges=20, camera_positions=None, edge_threshold=2.0, use_spatial_neighbors=True):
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


def generate_neighbor_pairs(wedge_assignments, image_names, num_wedges, max_distance=5, min_weight=0.0):
    """Generate camera neighbor pairs based on wedge distance."""
    num_cameras = len(wedge_assignments)
    pairs = []
    
    for i in range(num_cameras):
        camera_i_pairs = []
        for j in range(num_cameras):
            if i == j:
                continue
            
            wedge_i = wedge_assignments[i]
            wedge_j = wedge_assignments[j]
            distance = compute_wedge_distance(wedge_i, wedge_j, num_wedges)
            weight = compute_neighbor_weight(distance, max_distance)
            
            if weight > min_weight:
                camera_i_pairs.append((image_names[i], image_names[j], weight))
        
        camera_i_pairs.sort(key=lambda x: x[2], reverse=True)
        pairs.extend(camera_i_pairs)
    
    return pairs


def save_neighbor_pairs(pairs, output_path):
    """Save neighbor pairs to text file (image names only, no weights)."""
    with open(output_path, 'w') as f:
        for pair in pairs:
            image_i, image_j, _ = pair
            f.write(f"{image_i} {image_j}\n")


def compute_wedge_statistics(wedge_assignments, num_wedges=20, edge_cameras=None):
    """
    Compute statistics about wedge assignments.
    
    Args:
        wedge_assignments: N array of wedge IDs
        num_wedges: Number of wedges
        edge_cameras: Optional boolean array indicating edge cameras
        
    Returns:
        Dictionary with statistics:
        - 'counts': Array of camera counts per wedge
        - 'min_count': Minimum cameras in any wedge
        - 'max_count': Maximum cameras in any wedge
        - 'mean_count': Average cameras per wedge
        - 'edge_counts': Array of edge camera counts per wedge (if edge_cameras provided)
        - 'num_edge_cameras': Total number of edge cameras (if edge_cameras provided)
    """
    counts = np.bincount(wedge_assignments, minlength=num_wedges)
    
    stats = {
        'counts': counts,
        'min_count': int(np.min(counts)),
        'max_count': int(np.max(counts)),
        'mean_count': float(np.mean(counts))
    }
    
    if edge_cameras is not None:
        edge_counts = np.bincount(wedge_assignments[edge_cameras], minlength=num_wedges)
        stats['edge_counts'] = edge_counts
        stats['num_edge_cameras'] = int(np.sum(edge_cameras))
    
    return stats


def save_statistics(stats, azimuth, elevation, object_center, num_cameras, num_wedges, 
                    edge_cameras=None, output_path='division_stats.txt'):
    """Save statistics to a text file."""
    with open(output_path, 'w') as f:
        f.write("Spherical Wedge Division Statistics\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Number of cameras: {num_cameras}\n")
        f.write(f"Number of wedges: {num_wedges}\n\n")
        f.write(f"Object center: ({object_center[0]:.6f}, {object_center[1]:.6f}, {object_center[2]:.6f})\n\n")
        f.write(f"Azimuth range: [{np.min(azimuth):.2f}°, {np.max(azimuth):.2f}°]\n")
        f.write(f"Elevation range: [{np.min(elevation):.2f}°, {np.max(elevation):.2f}°]\n\n")
        f.write("Cameras per wedge:\n")
        f.write(f"  Min: {stats['min_count']}\n")
        f.write(f"  Max: {stats['max_count']}\n")
        f.write(f"  Mean: {stats['mean_count']:.2f}\n\n")
        if 'num_edge_cameras' in stats:
            f.write(f"Edge cameras: {stats['num_edge_cameras']} cameras (within 2° of boundaries)\n")
            f.write("  These cameras were reassigned based on spatial neighbors\n\n")
        f.write("Detailed counts:\n")
        for wedge_id in range(num_wedges):
            edge_info = ""
            if 'edge_counts' in stats and stats['edge_counts'][wedge_id] > 0:
                edge_info = f" ({stats['edge_counts'][wedge_id]} edge)"
            f.write(f"  Wedge {wedge_id:2d}: {stats['counts'][wedge_id]:3d} cameras{edge_info}\n")


def interactive_wedge_viewer_3d(camera_positions, object_center, wedge_assignments, 
                                 azimuth, elevation, num_wedges=20, equatorial_plane=None,
                                 show_viewing_directions=False, edge_cameras=None):
    """
    Create an interactive 3D viewer for camera positions with wedge assignments.
    
    Args:
        camera_positions: Nx3 array of camera positions in world coordinates
        object_center: 3-element array representing object center
        wedge_assignments: N array of wedge IDs
        azimuth: N array of azimuth angles in degrees
        elevation: N array of elevation angles in degrees
        num_wedges: Number of wedges
        equatorial_plane: Dictionary from compute_equatorial_plane() (optional)
        show_viewing_directions: If True, draw lines from cameras to object center
        edge_cameras: Optional boolean array indicating edge cameras
    """
    # Center cameras at object center
    centered = camera_positions - object_center
    x = centered[:, 0]
    y = centered[:, 1]
    z = centered[:, 2]
    
    # Create 3D figure with interactive mode
    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create colormap for wedges
    colors = plt.cm.tab20(np.linspace(0, 1, num_wedges))
    
    # Plot cameras colored by wedge
    for wedge_id in range(num_wedges):
        mask = wedge_assignments == wedge_id
        if np.any(mask):
            # Use elevation to adjust point size
            elevations_wedge = elevation[mask]
            sizes = 50 + 30 * (elevations_wedge + 90) / 180  # Scale from -90 to 90
            
            # Highlight edge cameras with different edge color
            if edge_cameras is not None:
                edge_mask_wedge = edge_cameras[mask]
                edge_colors = np.where(edge_mask_wedge, 'red', 'black')
                edge_widths = np.where(edge_mask_wedge, 2.0, 0.5)
            else:
                edge_colors = 'black'
                edge_widths = 0.5
            
            ax.scatter(x[mask], y[mask], z[mask],
                      c=[colors[wedge_id]], s=sizes, alpha=0.7,
                      edgecolors=edge_colors, linewidths=edge_widths, 
                      label=f'Wedge {wedge_id}')
    
    # Draw wedge boundaries in equatorial plane
    wedge_size = 360.0 / num_wedges
    max_radius = max(np.sqrt(x**2 + y**2 + z**2)) * 1.1
    
    if equatorial_plane is not None:
        # Draw boundaries in the actual equatorial plane
        for i in range(num_wedges):
            angle = np.radians(i * wedge_size)
            # Create boundary point in equatorial plane (u, v coordinates)
            u = max_radius * np.cos(angle)
            v = max_radius * np.sin(angle)
            # Convert back to 3D using basis vectors
            boundary_3d = (equatorial_plane['center'] + 
                          u * equatorial_plane['basis_u'] + 
                          v * equatorial_plane['basis_v'])
            # Draw line from center to boundary
            ax.plot([object_center[0], boundary_3d[0]], 
                   [object_center[1], boundary_3d[1]], 
                   [object_center[2], boundary_3d[2]],
                   'k--', linewidth=1.0, alpha=0.4)
        
        # Draw equatorial circle
        circle_theta = np.linspace(0, 2*np.pi, 100)
        circle_u = max_radius * np.cos(circle_theta)
        circle_v = max_radius * np.sin(circle_theta)
        circle_3d = (equatorial_plane['center'] + 
                    np.outer(circle_u, equatorial_plane['basis_u']) + 
                    np.outer(circle_v, equatorial_plane['basis_v']))
        ax.plot(circle_3d[:, 0], circle_3d[:, 1], circle_3d[:, 2],
               'k-', linewidth=1.5, alpha=0.3, label='Equatorial Circle')
    else:
        # Fallback: Draw boundaries in XY plane
        for i in range(num_wedges):
            angle = np.radians(i * wedge_size)
            boundary_x = max_radius * np.cos(angle)
            boundary_y = max_radius * np.sin(angle)
            ax.plot([0, boundary_x], [0, boundary_y], [0, 0],
                   'k--', linewidth=1.0, alpha=0.4)
    
    # Draw viewing directions (optional)
    if show_viewing_directions:
        # Sample some cameras to show directions (every 10th camera)
        sample_indices = np.arange(0, len(x), 10)
        for idx in sample_indices:
            ax.plot([0, x[idx]], [0, y[idx]], [0, z[idx]],
                   'gray', linewidth=0.5, alpha=0.3)
    
    # Mark object center
    ax.scatter([0], [0], [0], c='red', s=200, marker='o', 
              label='Object Center', edgecolors='black', linewidths=2, zorder=10)
    ax.scatter([0], [0], [0], c='red', s=300, marker='+', linewidths=3, zorder=11)
    
    # Draw coordinate axes at origin
    axis_length = max(np.abs(x).max(), np.abs(y).max(), np.abs(z).max()) * 0.2
    ax.quiver(0, 0, 0, axis_length, 0, 0, color='r', arrow_length_ratio=0.2, 
             linewidth=2, label='X axis', zorder=12)
    ax.quiver(0, 0, 0, 0, axis_length, 0, color='g', arrow_length_ratio=0.2, 
             linewidth=2, label='Y axis', zorder=12)
    ax.quiver(0, 0, 0, 0, 0, axis_length, color='b', arrow_length_ratio=0.2, 
             linewidth=2, label='Z axis', zorder=12)
    
    
    # Set equal aspect ratio
    max_range = max(np.abs(x).max(), np.abs(y).max(), np.abs(z).max()) * 1.1
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    ax.set_zlim(-max_range, max_range)
    
    # Set labels
    ax.set_xlabel('X (meters)', fontsize=12)
    ax.set_ylabel('Y (meters)', fontsize=12)
    ax.set_zlabel('Z (meters)', fontsize=12)
    ax.set_title(f'Interactive 3D Wedge Viewer\n{len(camera_positions)} cameras, {num_wedges} wedges - Use mouse to rotate/zoom/pan', 
                 pad=20, fontsize=14, fontweight='bold')
    
    # Add legend (show only some wedges to avoid clutter)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 25:
        # Show every other wedge
        selected_handles = handles[::2]
        selected_labels = labels[::2]
        ax.legend(selected_handles, selected_labels, loc='upper left', bbox_to_anchor=(1.05, 1.0),
                 fontsize=8, ncol=2)
    else:
        ax.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.05, 1.0),
                 fontsize=8, ncol=2)
    
    # Add statistics text
    unique, counts = np.unique(wedge_assignments, return_counts=True)
    stats_text = f'Total cameras: {len(camera_positions)}\n'
    stats_text += f'Number of wedges: {num_wedges}\n'
    stats_text += f'Min cameras/wedge: {np.min(counts)}\n'
    stats_text += f'Max cameras/wedge: {np.max(counts)}\n'
    stats_text += f'Mean cameras/wedge: {np.mean(counts):.1f}'
    if edge_cameras is not None:
        num_edges = np.sum(edge_cameras)
        stats_text += f'\n\nEdge cameras: {num_edges}\n'
        stats_text += '(Red borders = edge cameras)'
    
    fig.text(0.02, 0.02, stats_text, fontsize=10, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Add instructions
    instructions = (
        "Controls:\n"
        "• Left-click + drag: Rotate\n"
        "• Right-click + drag: Pan\n"
        "• Scroll wheel: Zoom\n"
        "• Close window to exit"
    )
    fig.text(0.98, 0.02, instructions, fontsize=10, verticalalignment='bottom',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Set initial viewing angle (top-down view)
    ax.view_init(elev=90, azim=0)
    
    # Enable interactive mode
    plt.ion()  # Turn on interactive mode
    plt.show()
    
    print("\n" + "=" * 60)
    print("Interactive wedge viewer opened!")
    print("=" * 60)
    print("Controls:")
    print("  • Left mouse button + drag: Rotate the view")
    print("  • Right mouse button + drag: Pan the view")
    print("  • Scroll wheel: Zoom in/out")
    print("  • Close the window or press Ctrl+C to exit")
    print("\nPress Enter to close the viewer...")
    
    try:
        input()  # Wait for user to press Enter
    except KeyboardInterrupt:
        pass
    finally:
        plt.close('all')
        print("Viewer closed.")


def main():
    parser = argparse.ArgumentParser(
        description='Generate camera neighbor pairs from COLMAP data',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--colmap_dir',
        type=str,
        default='Dataset/sparse/0',
        help='Path to COLMAP sparse reconstruction directory (default: Dataset/sparse/0)'
    )
    
    parser.add_argument(
        '--num_wedges',
        type=int,
        default=30,
        help='Number of wedges to divide the viewing space into (default: 20)'
    )
    
    parser.add_argument(
        '--max_distance',
        type=int,
        default=5,
        help='Maximum wedge distance to consider for neighbors (default: 5)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='camera_pairs.txt',
        help='Output file path for camera pairs (default: camera_pairs.txt)'
    )
    
    parser.add_argument(
        '--stats_output',
        type=str,
        default=None,
        help='Output file path for statistics (default: None, no statistics saved)'
    )
    
    parser.add_argument(
        '--show_viewer',
        action='store_true',
        help='Show interactive 3D wedge viewer'
    )
    
    parser.add_argument(
        '--show_directions',
        action='store_true',
        help='Show viewing direction lines in the viewer (requires --show_viewer)'
    )
    
    args = parser.parse_args()
    
    # Construct paths
    images_path = os.path.join(args.colmap_dir, 'images.txt')
    
    # Check if files exist
    if not os.path.exists(images_path):
        print(f"Error: images.txt not found at {images_path}")
        sys.exit(1)
    
    print("Loading camera poses...")
    camera_data = load_camera_poses(images_path)
    num_cameras = len(camera_data['image_ids'])
    print(f"Loaded {num_cameras} cameras")
    
    print("Computing object center...")
    object_center = compute_object_center_from_cameras(camera_data['camera_positions'])
    
    print("Computing equatorial plane...")
    equatorial_plane = compute_equatorial_plane(
        camera_data['camera_positions'],
        object_center
    )
    
    print("Computing azimuth in equatorial plane...")
    azimuth = compute_azimuth_in_equatorial_plane(
        camera_data['camera_positions'],
        equatorial_plane
    )
    
    # Compute elevation (for statistics and visualization)
    print("Computing camera elevations...")
    centered_cameras = camera_data['camera_positions'] - object_center
    distances_3d = np.sqrt(np.sum(centered_cameras**2, axis=1))
    elevation = np.degrees(np.arcsin(np.clip(centered_cameras[:, 2] / distances_3d, -1.0, 1.0)))
    
    print(f"Assigning cameras to {args.num_wedges} wedges...")
    wedge_result = assign_wedges(
        azimuth,
        num_wedges=args.num_wedges,
        camera_positions=centered_cameras,
        edge_threshold=2.0,
        use_spatial_neighbors=True
    )
    wedge_assignments = wedge_result['wedge_assignments']
    edge_cameras = wedge_result['edge_cameras']
    num_edge_cameras = wedge_result['num_edge_cameras']
    
    if num_edge_cameras > 0:
        print(f"  Detected {num_edge_cameras} edge cameras (reassigned based on spatial neighbors)")
    
    # Compute statistics
    print("Computing statistics...")
    stats = compute_wedge_statistics(wedge_assignments, num_wedges=args.num_wedges, edge_cameras=edge_cameras)
    
    # Save statistics if requested
    if args.stats_output:
        print(f"Saving statistics to {args.stats_output}...")
        save_statistics(stats, azimuth, elevation, object_center, num_cameras, args.num_wedges, 
                       edge_cameras, args.stats_output)
    
    print("Generating neighbor pairs...")
    neighbor_pairs = generate_neighbor_pairs(
        wedge_assignments,
        camera_data['image_names'],
        num_wedges=args.num_wedges,
        max_distance=args.max_distance,
        min_weight=0.0
    )
    
    print(f"Saving {len(neighbor_pairs)} pairs to {args.output}...")
    save_neighbor_pairs(neighbor_pairs, args.output)
    
    # Show interactive viewer if requested
    if args.show_viewer:
        print("\nLaunching interactive wedge viewer...")
        interactive_wedge_viewer_3d(
            camera_data['camera_positions'],
            object_center,
            wedge_assignments,
            azimuth,
            elevation,
            num_wedges=args.num_wedges,
            equatorial_plane=equatorial_plane,
            show_viewing_directions=args.show_directions,
            edge_cameras=edge_cameras
        )
    
    print("Done!")


if __name__ == '__main__':
    main()

