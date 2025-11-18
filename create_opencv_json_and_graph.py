# #!/usr/bin/env python3
# """
# Standalone script to create camera_info_opencv.json from COLMAP output and generate graphs using CNNP and QF.
# This script can be used independently of the main COLMAP pipeline.
# """

# import os
# import argparse
# import datetime
# from colmap_to_opencv_json import colmap_to_opencv_json, create_graph_from_poses


# def main():
#     parser = argparse.ArgumentParser(description="Create camera_info_opencv.json from COLMAP and generate graphs")
#     parser.add_argument("--colmap_path", required=True, help="Path to COLMAP sparse reconstruction directory")
#     parser.add_argument("--images_dir", required=True, help="Path to images directory")
#     parser.add_argument("--output_dir", required=True, help="Output directory for camera_info_opencv.json and graphs")
#     parser.add_argument("--create_graph", action="store_true", help="Also create graph using CNNP/QF")
#     parser.add_argument("--match_mode", default="C", choices=["C", "Q"], 
#                        help="Graph matching mode: C=concentric, Q=quadrant+concentric")
#     parser.add_argument("--arg_r", default=5, type=int, help="max Neighbor distance")
#     parser.add_argument("--arg_k", default=30, type=int, help="Number of wedges")
#     parser.add_argument("--arg_s", action="store_true", help="Strict mode for quadrant filter")
    
#     args = parser.parse_args()
    
#     print(f'[{datetime.datetime.now()}] Starting camera_info_opencv.json creation and graph generation')
#     print(f'COLMAP path: {args.colmap_path}')
#     print(f'Images directory: {args.images_dir}')
#     print(f'Output directory: {args.output_dir}')
    
#     # Create output directory if it doesn't exist
#     os.makedirs(args.output_dir, exist_ok=True)
    
#     # Convert COLMAP to OpenCV JSON
#     opencv_json_path = os.path.join(args.output_dir, "camera_info_opencv.json")
    
#     try:
#         print(f'[{datetime.datetime.now()}] Converting COLMAP to camera_info_opencv.json...')
#         colmap_to_opencv_json(args.colmap_path, opencv_json_path, args.images_dir)
#         print(f'Successfully created camera_info_opencv.json at: {opencv_json_path}')
        
#         # Create graph if requested
#         if args.create_graph:
#             print(f'[{datetime.datetime.now()}] Creating graph using {args.match_mode} matching mode...')
#             print(f'Parameters: r={args.arg_r}, k={args.arg_k}, w={args.arg_w}, strict={args.arg_s}')
            
#             graph_pairs_path = create_graph_from_poses(
#                 opencv_json_path, 
#                 args.output_dir, 
#                 args.match_mode,
#                 [args.arg_r, args.arg_k, args.arg_w, args.arg_s]
#             )
#             print(f'Graph pairs created at: {graph_pairs_path}')
            
#             # Also create a log file with the parameters used
#             log_path = os.path.join(args.output_dir, 'graph_creation_log.txt')
#             with open(log_path, 'w') as f:
#                 f.write(f'Graph creation log - {datetime.datetime.now()}\n')
#                 f.write(f'Match mode: {args.match_mode}\n')
#                 f.write(f'Parameters: r={args.arg_r}, k={args.arg_k}, w={args.arg_w}, strict={args.arg_s}\n')
#                 f.write(f'Camera info JSON: {opencv_json_path}\n')
#                 f.write(f'Graph pairs file: {graph_pairs_path}\n')
                
#     except Exception as e:
#         print(f'[ERROR] Failed to create camera_info_opencv.json or graph: {e}')
#         return 1
    
#     print(f'[{datetime.datetime.now()}] Process completed successfully!')
    
#     # Print summary
#     print('\n=== SUMMARY ===')
#     print(f'Camera info JSON: {opencv_json_path}')
#     if args.create_graph:
#         graph_pairs_path = os.path.join(args.output_dir, f'pairs_{args.match_mode}_graph.txt')
#         graph_info_path = os.path.join(args.output_dir, f'pairs_{args.match_mode}_graph_graphinfo.json')
#         print(f'Graph pairs file: {graph_pairs_path}')
#         print(f'Graph info file: {graph_info_path}')
#         print(f'Match mode used: {args.match_mode}')
#         print(f'Parameters: r={args.arg_r}, k={args.arg_k}, strict={args.arg_s}')
    
#     return 0


# if __name__ == "__main__":
#     exit(main())
