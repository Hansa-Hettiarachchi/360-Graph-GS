# Camera Info OpenCV JSON and Graph Creation Guide

This guide explains how to use the enhanced GraphGS pipeline to create `camera_info_opencv.json` files from COLMAP output and generate graphs using CNNP (Closest N Neighboring Poses) and QF (Quadrant Filtering).

## Overview

The enhanced pipeline now includes:
1. **COLMAP to OpenCV JSON conversion**: Converts COLMAP sparse reconstruction to `camera_info_opencv.json` format
2. **Graph creation**: Uses camera poses for CNNP and QF to create matching graphs
3. **Integration**: Seamlessly integrates with the existing GraphGS workflow

## Files Added/Modified

- `colmap_to_opencv_json.py`: Core converter from COLMAP to OpenCV JSON format
- `create_opencv_json_and_graph.py`: Standalone script for conversion and graph creation
- `run_modifyMatch.py`: Enhanced with new functionality (modified)

## Usage Methods

### Method 1: Integrated with Main Pipeline

Use the enhanced `run_modifyMatch.py` with new flags:

```bash
python run_modifyMatch.py \
    --source_path /path/to/dataset \
    --match_mode E \
    --create_opencv_json \
    --create_graph \
    --graph_match_mode C \
    --arg_r 5 \
    --arg_k 10 \
    --arg_w 1
```

**New Arguments:**
- `--create_opencv_json`: Create camera_info_opencv.json from COLMAP output
- `--create_graph`: Create graph using CNNP and QF from camera poses
- `--graph_match_mode`: Graph matching mode (`C` for concentric, `Q` for quadrant+concentric)

### Method 2: Standalone Script

Use the standalone script for existing COLMAP reconstructions:

```bash
python create_opencv_json_and_graph.py \
    --colmap_path /path/to/colmap/sparse/0 \
    --images_dir /path/to/images \
    --output_dir /path/to/output \
    --create_graph \
    --match_mode C \
    --arg_r 5 \
    --arg_k 10 \
    --arg_w 1
```

### Method 3: Python API

```python
from colmap_to_opencv_json import colmap_to_opencv_json, create_graph_from_poses

# Convert COLMAP to OpenCV JSON
opencv_json_path = colmap_to_opencv_json(
    colmap_path="/path/to/colmap/sparse/0",
    output_path="/path/to/output/camera_info_opencv.json", 
    images_dir="/path/to/images"
)

# Create graph using poses
graph_pairs_path = create_graph_from_poses(
    camera_info_json_path=opencv_json_path,
    exp_path="/path/to/experiment",
    match_mode='C',  # or 'Q'
    arg_list=[5, 10, 1, False]  # [r, k, w, strict]
)
```

## Parameters Explanation

### Graph Matching Modes
- **C (Concentric)**: Uses concentric matching based on camera positions
- **Q (Quadrant + Concentric)**: Combines quadrant filtering with concentric matching for more selective pairing

### Matching Parameters
- **arg_r**: Neighbor radius for concentric matching (default: 5)
- **arg_k**: Jump number for matching (default: 10)  
- **arg_w**: Concentric width (default: 1)
- **arg_s**: Strict mode for quadrant filter (default: False)

## Output Files

The process creates several files:

1. **camera_info_opencv.json**: Camera poses and intrinsics in OpenCV format
2. **pairs_{mode}_graph.txt**: Image pairs for graph-based matching
3. **pairs_{mode}_graph_log.txt**: Logging information
4. **pairs_{mode}_graph_graphinfo.json**: Graph structure information

## Camera Info OpenCV JSON Format

The `camera_info_opencv.json` file contains a list of camera objects with the following structure:

```json
[
    {
        "P_c2w": [[4x4 camera-to-world transformation matrix]],
        "K": [[3x3 intrinsic matrix]],
        "FovX": "field_of_view_x_in_radians",
        "FovY": "field_of_view_y_in_radians", 
        "image_path": "path/to/image.jpg",
        "image_name": "image_name_without_extension",
        "width": image_width,
        "height": image_height
    }
]
```

## Supported COLMAP Camera Models

The converter supports the following COLMAP camera models:
- PINHOLE
- SIMPLE_PINHOLE 
- SIMPLE_RADIAL
- RADIAL
- OPENCV
- OPENCV_FISHEYE
- And others (with focal length estimation)

## Graph Creation Process

1. **Pose Reading**: Reads camera poses from `camera_info_opencv.json`
2. **Concentric Matching**: Creates pairs based on spatial proximity
3. **Quadrant Filtering** (if Q mode): Filters pairs based on viewing direction
4. **Graph Construction**: Creates weighted graph with betweenness centrality
5. **Output Generation**: Saves pairs and graph information

## Example Workflow

```bash
# 1. Run COLMAP with graph creation
python run_modifyMatch.py \
    --source_path ./dataset \
    --match_mode E \
    --create_opencv_json \
    --create_graph \
    --graph_match_mode Q \
    --arg_r 8 \
    --arg_k 15 \
    --arg_w 2

# 2. Or convert existing COLMAP results
python create_opencv_json_and_graph.py \
    --colmap_path ./dataset/exhaustive/sparse/0 \
    --images_dir ./dataset/input \
    --output_dir ./dataset/exhaustive \
    --create_graph \
    --match_mode C

# 3. Use the generated files for further processing
# The camera_info_opencv.json can now be used with other tools
# The graph pairs can be used for enhanced matching
```

## Integration with Other Tools

The generated `camera_info_opencv.json` can be used with:
- DUSt3R for spatial priors
- VisAnything for visualization
- Other tools expecting OpenCV camera format
- Custom graph-based matching algorithms

## Troubleshooting

### Common Issues:

1. **Missing COLMAP files**: Ensure `cameras.txt/bin` and `images.txt/bin` exist
2. **Path issues**: Use absolute paths when possible
3. **Permission errors**: Ensure write permissions to output directory
4. **Memory issues**: For large datasets, consider processing in batches

### Error Messages:

- `FileNotFoundError`: Check COLMAP sparse reconstruction path
- `JSON decode error`: Verify camera_info_opencv.json format
- `Import errors`: Ensure all dependencies are installed

## Dependencies

Make sure you have the required dependencies:
- numpy
- networkx  
- scipy
- The existing GraphGS dependencies

This enhancement makes it possible to use COLMAP initial poses for creating sophisticated graph-based matching strategies while maintaining compatibility with the existing GraphGS pipeline.
