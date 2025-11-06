#!/usr/bin/env python3
"""
GraphGS Automation Pipeline for Nerf 360 dataset
Automated training, rendering, and evaluation pipeline for GraphGS experiments.

This script automates the complete pipeline:
1. Training with graph-based matching
2. Rendering at specified iteration
3. Metrics evaluation
4. Results consolidation

Usage:
    python automate_graphgs.py                           # Run all scenes with defaults
    python automate_graphgs.py --iteration 30000         # Specify iteration
    python automate_graphgs.py --scenes aloe art car     # Run specific scenes
    python automate_graphgs.py --enable-graph-matching   # Use graph-based matching
    python automate_graphgs.py --consistency-weight 0.1  # Adjust consistency weight

Options:
    --skip-train / --skip-render / --skip-metrics       # Skip specific steps
    --use-consistency / --consistency-weight            # Multi-view consistency params
    --enable-dynamic-sampling / --lambda-dynamic        # Dynamic sampling params
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


# Automatically discover all scenes in dataset directory
def discover_scenes(data_dir: Path) -> list:
    return [d.name for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]

DEFAULT_SCENES = discover_scenes(Path("./dataset"))

DEFAULT_CONFIG = {
    "iteration": 30000,
    "model_prefix": "GraphGS_",
    "output_dir": Path("./output"),
    "data_dir": Path("./dataset"),
    "consolidated_dir": Path("./output/consolidated_metrics"),
    "consistency_weight": 0.05,
    "lambda_dynamic": 0.045,
    "importance_threshold": 1.0,
}

def log(msg: str) -> None:
    """Log message with timestamp"""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[{timestamp}] {msg}")

def run_command(cmd: List[str], cwd: Optional[Path] = None, show_output: bool = True) -> subprocess.CompletedProcess:
    """Run command and handle errors"""
    log(f"Running: {' '.join(cmd)}")
    if cwd:
        log(f"Working directory: {cwd}")
    
    try:
        if show_output:
            result = subprocess.run(cmd, cwd=cwd, check=True, text=True)
        else:
            result = subprocess.run(cmd, cwd=cwd, check=True, text=True, 
                                  capture_output=True)
        return result
    except subprocess.CalledProcessError as e:
        log(f"Command failed with exit code {e.returncode}")
        if hasattr(e, 'stdout') and e.stdout:
            log(f"STDOUT: {e.stdout}")
        if hasattr(e, 'stderr') and e.stderr:
            log(f"STDERR: {e.stderr}")
        raise

def ensure_dir(path: Path) -> None:
    """Create directory if it doesn't exist"""
    path.mkdir(parents=True, exist_ok=True)

def get_model_path(scene: str, prefix: str) -> Path:
    """Get model output path for scene"""
    return DEFAULT_CONFIG["output_dir"] / f"{prefix}{scene}"

def get_scene_data_path(scene: str) -> Path:
    """Get scene data path - use exhaustive folder if it exists (after COLMAP processing), otherwise images_4"""
    exhaustive_path = DEFAULT_CONFIG["data_dir"] / scene / "exhaustive"
    if exhaustive_path.exists():
        return exhaustive_path
    return DEFAULT_CONFIG["data_dir"] / scene / "images_4"

def run_graph_matching(scene: str, args) -> None:
    """Run graph-based matching preprocessing if enabled"""
    if not args.enable_graph_matching:
        return
    
    scene_base_path = DEFAULT_CONFIG["data_dir"] / scene
    
    # Check if graph matching is already done
    exhaustive_path = scene_base_path / "exhaustive"
    opencv_json_path = exhaustive_path / "camera_info_opencv.json"
    
    if exhaustive_path.exists() and opencv_json_path.exists():
        log(f"Graph matching already completed for {scene}, skipping...")
        return
    
    log(f"Running graph-based matching for {scene}")
    
    # Create input directory if it doesn't exist
    input_path = scene_base_path / "input"
    images_path = scene_base_path / "images"
    
    if not input_path.exists() and images_path.exists():
        log(f"Creating input directory for {scene}")
        input_path.mkdir(exist_ok=True)
        # Copy images to input directory
        import shutil
        for img_file in images_path.glob("*"):
            if img_file.is_file():
                shutil.copy2(img_file, input_path / img_file.name)
    
    # Run graph matching script for this scene
    try:
        run_command([
            args.python_bin, "run_modifyMatch.py",
            "--source_path", str(scene_base_path),
            "--match_mode", "E",
            "--create_opencv_json",
            "--create_graph", 
            "--graph_match_mode", "Q"
        ])
        log(f"Graph matching completed for {scene}")
    except subprocess.CalledProcessError:
        log(f"Graph matching failed for {scene}, continuing with default matching")

def train_scene(scene: str, args) -> None:
    """Train GraphGS model for a scene"""
    log(f"Training scene: {scene}")
    
    scene_path = get_scene_data_path(scene)
    model_path = get_model_path(scene, args.model_prefix)
    ensure_dir(model_path)
    
    cmd = [
        args.python_bin, "train.py",
        "-s", str(scene_path),
        "-m", str(model_path),
        "--checkpoint_iterations", "10000", "20000", "30000",
        "--use_consistency", "True",
        "--use_dynamic_sampling", "True",
        "--iteration", str(args.iteration),
        "--eval"
    ]
    
    # Add consistency parameters if enabled
    if args.use_consistency:
        cmd.extend(["--use_consistency", "True"])
        cmd.extend(["--consistency_weight", str(args.consistency_weight)])
    
    # Add dynamic sampling parameters if enabled
    if args.enable_dynamic_sampling:
        cmd.extend(["--enable_dynamic_sampling", "True"])
        cmd.extend(["--lambda_dynamic_sampling", str(args.lambda_dynamic)])
        cmd.extend(["--importance_threshold_low", str(args.importance_threshold)])
    
    # Add other training parameters
    if args.white_background:
        cmd.append("--white_background")
    
    if args.resolution != -1:
        cmd.extend(["--resolution", str(args.resolution)])
    
    run_command(cmd)

def render_scene(scene: str, args) -> None:
    """Render scene at specified iteration"""
    log(f"Rendering scene: {scene} at iteration {args.iteration}")
    
    scene_path = get_scene_data_path(scene)
    model_path = get_model_path(scene, args.model_prefix)
    
    cmd = [
        args.python_bin, "render.py",
        "-m", str(model_path),
        "-s", str(scene_path),
        "--iteration", str(args.iteration)
    ]
    
    if not args.render_train:
        cmd.append("--skip_train")
    
    if not args.render_test:
        cmd.append("--skip_test")
    
    run_command(cmd)

def evaluate_metrics(scene: str, args) -> Dict:
    """Evaluate metrics for rendered scene - both train and test"""
    log(f"Evaluating metrics for scene: {scene}")
    
    model_path = get_model_path(scene, args.model_prefix)
    all_metrics = {}
    
    # Evaluate train metrics
    log(f"Evaluating train metrics for scene: {scene}")
    train_cmd = [
        args.python_bin, "metrics.py",
        "-m", str(model_path),
        "--test_folder", "train"
    ]
    
    try:
        run_command(train_cmd)
        
        # Read train metrics
        train_metrics_file = model_path / "results.json"
        if train_metrics_file.exists():
            with open(train_metrics_file, 'r') as f:
                train_metrics = json.load(f)
            # Save train metrics with specific name
            train_backup_file = model_path / f"results_train_{scene}.json"
            with open(train_backup_file, 'w') as f:
                json.dump(train_metrics, f, indent=2)
            all_metrics["train"] = train_metrics
    except subprocess.CalledProcessError:
        log(f"Train metrics evaluation failed for {scene}")
        all_metrics["train"] = {}
    
    # Evaluate test metrics
    log(f"Evaluating test metrics for scene: {scene}")
    test_cmd = [
        args.python_bin, "metrics.py",
        "-m", str(model_path),
        "--test_folder", "test"
    ]
    
    try:
        run_command(test_cmd)
        
        # Read test metrics
        test_metrics_file = model_path / "results.json"
        if test_metrics_file.exists():
            with open(test_metrics_file, 'r') as f:
                test_metrics = json.load(f)
            # Save test metrics with specific name
            test_backup_file = model_path / f"results_test_{scene}.json"
            with open(test_backup_file, 'w') as f:
                json.dump(test_metrics, f, indent=2)
            all_metrics["test"] = test_metrics
    except subprocess.CalledProcessError:
        log(f"Test metrics evaluation failed for {scene}")
        all_metrics["test"] = {}
    
    # Save combined metrics as the main results.json
    if all_metrics:
        combined_results_file = model_path / "results.json"
        with open(combined_results_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        
        # Save timestamped backup
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_file = model_path / f"results_combined_{scene}_{timestamp}.json"
        with open(backup_file, 'w') as f:
            json.dump(all_metrics, f, indent=2)

    return all_metrics

def consolidate_results(scenes: List[str], args) -> None:
    """Consolidate results from all scenes"""
    log("Consolidating results from all scenes")
    
    consolidated_dir = DEFAULT_CONFIG["consolidated_dir"]
    ensure_dir(consolidated_dir)
    
    all_results = {}
    train_csv_data = []
    test_csv_data = []
    
    for scene in scenes:
        model_path = get_model_path(scene, args.model_prefix)
        results_file = model_path / "results.json"
        
        if results_file.exists():
            with open(results_file, 'r') as f:
                scene_results = json.load(f)
                all_results[scene] = scene_results
                
                # Handle both old format (direct metrics) and new format (train/test structure)
                if isinstance(scene_results, dict):
                    # Check if it has train/test structure
                    if "train" in scene_results and "test" in scene_results:
                        # New format with train/test separation
                        if scene_results["train"]:
                            train_row = {"scene": scene}
                            train_row.update(scene_results["train"])
                            train_csv_data.append(train_row)
                        
                        if scene_results["test"]:
                            test_row = {"scene": scene}
                            test_row.update(scene_results["test"])
                            test_csv_data.append(test_row)
                    else:
                        # Old format - assume it's train data for backward compatibility
                        train_row = {"scene": scene}
                        train_row.update(scene_results)
                        train_csv_data.append(train_row)
    
    # Save consolidated JSON
    with open(consolidated_dir / "all_results.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Save train metrics CSV
    if train_csv_data:
        fieldnames = set()
        for row in train_csv_data:
            fieldnames.update(row.keys())
        fieldnames = sorted(fieldnames)
        
        with open(consolidated_dir / "train_metrics.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(train_csv_data)
    
    # Save test metrics CSV
    if test_csv_data:
        fieldnames = set()
        for row in test_csv_data:
            fieldnames.update(row.keys())
        fieldnames = sorted(fieldnames)
        
        with open(consolidated_dir / "test_metrics.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(test_csv_data)
    
    # Also save combined CSV for backward compatibility
    all_csv_data = train_csv_data + test_csv_data
    if all_csv_data:
        # Add a column to distinguish train/test
        for row in train_csv_data:
            row["split"] = "train"
        for row in test_csv_data:
            row["split"] = "test"
        
        fieldnames = set()
        for row in all_csv_data:
            fieldnames.update(row.keys())
        fieldnames = sorted(fieldnames)
        
        with open(consolidated_dir / "all_metrics.csv", 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_csv_data)
    
    log(f"Results consolidated in {consolidated_dir}")
    log(f"  - Combined results: all_results.json")
    log(f"  - Train metrics: train_metrics.csv")
    log(f"  - Test metrics: test_metrics.csv") 
    log(f"  - All metrics: all_metrics.csv (with split column)")

def main():
    parser = argparse.ArgumentParser(description="GraphGS Automation Pipeline")
    
    # Scene and iteration settings
    parser.add_argument("--scenes", nargs="*", default=DEFAULT_SCENES, 
                       help="Scenes to process")
    parser.add_argument("--iteration", type=int, default=DEFAULT_CONFIG["iteration"],
                       help="Training/rendering iteration")
    parser.add_argument("--model-prefix", default=DEFAULT_CONFIG["model_prefix"],
                       help="Prefix for model output directories")
    
    # Python executable
    parser.add_argument("--python-bin", default=sys.executable,
                       help="Python executable to use")
    
    # Pipeline control
    parser.add_argument("--skip-matching", action="store_true",
                       help="Skip graph matching step")
    parser.add_argument("--skip-train", action="store_true",
                       help="Skip training step")
    parser.add_argument("--skip-render", action="store_true", 
                       help="Skip rendering step")
    parser.add_argument("--skip-metrics", action="store_true",
                       help="Skip metrics evaluation")
    
    # Graph matching
    parser.add_argument("--enable-graph-matching", action="store_true",
                       help="Enable graph-based matching preprocessing")
    
    # Training parameters
    parser.add_argument("--use-consistency", action="store_true", default=True,
                       help="Use multi-view consistency loss")
    parser.add_argument("--consistency-weight", type=float, 
                       default=DEFAULT_CONFIG["consistency_weight"],
                       help="Weight for consistency loss")
    parser.add_argument("--enable-dynamic-sampling", action="store_true",
                       help="Enable dynamic sampling")
    parser.add_argument("--lambda-dynamic", type=float,
                       default=DEFAULT_CONFIG["lambda_dynamic"],
                       help="Lambda for dynamic sampling")
    parser.add_argument("--importance-threshold", type=float,
                       default=DEFAULT_CONFIG["importance_threshold"],
                       help="Importance threshold for dynamic sampling")
    
    # Rendering parameters
    parser.add_argument("--render-train", action="store_true", default=True,
                       help="Render training views")
    parser.add_argument("--render-test", action="store_true", default=True,
                       help="Render test views")
    
    # Scene parameters
    parser.add_argument("--white-background", action="store_true",
                       help="Use white background")
    parser.add_argument("--resolution", type=int, default=-1,
                       help="Training resolution (-1 for original)")
    
    args = parser.parse_args()
    
    # Ensure output directories exist
    ensure_dir(DEFAULT_CONFIG["output_dir"])
    ensure_dir(DEFAULT_CONFIG["consolidated_dir"])
    
    try:
        for i, scene in enumerate(args.scenes, 1):
            log(f"===== Processing scene {i}/{len(args.scenes)}: {scene} =====")
            
            # Check if scene data exists
            scene_path = get_scene_data_path(scene)
            if not scene_path.exists():
                log(f"Scene data not found: {scene_path}")
                continue
            
            # Step 1: Graph-based matching (if enabled)
            if not args.skip_matching:
                run_graph_matching(scene, args)
            
            # Step 2: Training
            if not args.skip_train:
                train_scene(scene, args)
            
            # Step 3: Rendering
            if not args.skip_render:
                render_scene(scene, args)
            
            # Step 4: Metrics evaluation
            if not args.skip_metrics:
                evaluate_metrics(scene, args)
            
            log(f"Completed scene: {scene}")
        
        # Consolidate all results
        if not args.skip_metrics:
            consolidate_results(args.scenes, args)
        
        log("🎉 All scenes completed successfully!")
        
    except KeyboardInterrupt:
        log("❌ Pipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        log(f"❌ Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
