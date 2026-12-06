# ReliaPose: Closing the Loop of Reliability-Aware Temporal Fusion for Video Pose Estimation

Official implementation of **ReliaPose: Closing the Loop of Reliability-Aware Temporal Fusion for Video Pose Estimation (ACM MM 2026)**.

[Paper](https://doi.org/10.1145/3767308.3836593)

## Abstract

Video human pose estimation benefits from temporal context but remains vulnerable to occlusion and motion blur. ReliaPose introduces a closed-loop reliability-aware temporal fusion framework that combines spatial confidence from an independent heatmap head with temporal conformity between frame features. These complementary signals guide temporal attention so that uncertain target positions gather information from reliable neighboring regions. Across shared-parameter refinement rounds, the target representation and its reliability estimates are progressively updated. ReliaPose achieves 89.0, 87.2, and 86.5 mAP on PoseTrack2017, PoseTrack2018, and PoseTrack2021, respectively.


## Environment
The dependency versions specified in `requirements.sh` include:

- Python 3.11
- PyTorch 2.0.1 and torchvision 0.15.2 with CUDA 11.8
- MMCV 2.1.0, MMDetection 3.2.0, MMPose 1.3.1, and MMPreTrain 1.2.0
- NumPy 1.26.4

In your Python environment, run the following from the repository root:

```bash
bash requirements.sh
```

## Data and Pretrained Weights

Download the datasets and prepare the processed annotations from [DCPose](https://github.com/Pose-Group/DCPose) and [PoseTrack21](https://github.com/anDoer/PoseTrack21/). The default configurations expect the following layout:

```text
data/
├── PoseTrack2017/
│   └── posetrack_data/
│       └── images_renamed/
├── PoseTrack2018/
│   └── images/
├── PoseTrack2021/
│   ├── posetrack_data/
│   └── posetrack_person_search/
└── DCPose/
    ├── posetrack17_annotation_dirs/
    ├── posetrack17_json_files/
    ├── posetrack17_precomputed_boxes/
    ├── posetrack18_annotation_dirs/
    ├── posetrack18_json_files/
    └── posetrack18_precomputed_boxes/
```

You can use a symbolic link for `data/` or update the dataset paths in the YAML configurations.

Download the COCO-pretrained ViTPose checkpoint for your chosen backbone from the [MMPose model zoo](https://mmpose.readthedocs.io/en/latest/model_zoo/body_2d_keypoint.html) and place it in `vitpose/`.


## Repository Structure

```text
configs/          # Configurations for PoseTrack2017/2018/2021 and ViT-B/L/H
core/             # Training, evaluation, losses, and optimization
datasets/         # Dataset loading, transforms, and PoseTrack evaluation tools
models/           # ReliaPose and the single-frame ViTPose baseline
utils/            # Utility functions
vitpose/          # ViTPose configurations and initialization weights
train.py          # Training entry point
val.py            # Evaluation entry point
run.sh            # Training launcher
requirements.sh   # Dependency installation
```

## Training

Train ReliaPose with ViT-B on PoseTrack2017 using 8 GPU processes:

```bash
torchrun --nproc_per_node=8 train.py --cfg configs/posetrack2017_VitB.yaml
```

To use a different number of GPUs, change `--nproc_per_node` accordingly (e.g., `--nproc_per_node=4` for 4 GPUs).

## Evaluation

Evaluate a trained ReliaPose checkpoint with its matching configuration:

```bash
python val.py \
    --cfg configs/posetrack2017_VitB.yaml \
    --weights /path/to/best_model.pt \
    --output ./OUTPUTS/eval_posetrack2017_VitB
```

Replace `/path/to/best_model.pt` with your checkpoint path.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wu2026reliapose,
  title     = {ReliaPose: Closing the Loop of Reliability-Aware Temporal Fusion for Video Pose Estimation},
  author    = {Wu, Shining and Li, Zhilin and Zhang, Yixin and Wang, Zilei and Hong, Wenhao and Zeng, Wei},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  pages     = {11700--11708},
  url       = {https://doi.org/10.1145/3767308.3836593},
  doi       = {10.1145/3767308.3836593}
}
```

## Acknowledgements

This project builds on [ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [MMPose](https://github.com/open-mmlab/mmpose), [DCPose](https://github.com/Pose-Group/DCPose), and [Poseidon](https://github.com/CesareDavidePace/poseidon). We thank their authors for making these resources available.
We also thank [xz1203](https://blog.csdn.net/xz1203) for the helpful blog posts on CSDN.
