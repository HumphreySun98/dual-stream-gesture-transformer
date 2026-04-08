# Dual-Stream Spatiotemporal Transformer for Real-Time Hand Gesture Recognition

Real-time hand gesture recognition via a **Dual-Stream Spatiotemporal Transformer (DSST)** on MediaPipe skeletons. The model decouples static hand pose and motion velocity into two parallel Transformer encoders and fuses them late for classification. A Sim-to-Real training protocol (synthetic pretraining + small real-data fine-tuning) enables data-efficient deployment for on-device interactive commands.

> Course project for **CSE 6367 Computer Vision** — Haofei Sun.

## Highlights

- **RGB-free pipeline.** Operates purely on 21 MediaPipe hand landmarks (no raw video), removing redundancy and enabling edge deployment.
- **Dual-stream decomposition.** A Spatial Stream encodes normalized joint positions; a Temporal Stream encodes first-order velocity. Late fusion combines structural pose and kinematic evidence.
- **Data-efficient Sim-to-Real.** Pretrain on 1,200 procedurally generated skeleton trajectories, then fine-tune on only **35** self-recorded real clips across 6 gestures.
- **Real-time.** ~**557 FPS** on a laptop GPU for an 80-frame sequence (≈1.79 ms), supporting multiple inferences per video frame at 60 Hz.
- **Six interactive gestures:** `Open`, `Close`, `Cut`, `Paste`, `Maximize`, `Minimize`.

## Architecture

```
Input: X ∈ R^{T×126}   (T=80 frames, 21 joints × 3 coords × 2 [pos, vel])

         ┌─── pos(63) ──► Linear → +PosEnc → Transformer ──► GAP ─┐
 X ──────┤                                                         ├─► concat → MLP → class
         └─── vel(63) ──► Linear → +PosEnc → Transformer ──► GAP ─┘
```

- `d_model = 128`, `nhead = 4`, `num_layers = 2` per stream
- Learnable positional encodings per stream
- Late fusion via concatenation + `Linear → LayerNorm → ReLU → Dropout → Linear`

## Repository Layout

```
.
├── project_main.py                 # Minimal end-to-end synthetic training script
├── main_gesture_experiments.py     # Full synthetic training + ablations (4 variants)
├── fine_tune_with_real.py          # Sim-to-Real fine-tuning on real_dataset.npz
├── fine_tune_with_real_plot.py     # Fine-tuning with loss/acc curve plotting
├── video_to_skeleton_dataset.py    # Convert real webcam .mp4 → real_dataset.npz
├── real_demo_mediapipe.py          # Webcam / video-file inference demo
├── verify_folder.py                # Batch-verify a class folder of videos
├── checkpoints/                    # Pretrained + finetuned model weights
├── figures/                        # Learning curves & confusion matrices
├── cv/                             # Skeleton visualization utilities
├── real_dataset.npz                # 35 real samples (MediaPipe skeletons, 80×126)
├── demo_open.mp4, demo_close.mp4   # Example gesture clips
└── cvproject.pdf                   # Project report
```

## Installation

```bash
pip install torch numpy scikit-learn matplotlib mediapipe opencv-python
```

Tested with Python 3.10+ and PyTorch 2.x. A CUDA GPU is optional but recommended.

## Quick Start

### 1. Synthetic pretraining + ablation study

Trains four model variants on the procedural synthetic dataset and saves checkpoints / figures:

```bash
python main_gesture_experiments.py
```

Produces:
- `checkpoints/DualStream_Full_best.pth` — full DSST
- `checkpoints/SingleStream_PosOnly_best.pth` — pose-only baseline
- `checkpoints/DualStream_NoVelocity_best.pth` — ablation w/o temporal stream
- `checkpoints/DualStream_NoPosEnc_best.pth` — ablation w/o positional encoding
- Per-model learning curves and confusion matrices under `figures/`.

### 2. Build the real dataset from webcam videos

Place your recordings under a folder, named like `open_01.mp4`, `close_03.mp4`, etc., then:

```bash
python video_to_skeleton_dataset.py
```

This extracts MediaPipe hand landmarks, computes velocities, pads/truncates to 80 frames, and saves `real_dataset.npz`.

### 3. Sim-to-Real fine-tuning

```bash
python fine_tune_with_real.py
```

Loads `checkpoints/DualStream_Full_best.pth` and fine-tunes on `real_dataset.npz`, saving `checkpoints/DualStream_Full_finetuned.pth`.

### 4. Real-time demo

```bash
# Webcam (records ~2 seconds, then predicts)
python real_demo_mediapipe.py

# Or run on a video file
python real_demo_mediapipe.py --video demo_open.mp4
```

The demo automatically prefers the finetuned checkpoint when available.

## Input Representation

Each gesture instance is a tensor `X ∈ R^{80×126}` where:

- `X[:, :63]` — flattened 21-joint 3D landmark positions (`P_t`)
- `X[:, 63:]` — first-order differences `V_t = P_t − P_{t−1}` (instantaneous velocity)

This makes the two streams consume clean, disjoint representations of pose and motion.

## Results (from the report)

| Variant | Synthetic Val Acc |
| --- | --- |
| DualStream (Full) | ~100% |
| SingleStream (pos only) | lower, slower convergence |
| DualStream w/o velocity | degrades on motion-heavy classes |
| DualStream w/o PosEnc | degrades on timing-sensitive classes |

After Sim-to-Real fine-tuning on 35 real clips, the model achieves **>80% class-wise confidence on all six gestures** and **88.2%** confidence on the Open gesture despite minimal real data. A full 80-frame sequence runs in **1.79 ms (~557 FPS)** on a laptop GPU.

See `cvproject.pdf` for the complete methodology, ablations, and discussion.

## Citation

If you find this work useful, please cite the course project report:

```
Haofei Sun. Real-Time Hand Gesture Recognition via Dual-Stream Spatiotemporal
Transformer. CSE 6367 Computer Vision, 2025.
```

## License

Released for academic and research use. See `LICENSE` if included.
