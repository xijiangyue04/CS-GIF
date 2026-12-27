# CS-GIF

**Curve-Shell Geometric Information Fusion Network for Efficient Point Cloud Understanding**

CS-GIF integrates curve features and distance-ordered shell features within a [CurveNet](https://github.com/tiangexiang/CurveNet) backbone. This repository provides the CS-GIF implementation for ModelNet40 and ScanObjectNN classification and ShapeNetPart part segmentation. The model classes retain the name `CurveNet`.

[Logs and weights](#logs-and-weights) · [Validation experiments](#validation-experiments) · [Network architecture](#network-architecture) · [Efficiency measurements](#efficiency-measurements)

## Results and evaluation protocols

### Validation-based classification (Table 7)

Each entry is the mean overall accuracy (OA) and sample standard deviation over five runs, in percent. The protocol selects a checkpoint by validation OA and evaluates its raw weights on the official test set in a single pass without EMA or voting.

| Dataset | CurveNet | CS-GIF |
| --- | ---: | ---: |
| ModelNet40 | 92.46 ± 0.36 | 92.80 ± 0.45 |
| ScanObjectNN (PB_T50_RS) | 81.56 ± 0.41 | 83.71 ± 0.21 |

### Original benchmarks

These are the best observed CS-GIF scores under the original protocol. Classification uses test OA for checkpoint selection. ShapeNetPart combines the training and validation subsets and selects checkpoints by test instance mIoU. The augmented runs evaluate EMA weights with ten voting passes.

| Dataset | Metric | Single pass (%) | EMA + voting (%) |
| --- | --- | ---: | ---: |
| ModelNet40 | OA | 93.8 | 94.2 |
| ScanObjectNN (PB_T50_RS) | OA | 85.5 | 85.8 |
| ShapeNetPart | Instance mIoU | 86.9 | 87.1 |

The reported **85.36 ms** is the single-pass classification latency at batch size 1 with 1,024 input points. It excludes voting.

## Logs and weights

The available experimental logs and model checkpoints for CS-GIF and CurveNet are publicly available in the directory of this repository.

| Experiment | CurveNet | CS-GIF |
| --- | --- | --- |
| Original ScanObjectNN | 5 training logs and weights | 5 training logs and weights |
| ModelNet40, Table 7 | 5 training logs and weights | 5 evaluation logs and weights |
| ScanObjectNN, Table 7 | 5 training logs and weights | 5 evaluation logs and weights |

The original ScanObjectNN summaries in Section 4.4.2 round each run to one decimal place before aggregation. Table 7 uses the logged precision. The archive flags one original CS-GIF ScanObjectNN checkpoint (run 1) whose batch counter requires verification.

The official CurveNet repository provides the baseline model. The modified baseline training script and split indices are not included in this repository.

The archive covers the three experiments above. It excludes ShapeNetPart, augmented inference and original ModelNet40 checkpoints. The commands below include training examples for these settings.

## Installation

From the repository root, create the Linux environment defined in [environment.yml](environment.yml). It specifies Python 3.10.19 and PyTorch 2.9.0 with CUDA 12.8.

```bash
conda env create -f environment.yml
conda activate curvenet_new
cd core
python main_cls.py --help
python main_partseg.py --help
```

Run all remaining commands from `core/` in Bash. Use a fresh experiment name for each training run. The scripts append to existing logs and may overwrite weights under the same name. Omit `--eval` for training and use `--eval=True` for evaluation.

### Dataset layout

Place the HDF5 files under the following paths relative to the repository root. Dataset files are excluded from the package.

| Dataset | Expected location |
| --- | --- |
| ModelNet40 | `data/modelnet40_ply_hdf5_2048/` containing the training and test HDF5 files |
| ScanObjectNN (PB_T50_RS) | `data/scanobjectnn/main_split/training_objectdataset_augmentedrot_scale75.h5` and `data/scanobjectnn/main_split/test_objectdataset_augmentedrot_scale75.h5` |
| ShapeNetPart | `data/shapenet_part_seg_hdf5_data/hdf5_data/` containing the train, validation and test HDF5 files |

### Evaluate a pretrained CS-GIF checkpoint

After preparing the datasets, run the following commands from `core/` to evaluate the first Table 7 checkpoint for each dataset. The seeds match the archived evaluation logs. Each command uses a single pass without EMA or voting.

```bash
python main_cls.py --dataset modelnet40 --exp_name archived_m40_eval1 \
  --eval=True --seed 8962 --split_seed 2026 \
  --val_split ../data/stratified_90_10_modelnet40.json \
  --model_path ../CS-GIF_Records/checkpoints/CS-GIF/modelnet40_val_run1/models/model.t7

python main_cls.py --dataset scanobjectnn --exp_name archived_scan_eval1 \
  --eval=True --seed 9558 --split_seed 2026 \
  --val_split ../data/stratified_90_10_scanobjectNN.json \
  --model_path ../CS-GIF_Records/checkpoints/CS-GIF/scanobjectnn_val_run1/models/model.t7
```

Use the `CS-GIF/` weights with this repository. The `CurveNet/` weights require the original baseline architecture.

### Training settings

Both tasks use SGD for 200 epochs, batch size 32, momentum 0.9, weight decay 0.0001 and label smoothing 0.2. The SGD code multiplies the command-line learning rate by 100.

| Task | Points | Default `--lr` | Initial SGD rate | Schedule |
| --- | ---: | ---: | ---: | --- |
| Classification | 1,024 | 0.001 | 0.1 | Cosine annealing to 0.001 |
| Part segmentation | 2,048 | 0.0005 | 0.05 | Multiply by 0.1 at epochs 140 and 180 |

The loaders take the first requested points from each stored sample. Training applies per-axis scaling in [2/3, 3/2], translation in [−0.2, 0.2] and point shuffling. Segmentation labels follow the same permutation. Validation and testing omit these training augmentations.

## Validation experiments

Use the supplied [ModelNet40 split](data/stratified_90_10_modelnet40.json) or [ScanObjectNN split](data/stratified_90_10_scanobjectNN.json). Both stratify the official training set by class. ModelNet40 uses 8,856 training and 984 validation samples. ScanObjectNN uses 10,274 and 1,142, respectively.

The [loader](core/data.py) reads ModelNet40 files in sorted path order and ScanObjectNN samples in HDF5 row order. It checks the training data fingerprint and split settings. Keep the JSON filenames and capitalization exactly as shown. A missing training split path causes the loader to generate a new file.

The commands use [main_cls.py](core/main_cls.py) for both datasets. The following example runs **five new trials per dataset**. Seeds 1–5 are examples for new training runs. The split stays fixed. To run one trial, change the inner loop to `for seed in 1`.

```bash
(
  set -e
  for ds in modelnet40 scanobjectnn
  do
    if [ "$ds" = modelnet40 ]
    then
      split=../data/stratified_90_10_modelnet40.json
    else
      split=../data/stratified_90_10_scanobjectNN.json
    fi
    test -f "$split"
    for seed in 1 2 3 4 5
    do
      run="csgif_${ds}_val_${seed}"
      python main_cls.py --dataset "$ds" --exp_name "$run" \
        --val_split "$split" --split_seed 2026 --seed "$seed"
      python main_cls.py --dataset "$ds" --exp_name "${run}_test" \
        --val_split "$split" --split_seed 2026 --seed "$seed" \
        --eval=True --model_path "../checkpoints/$run/models/model.t7"
    done
  done
)
```

With `--val_split`, training starts from scratch, disables EMA and voting, and saves the last checkpoint tied for the highest validation OA. Training writes `split_manifest.json` and `best_checkpoint.json` in the run directory. The evaluation directory contains `eval.log` and `test_result.json`. Use the matching checkpoint for testing. The evaluation flag alone cannot verify how an external checkpoint was selected.

## Original benchmark commands

### Classification

Omitting `--val_split` enables the original test-based checkpoint selection, including when EMA is enabled. The word “validation” in the EMA console message refers to that test-set check. Each loop runs both datasets.

```bash
for ds in modelnet40 scanobjectnn
do
  run="csgif_${ds}_original"
  python main_cls.py --dataset "$ds" --exp_name "$run"
  python main_cls.py --dataset "$ds" --exp_name "${run}_test" \
    --eval=True --model_path "../checkpoints/$run/models/model.t7"
done
```

For EMA training and ten-pass evaluation, use the separately saved `model_ema.t7`.

```bash
for ds in modelnet40 scanobjectnn
do
  run="csgif_${ds}_ema"
  python main_cls.py --dataset "$ds" --exp_name "$run" --use_ema --ema_decay 0.999
  python main_cls.py --dataset "$ds" --exp_name "${run}_test" \
    --eval=True --num_votes 10 --model_path "../checkpoints/$run/models/model_ema.t7"
done
```

### ShapeNetPart segmentation

The standard entry point is [main_partseg.py](core/main_partseg.py). The [EMA and voting entry point](core/strategies.py) saves EMA weights as `model.t7` in its own experiment directory.

```bash
python main_partseg.py --exp_name csgif_part
python main_partseg.py --exp_name csgif_part_test --eval=True \
  --model_path ../checkpoints/csgif_part/models/model.t7

python strategies.py --exp_name csgif_part_ema --use_ema --ema_decay 0.999
python strategies.py --exp_name csgif_part_ema_test --eval=True --num_votes 10 \
  --model_path ../checkpoints/csgif_part_ema/models/model.t7
```

For both tasks, EMA starts from the initial model state. After each optimization step it averages floating-point parameters and buffers with decay 0.999 and copies integer buffers. Checkpoint selection uses one pass. Voting averages softmax probabilities from one unscaled pass and nine independently scaled passes, each using one uniform isotropic scale per sample in [0.87, 1.15).

## Network architecture

The table summarizes the default [classification](core/models/curvenet_cls.py) and [segmentation](core/models/curvenet_seg.py) encoders. Channels refer to stage outputs. The curve column gives the number of curves and the length of each curve. CPE denotes curve positional encoding. The [CIC implementation](core/models/curvenet_util.py) uses four shells wherever the shell branch is active.

| Encoder | Stage | Points | Channels | CIC blocks | K | Curves × length | CPE | Shell | LightLPFA |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Classification | 1 | 1,024 | 64 | 2 | 20 | 100 × 5 | Yes | Yes | No |
| Classification | 2 | 1,024 | 128 | 2 | 20 | 100 × 5 | Yes | Yes | No |
| Classification | 3 | 256 | 256 | 2 | 20 | — | No | No | Yes |
| Classification | 4 | 64 | 512 | 2 | 20 | — | No | No | Yes |
| Segmentation | 1 | 2,048 | 64 | 2 | 32 | 100 × 5 | Yes | Yes | No |
| Segmentation | 2 | 512 | 128 | 2 | 32 | 100 × 5 | Yes | Yes | No |
| Segmentation | 3 | 128 | 256 | 2 | 32 | — | No | Yes | No |
| Segmentation | 4 | 32 | 512 | 2 | 31 | — | No | No | No |
| Segmentation | 5 | 8 | 1,024 | 3 | 7 | — | No | No | Yes |

The segmentation decoder propagates features to 32, 128, 512 and 2,048 points with MLP widths [512, 512], [256, 256], [128, 128] and [64, 64]. The first three stages each use one CIC block. The final stage concatenates coordinates, local features, two global features and the 16-way category vector before two 256-channel CIC blocks. The head predicts 50 part labels.

## Efficiency measurements

The classification benchmark uses FP32, evaluation mode, disabled gradients and batch size 1. The script creates inputs on the device before timing, includes k-nearest neighbor search and farthest point sampling in the forward pass, and synchronizes the GPU before and after each timed loop. Data transfer and voting are excluded.

The paper uses PyTorch Profiler for supported FLOPs. The [profiling script](core/profile_model.py) prefers THOP when installed. Use the supplied environment without THOP and check for `FLOPs by torch.profiler` in the output.

```bash
for round in {1..10}
do
  python profile_model.py --task cls --device cuda --batch_size 1 \
    --num_points 1024 --warmup 50 --repeat 200 > "latency_${round}.txt"
done
```

Report the mean and standard deviation of the ten per-batch latency values. The paper used an NVIDIA GeForce RTX 5060 Ti with 16 GB of memory. Hardware and software versions can affect latency.
