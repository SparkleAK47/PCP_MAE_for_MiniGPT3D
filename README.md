This project builds upon PCP-MAE for the encoder pretraining. Original repository: https://github.com/aHapBean/PCP-MAE.

Force the model configuration to be consistent with MiniGPT-3D.

AMP (bfloat16) is enabled. Training has been migrated to RTX 5090 (conda environment `mae5090`); RTX 3090 (environment `pcpmae`) is still supported. Training strategy: **no early stopping** — use a fixed `max_epoch = 300` so the cosine annealing schedule runs to completion (see the Pre-training section below).

---

## 本仓库说明

本仓库是 PCP-MAE 的 **ShapeNet55-34 分支**，在 [官方实现](https://github.com/aHapBean/PCP-MAE) 基础上进行了以下适配，用于预训练点云编码器并接入 [MiniGPT-3D](https://github.com/TangYuan96/MiniGPT-3D)：

| 项目 | 说明 |
|------|------|
| 数据 | ShapeNet55-34 点云（仅 3 维 xyz），8192 点 |
| 模型 | MaskTransformer（cross-attention），配置与 MiniGPT-3D 的 patch 划分方式对齐：`group_size=32, num_group=512, trans_dim=384, depth=12, num_heads=6` |
| 训练 | bfloat16 AMP，单卡 RTX 5090（`mae5090`）或 RTX 3090（`pcpmae`）可训练（`total_bs=32, step_per_update=4`），`max_epoch=300`，不使用早停 |
| 下游 | 编码器权重导出（`ckpt_extract.py` 自动补 cls）后接入 MiniGPT-3D 四阶段训练（需 3ch→6ch 修复，见「权重导出与修复」） |
| 相关仓库 | **Objaverse 660K 预训练**（V1/V2/Point-MAE/MaskTransformer Point-MAE）代码位于 [PCP-MAE_with_Objaverse](../PCP-MAE_with_Objaverse) |

### 快速开始

```bash
cd /data/workspace/PCP-MAE_with_ShapeNet

# 单卡训练
CUDA_VISIBLE_DEVICES=0 python main.py \
    --config "cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml" \
    --exp_name pcpmae_pretrain \
    --seed 42
```

### 文件索引

| 路径 | 用途 |
|------|------|
| [`cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml`](cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml) | ShapeNet55-34 预训练配置（**唯一可用的预训练 config**） |
| [`cfgs/dataset_configs/ShapeNet-55.yaml`](cfgs/dataset_configs/ShapeNet-55.yaml) | ShapeNet55-34 数据集路径配置 |
| [`models/PCP_MAE.py`](models/PCP_MAE.py) | 模型定义（**仅含 MaskTransformer**，无 encoder_type 选择） |
| [`models/pointbert_mg/`](models/pointbert_mg/) | MiniGPT-3D 兼容的 PointTransformer 实现 |
| [`ckpt_extract.py`](ckpt_extract.py) | 通用权重提取脚本（自动补齐 cls_token/cls_pos；导出后仍需 3ch→6ch 修复，见下方章节） |
| [`note.txt`](note.txt) | 实验命令速查 |

> **主文档**：全部实验流程、编码器变体说明、MiniGPT-3D 训练与评测的完整文档请参阅 [MiniGPT-3D README](../MiniGPT-3D/README.md)。

---

# PCP-MAE (NeurIPS 2024 Spotlight)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/pcp-mae-learning-to-predict-centers-for-point/3d-point-cloud-classification-on-scanobjectnn)](https://paperswithcode.com/sota/3d-point-cloud-classification-on-scanobjectnn?p=pcp-mae-learning-to-predict-centers-for-point)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/pcp-mae-learning-to-predict-centers-for-point/few-shot-3d-point-cloud-classification-on-1)](https://paperswithcode.com/sota/few-shot-3d-point-cloud-classification-on-1?p=pcp-mae-learning-to-predict-centers-for-point)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/pcp-mae-learning-to-predict-centers-for-point/few-shot-3d-point-cloud-classification-on-2)](https://paperswithcode.com/sota/few-shot-3d-point-cloud-classification-on-2?p=pcp-mae-learning-to-predict-centers-for-point)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/pcp-mae-learning-to-predict-centers-for-point/few-shot-3d-point-cloud-classification-on-3)](https://paperswithcode.com/sota/few-shot-3d-point-cloud-classification-on-3?p=pcp-mae-learning-to-predict-centers-for-point)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/pcp-mae-learning-to-predict-centers-for-point/few-shot-3d-point-cloud-classification-on-4)](https://paperswithcode.com/sota/few-shot-3d-point-cloud-classification-on-4?p=pcp-mae-learning-to-predict-centers-for-point)

> [**PCP-MAE: Learning to Predict Centers for Point Masked Autoencoders**](https://arxiv.org/abs/2408.08753) **NeurIPS 2024 spotlight** <br>
> [Xiangdong Zhang](https://scholar.google.com/citations?user=5S-TKKoAAAAJ&hl=zh-CN&oi=sra)\*, [Shaofeng Zhang](https://scholar.google.com/citations?user=VoVVJIgAAAAJ&hl=zh-CN&oi=sra)\* and [Junchi Yan](https://scholar.google.com/citations?user=ga230VoAAAAJ&hl=zh-CN&oi=sra) <br> 
<!-- [Arxiv](https://arxiv.org/abs/2408.08753)  -->

</h2>
<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for the latest update.  </h2>


## PCP-MAE: Learning to Predict Centers for Point Masked Autoencoders

<div  align="center">    
 <img src="./figs/overview.jpg" width = "1100"  align=center />
 <p>Figure 1: Overview of the proposed PCP-MAE.</p>
</div>

## 📰 News

<!-- - 🍾 Oct, 2024: The corresponding checkpoints are released. -->
<!-- - 📌 Oct, 2024: The training and inference code is released. -->
- 💥 Aug, 2024: PCP-MAE is available in [arxiv](https://arxiv.org/abs/2408.08753).
- 🎉 Sept, 2024: [**PCP-MAE**](https://arxiv.org/abs/2408.08753) is accepted by NeurIPS 2024 as **spotlight**.
- 📌 Oct, 2024: The corresponding checkpoints are released in [Google Drive](https://drive.google.com/drive/folders/18E04xV5r4GtjhLGJIc9Ulo1F5DuOTYU6?usp=drive_link) and the code will be coming soon.
- 📌 Oct, 2024: The code has been released.
- 💡 Nov, 2024: The introduction to PCP-MAE is added.
- 🎉 June, 2025: Our work [**Point-PQAE**](https://github.com/aHapBean/Point-PQAE) is accepted by **ICCV 2025**, which introduces a new paradigm for point cloud self-supervised learning.


## ✅ TODO List
- [x] Complete the introduction for the PCP-MAE project.
- [x] Publish the training and inference code.
- [x] Release the checkpoints for pre-training and finetuning.

## 🔍 Introduction
<!-- Masked autoencoder has been widely explored in point cloud self-supervised learning, whereby the point cloud is generally divided into visible and masked parts. These methods typically include an encoder accepting visible patches (normalized) and corresponding patch centers (position) as input, with the decoder accepting the output of the encoder and the centers (position) of the masked parts to reconstruct each point in the masked patches. Then, the pre-trained encoders are used for downstream tasks.  -->

In this paper, we show a motivating empirical result that **when directly feeding the centers of masked patches to the decoder without information from the encoder, it still reconstructs well.** In other words, the centers of patches are important and the reconstruction objective does not necessarily rely on representations of the encoder, thus preventing the encoder from learning semantic representations. 

**In short, the [2D MAE](https://arxiv.org/pdf/2111.06377) and [Point-MAE](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136620591.pdf) differ in several aspects, as shown in the figure below.** Therefore, it is inappropriate to directly transfer 2D MAE operations to the 3D domain.

<div align="center">
    <img src="./figs/comparison.png" width="1100" />
    <p>Figure 2: When the encoder in Point-MAE is removed, the point cloud can still be reconstructed.</p>
</div>

Based on this key observation, we propose a simple yet effective method, i.e., learning to Predict Centers for Point Masked AutoEncoders (**PCP-MAE**) which guides the model to learn to predict the significant centers and use the predicted centers to replace the directly provided centers. 
<!-- Specifically, we propose a Predicting Center Module (PCM) that shares parameters with the original encoder with extra cross-attention to predict centers.  -->

Our method is of **high pre-training efficiency** compared to other alternatives and **achieves great improvement** over Point-MAE, particularly surpassing it by 5.50% on OBJ-BG, 6.03% on OBJ-ONLY, and 5.17% on PB-T50-RS for 3D object classification on the ScanObjectNN dataset.

<div align="center">
    <img src="./figs/training_comparison.png" width="1100" />
    <p>Figure 3: Efficiency and performance comparison.</p>
</div>

To ensure a fair time comparison, the code for Point-MAE should be modified slightly in two ways:

1. Add "config.dataset.train.others.whole = True" to the training to align [Point-FEMAE](https://github.com/zyh16143998882/AAAI24-PointFEMAE) and our method.
2. Instead of using KNN_CUDA, change it into the knn_point function (refer to the official code of [ReCon](https://arxiv.org/abs/2302.02318), [Point-FEMAE](https://arxiv.org/abs/2312.10726) or our PCP-MAE) which directly uses torch operation to align with Point-FEMAE and our approach. This will significantly increase the training speed.

## PCP-MAE Models
| Task              | Dataset        | Config                                                               | Acc.       | Checkpoints Download                                                                                     |
|-------------------|----------------|----------------------------------------------------------------------|------------|----------------------------------------------------------------------------------------------------------|
| Pre-training      | ShapeNet       | [[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml](cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml)                        | N.A.       | [Pre-train](https://drive.google.com/drive/folders/1smQMWBBEdMOXVAzIBs3xCBrcyQDg8_GS?usp=drive_link)           |
| Classification    | ScanObjectNN   | [finetune_scan_objbg.yaml](./cfgs/finetune_scan_objbg.yaml)     | 95.52%     | [OBJ_BG](https://drive.google.com/drive/folders/1He3bUfXJ36nwAcGbQE4I9tOUnxjEmfae?usp=drive_link)          |
| Classification    | ScanObjectNN   | [finetune_scan_objonly.yaml](./cfgs/finetune_scan_objonly.yaml) | 94.32%     | [OBJ_ONLY](https://drive.google.com/drive/folders/1xuJlAwSYMwc0bTKvnzaoePggMrLqQw3r?usp=drive_link)        |
| Classification    | ScanObjectNN   | [finetune_scan_hardest.yaml](./cfgs/finetune_scan_hardest.yaml) | 90.35%     | [PB_T50_RS](https://drive.google.com/drive/folders/1YWJrThywU6G4yoUn4-GvtnHH_bi_Uprp?usp=drive_link)       |
| Classification    | ModelNet40(1k) w/o voting | [finetune_modelnet.yaml](./cfgs/finetune_modelnet.yaml)         | 94.1%      | [ModelNet40_1K](https://drive.google.com/drive/folders/1JqZGKMjisagw6R1L8BwIbiWQLTJAFVjX?usp=drive_link)     |
| Classification    | ModelNet40(1k) w/ voting | [finetune_modelnet.yaml](./cfgs/finetune_modelnet.yaml)         | 94.4%      | [ModelNet40_1K_voting](https://drive.google.com/drive/folders/1YVlGr52OT3IYOmQ4b1AJc-9Xg6cS_GQh?usp=drive_link)     |
| Part Segmentation | ShapeNetPart   | [segmentation](./segmentation)                                       | 84.9% Cls.mIoU | TBD        |
| Scene Segmentation | S3DIS   | [semantic_segmentataion](./semantic_segmentation)                                       | 61.3% mIoU | TBD        |

| Task              | Dataset    | Config                                   | 5w10s (%)  | 5w20s (%)  | 10w10s (%) | 10w20s (%) | Download                                                                                       |
|-------------------|------------|------------------------------------------|------------|------------|------------|------------|------------------------------------------------------------------------------------------------|
| Few-shot learning | ModelNet40 | [fewshot.yaml](./cfgs/fewshot.yaml) | 97.4 ± 2.3 | 99.1 ± 0.8 | 93.5±3.7 | 95.9±2.7 | [FewShot](https://drive.google.com/drive/folders/1EVvSeAS47Wx0pFUO2UbBbTWOB00NVX2M?usp=drive_link) |


The checkpoints and logs have been released on [Google Drive](https://drive.google.com/drive/folders/18E04xV5r4GtjhLGJIc9Ulo1F5DuOTYU6?usp=drive_link). To fully reproduce our reported results, we recommend fine-tuning the pre-trained ckpt-300 with different random seeds (typically 8 different seeds) and recording the best performance which is also adopted by other peer methods (e.g. [Point-MAE](https://github.com/Pang-Yatian/Point-MAE) and [ReCon](https://github.com/qizekun/ReCon)). Occasionally, ckpt-275 may outperform ckpt-300, so we encourage you to try to fine-tune with both ckpt-300 and ckpt-275.

---

## 接入 MiniGPT-3D

ShapeNet55-34 编码器（MaskTransformer，仅 3 维 xyz）训练完成后，需导出权重并修复后才能被 MiniGPT-3D（6 维 xyz+rgb 输入）加载。

> **完整流程**（包括权重导出、修复、四阶段训练、评测）请参阅 **[MiniGPT-3D 主 README](../MiniGPT-3D/README.md)**，本文档仅保留简要步骤。

### 权重导出与修复

```bash
# 1. 导出（ckpt_extract.py 自动补齐 cls_token/cls_pos，输出 160 个键，{'base_model': ...} 格式）
python ckpt_extract.py \
  --ckpt "experiments/[ShapeNet55-34]PCP‑MAE+MaskTransformer/pretrain/pcpmae_pretrain/ckpt-last.pth" \
  --out pcpmae_ShapeNet.pth

# 2. 复制到 MiniGPT-3D
cp pcpmae_ShapeNet.pth /data/workspace/MiniGPT-3D/params_weight/pc_encoder/

# 3. 修复维度失配：3ch → 6ch（cls 已在第 1 步生成，此步为 no-op 校验）
cd /data/workspace/MiniGPT-3D
python fix_pcpmae_shapenet.py \
  --src params_weight/pc_encoder/pcpmae_ShapeNet.pth \
  --dst params_weight/pc_encoder/pcpmae_ShapeNet_fixed.pth
```

维度失配细节（ShapeNet55-34 权重与其他编码器的唯一差异）：

| 项目 | 官方/其他编码器 | ShapeNet55-34 预训练导出 | 修复后 |
|------|------------------|----------------------|------|
| `encoder.first_conv.0.weight` | `(128, 6, 1)` | `(128, 3, 1)`（仅 xyz） | `(128, 6, 1)` |
| `encoder.cls_token` | 有 | **缺失** | 第 1 步自动生成（trunc_normal，std=0.02） |
| `encoder.cls_pos` | 有 | **缺失** | 第 1 步自动生成 |

- `first_conv` 为 1×1 卷积：RGB 3 通道补零，等价于黑色输入约定（MiniGPT-3D 对无 RGB 的 ShapeNet 样本的默认行为）。
- `fix_pcpmae_shapenet.py` 自带一致性检查：对照 `point_model.pth`（官方 ULIP-2）报告 missing / unexpected / 形状失配的键，修复后应全部通过。
- 当前已导出权重归档在 `MiniGPT-3D/params_weight/pc_encoder/old/`（`pcpmae_ShapeNet.pth` / `pcpmae_ShapeNet_fixed.pth`）；预训练权重归档在 `/data/datasets/PCP_checkpoint/Early-Stopping/[ShapeNet55-34]PCP‑MAE+MaskTransformer/`。

后续 MiniGPT-3D 训练与评测流程见 **[MiniGPT-3D 主 README §5–§7](../MiniGPT-3D/README.md)**。

---

## Requirements
PyTorch >= 1.7.0 < 1.11.0;
python >= 3.7;
CUDA >= 9.0;
GCC >= 4.9;
torchvision;

```
# Quick Start
conda create -n pcpmae python=3.10 -y
conda activate pcpmae

# Install pytorch
conda install pytorch==2.0.1 torchvision==0.15.2 cudatoolkit=11.8 -c pytorch -c nvidia
# pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 -f https://download.pytorch.org/whl/torch_stable.html

# Install required packages
pip install -r requirements.txt
```

```
# Install the extensions
# Chamfer Distance & emd
cd ./extensions/chamfer_dist
python setup.py install --user
cd ./extensions/emd
python setup.py install --user
# PointNet++
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
```

> 注：当前预训练流程只依赖 `chamfer_dist`（loss=cdl2），未使用 `emd` 扩展。在 `mae5090` 环境（RTX 5090）下直接使用纯 PyTorch 实现即可，**无需编译**（环境搭建详见 [PCP-MAE_with_Objaverse README](../PCP-MAE_with_Objaverse/README.md) 第 1 节）；以上编译步骤仅适用于历史 `pcpmae`（RTX 3090）环境。


## Datasets

We use ShapeNet, ScanObjectNN, ModelNet40, ShapeNetPart and S3DIS in this work. See [DATASET.md](./DATASET.md) for details.

## Pre-training

> **本仓库仅支持 ShapeNet55-34 预训练**（配置见 `cfgs/dataset_configs/ShapeNet-55.yaml`），模型为 MaskTransformer（cross-attention），配置已对齐 MiniGPT-3D。
> 若需 **Objaverse 660K** 上的 V1/V2/Point-MAE/MaskTransformer Point-MAE 预训练，请前往同级目录的 **[PCP-MAE_with_Objaverse](../PCP-MAE_with_Objaverse)** 仓库。

To pretrain PCP-MAE on ShapeNet55-34 training set, run the following command. If you want to try different models or masking ratios etc., first create a new config file, and pass its path to --config.

```
CUDA_VISIBLE_DEVICES=<GPU> python main.py --config "cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml" --exp_name <output_file_name>
```

训练策略：**不使用早停**；固定 `max_epoch`（本仓库默认 300，且 `scheduler.kwargs.epochs` 需与之相同），让余弦退火调度跑完整个周期。输出目录为 `experiments/[ShapeNet55-34]PCP‑MAE+MaskTransformer/pretrain/<output_file_name>/`。
## Fine-tuning

> 以下为原始论文在 ScanObjectNN / ModelNet40 上的微调评测流程（使用 ShapeNet 预训练权重）。对于本仓库的 ShapeNet55-34 编码器，下游评测统一通过 MiniGPT-3D 进行（见上方「接入 MiniGPT-3D」章节）。

Fine-tuning on ScanObjectNN, run:
```
# Select one config from finetune_scan_objbg/objonly/hardest.yaml
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --config cfgs/finetune_scan_hardest.yaml \
--finetune_model --exp_name <output_file_name> --ckpts <path/to/pre-trained/model> --seed $RANDOM


# Test with fine-tuned ckpt
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --test --config cfgs/finetune_scan_hardest.yaml \
--exp_name <output_file_name> --ckpts <path/to/best/fine-tuned/model>
```
Fine-tuning on ModelNet40, run:
```
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --config cfgs/finetune_modelnet.yaml \
--finetune_model --exp_name <output_file_name> --ckpts <path/to/pre-trained/model> --seed $RANDOM

# Test with fine-tuned ckpt
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --test --config cfgs/finetune_modelnet.yaml \
--exp_name <output_file_name> --ckpts <path/to/best/fine-tuned/model>
```
Voting on ModelNet40, run:
```
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --test --config cfgs/finetune_modelnet.yaml \
--exp_name <output_file_name> --ckpts <path/to/best/fine-tuned/model> --seed $RANDOM --vote
```
Few-shot learning, run:
```
CUDA_VISIBLE_DEVICES=<GPUs> python main.py --config cfgs/fewshot.yaml --finetune_model \
--ckpts <path/to/pre-trained/model> --exp_name <output_file_name> --way <5 or 10> --shot <10 or 20> --fold <0-9> --seed $RANDOM
```
Part segmentation on ShapeNetPart, run:
```
cd segmentation
python main.py --gpu <gpu_id> --ckpts <path/to/pre-trained/model> \
--log_dir <log_dir> --learning_rate 0.0002 --epoch 300 \
--root <path/to/data> \
--seed $RANDOM
```
Semantic segmentation on S3DIS, run:
```
cd semantic_segmentation
python main.py --ckpts <path/to/pre-trained/model> \
--root path/to/data --learning_rate 0.0002 --epoch 60 --gpu <gpu_id> --log_dir <log_dir>
```

## Visualization
Simple visualization, run:
```
python main_vis.py --config "cfgs/pretrain/[ShapeNet55-34]PCP‑MAE+MaskTransformer.yaml" --exp_name final_vis \
--ckpts <path/to/pre-trained/model> --test
```

In addition to the simple method mentioned above for visualizing point clouds, we use the [PointFlowRenderer](https://github.com/zekunhao1995/PointFlowRenderer) repository to render high-quality point cloud images.

## Contact

If you have any questions related to the code or the paper, feel free to email Xiangdong (`zhangxiangdong@sjtu.edu.cn`) or Shaofeng (`sherrylone@sjtu.edu.cn`).

## License

PCP-MAE is released under MIT License. See the [LICENSE](./LICENSE) file for more details. Besides, the licensing information for `pointnet2` modules is available [here](https://github.com/erikwijmans/Pointnet2_PyTorch/blob/master/UNLICENSE).

## Acknowledgements

This codebase is built upon [Point-MAE](https://github.com/Pang-Yatian/Point-MAE), [ReCon](https://github.com/qizekun/ReCon), [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch).

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{zhang2024pcp,
  title={PCP-MAE: Learning to Predict Centers for Point Masked Autoencoders},
  author={Zhang, Xiangdong and Zhang, Shaofeng and Yan, Junchi},
  journal={arXiv preprint arXiv:2408.08753},
  year={2024}
}
```