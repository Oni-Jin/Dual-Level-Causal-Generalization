# DLCG

DINOv2 ViT-B/14 域泛化代码，包含 DVCA、DPBA 和 CIFA。以下命令均在 `paper-code/` 目录中执行，训练和测试命令使用 Bash。

## Environment

环境配置示例：Linux、Python 3.10、PyTorch 2.2.2、torchvision 0.17.2、CUDA 12.1。

```bash
conda create -n dlcg python=3.10 -y
conda activate dlcg
python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy>=1.23,<2" "pillow>=9.3" "scikit-learn>=1.1" "threadpoolctl>=3.1" "wilds>=2.0"
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

需安装兼容 CUDA 12.1 的 NVIDIA 驱动；上面的 PyTorch wheel 自带 CUDA 运行时。其他 CUDA 版本的安装方式见 [PyTorch 官方说明](https://pytorch.org/get-started/previous-versions/)。本配置为安装示例，不代表论文所有历史实验使用的环境。

下载 DINOv2 预训练权重：

```bash
mkdir -p model_checkpoints2
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o model_checkpoints2/dinov2_vitb14_pretrain.pth
```

首次运行还会通过 Torch Hub 下载固定版本的 DINOv2 骨干源码，需要能够访问 GitHub。

训练报告默认隐藏工作目录和 Python 环境目录，绝对路径导出为相对路径或文件名。包外的预训练权重仅记录文件名和 SHA-256；第二阶段请继续通过 `--dinov2-weights` 指定实际权重路径。使用包外消融清单时，同样需通过 `--ablation-manifest` 指定实际位置。日志中的文件名、实验名和数据集内部相对路径仍会保留，命名时请避免包含个人信息。WILDS 可通过 `WILDS_ROOT` 设置数据位置，默认使用 `/project/WILDS`。

macOS 可能在文件被访问后重新生成访问控制扩展属性。发布源码包时，在 `paper-code/` 的上一级目录运行以下命令，排除扩展属性和访问控制信息，并统一归档中的所有者名称：

```bash
COPYFILE_DISABLE=1 tar --no-xattrs --no-acls --no-mac-metadata \
  --uid 0 --gid 0 --uname root --gname root \
  --exclude='paper-code/outputs' --exclude='paper-code/model_checkpoints*' \
  --exclude='__pycache__' --exclude='.DS_Store' \
  -czf paper-code.tar.gz paper-code
```

## Datasets

### 下载

| 数据集 | 类别数 | 下载与解压方式 |
| --- | --- | --- |
| PACS | 7 | 下载 [PACS.zip](https://drive.google.com/file/d/1JFr8f805nMUelQWWmfnJR3y4_SYoN5Pd/view)，解压后将 `kfold/` 重命名为 `PACS/`。原始项目见 [PACS](https://dali-dl.github.io/project_iccv2017.html)。 |
| VLCS | 5 | 下载 [VLCS.tar.gz](https://drive.google.com/file/d/1skwblH1_okBwxWxmRsp9_qi15hyPpxg8/view)，解压保留 `VLCS/`。该整理版链接来自 [DomainBed](https://github.com/facebookresearch/DomainBed/blob/main/domainbed/scripts/download.py)。 |
| OfficeHome | 65 | 在 [官方页面](https://www.hemanthdv.org/officeHomeDataset.html) 点击 Dataset Download，解压后将 `OfficeHomeDataset_10072016/` 重命名为 `office_home/`，其中 `Real World/` 重命名为 `Real/`。 |
| DomainNet | 345 | 在 [官方页面](https://ai.bu.edu/M3SDA/) 的 cleaned version 区域下载六个域的 ZIP，全部解压到 `domain_net/`。使用类别目录版的 `clipart.zip` 和 `painting.zip`，不要使用 VisDA challenge 的隐藏标签目录版。 |



### 目录组织

修改 `data/dataset.py` 顶部的四个常量：

```python
PACS_PATH = "/your/data/PACS"
VLCS_PATH = "/your/data/VLCS"
OFFICEHOME_PATH = "/your/data/office_home"
DOMAINNET_PATH = "/your/data/domain_net"
```


## Training

采用留一域评估：每次留出一个目标域，其余域作为源域。Stage 1 使用源域的 80% 训练、20% 验证，通过 Auto-LR 选择学习率计划；Stage 2 从预训练权重重新初始化，在全部源域数据上回放该计划，最后测试目标域。

下面是一阶段和二阶段的参考命令：

```bash
set -e
export CUDA_VISIBLE_DEVICES=0
SEED=0
WEIGHTS="$PWD/model_checkpoints2/dinov2_vitb14_pretrain.pth"

run_lodo() {
  local dataset="$1" target="$2"
  shift 2
  local -a sources=("$@")
  local out="outputs/${dataset}/${target}/seed_${SEED}"
  mkdir -p "$out/s1" "$out/s2"

  # Stage 1: 仅在源域上训练和选择学习率计划。
  python main_erm.py \
    --arch dinov2_vitb14 --dataset "$dataset" \
    --training_data "${sources[@]}" \
    --seed "$SEED" --split-seed "$SEED" --workers 8 \
    --dinov2-weights "$WEIGHTS" \
    --batch-size 32 --steps 20000 --train-val-split 0.8 \
    --vit-feature-mode cls --vit-optimizer adam \
    --vit-warmup --vit-warmup-steps 500 --vit-warmup-lr 5e-5 \
    --vit-attention-tuning --lr 5e-5 --weight-decay 0 \
    --vit-auto-lr --vit-auto-lr-monitor loss \
    --vit-val-interval 300 --vit-val-batch-size 64 \
    --sma --sma-start-iter 100 \
    --dvca --dvca-hidden-dim 256 --dvca-projection-dim 128 \
    --dvca-pooling attention --dvca-encoder-layers 1 \
    --dvca-temperature 0.1 --dvca-weight 0.1 \
    --dpba --dpba-hidden-dim 256 --dpba-prior empirical \
    --dpba-strength 1 --dpba-seed "$SEED" --dpba-build-batch-size 64 \
    --cifa --cifa-dictionary-mode kmeans_sample --cifa-num-clusters 24 \
    --cifa-hidden-dim 256 --cifa-num-heads 8 --cifa-strength 1 \
    --cifa-seed "$SEED" --cifa-build-batch-size 64 \
    --save_name stage1 --save-dir "$out/s1"

  # Stage 2: 继承计划中的模型、模块和优化器配置，在全部源域重训。
  python main_erm.py \
    --vit-replay-plan "$out/s1/lr_plan_stage1.json" \
    --validation_data "$target" \
    --dinov2-weights "$WEIGHTS" --seed "$SEED" --workers 8 \
    --dpba-build-batch-size 64 --cifa-build-batch-size 64 \
    --save_name stage2 --save-dir "$out/s2"
}

```
