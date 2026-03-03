# Vision Classification Lab（Python + PyTorch）

这个项目用于快速跑通深度学习图像分类流程，支持：
- 数据集：`CIFAR-10`、`Flowers102`
- 数据增强：`basic`、`strong`
- 模型对比：`smallcnn`、`resnet18`、`mobilenet_v3_small`
- 简单调参：学习率、权重衰减网格搜索

## 1. 安装

```bash
cd /Users/vig/vision-classification-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 快速验证（不下载真实数据）

```bash
python3 train.py --dry-run --epochs 1 --models smallcnn --max-train-samples 256 --max-val-samples 64 --tensorboard
```

## 3. CIFAR-10 训练 + 调参 + 模型对比

```bash
python3 train.py \
  --dataset cifar10 \
  --epochs 5 \
  --models smallcnn,resnet18,mobilenet_v3_small \
  --lr-candidates 1e-3,3e-4 \
  --wd-candidates 0,1e-4 \
  --augment-level strong \
  --batch-size 128
```

## 4. Flowers102 训练

```bash
python3 train.py \
  --dataset flowers102 \
  --epochs 8 \
  --models resnet18,mobilenet_v3_small \
  --lr-candidates 3e-4,1e-4 \
  --wd-candidates 1e-4 \
  --augment-level strong \
  --image-size 224 \
  --batch-size 64
```

## 5. 输出结果

训练输出目录默认是 `./runs`：
- `runs/leaderboard.csv`：所有实验按验证集准确率排序
- `runs/best_run.json`：当前最佳实验摘要
- `runs/<run_name>/best.pt`：最佳权重
- `runs/<run_name>/history.json`：每个 epoch 的损失和准确率
- `runs/tb/<run_name>/`：TensorBoard 事件文件（启用 `--tensorboard` 时）

## 6. TensorBoard 可视化

训练时开启：

```bash
python3 train.py --dataset cifar10 --models smallcnn,resnet18 --epochs 5 --tensorboard
```

启动可视化：

```bash
tensorboard --logdir /Users/vig/vision-classification-lab/runs/tb --port 6006
```

浏览器打开：`http://localhost:6006`

## 7. 常用参数

- `--dataset`: `cifar10` 或 `flowers102`
- `--models`: 逗号分隔模型名
- `--lr-candidates`: 学习率候选（逗号分隔）
- `--wd-candidates`: 权重衰减候选（逗号分隔）
- `--augment-level`: `basic` 或 `strong`
- `--max-train-samples` / `--max-val-samples`: 快速小样本调试
- `--device`: `auto` / `cpu` / `cuda` / `mps`
- `--tensorboard`: 开启 TensorBoard 指标记录
- `--tb-dir`: 自定义 TensorBoard 日志目录（默认 `runs/tb`）
- `--dry-run`: 使用 `FakeData` 做流程连通性测试
