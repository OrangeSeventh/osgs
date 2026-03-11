# 方案 A 复现环境

这个目录是基于 `repo/sxproj/ours` 同步出来的保守复现工作区，目标是：

- 使用 `uv` 管理环境
- 使用 `Python 3.10`
- 尽量少改动原始训练代码
- 优先把师兄版本在当前机器上跑通

## 当前技术选择

- Python: `3.10.x`
- PyTorch: `2.1.2 + cu121`
- torchvision: `0.16.2`
- CUDA toolkit for extension build: 优先使用本机 `12.x`
- 自定义 CUDA 扩展:
  - `submodules/simple-knn`
  - `submodules/diff-gaussian-rasterization`

之所以没有直接照搬 `python=3.7 + torch=1.12`，是因为当前机器是 RTX 4090 D，老版本组合在 Ada 架构上更容易出现 wheel、CUDA 能力和扩展编译兼容问题。

如果机器同时装了 CUDA 13.x 和 12.x，编译扩展时不要默认走 13.x。当前脚本会自动优先选择 `/usr/local/cuda-12*`。

## 初始化环境

在本目录执行：

```bash
bash scripts/setup_uv_env.sh
```

如果后面手动执行过 `uv sync`，需要重新安装本地 CUDA 扩展：

```bash
bash scripts/install_extensions.sh
```

环境创建完成后，可先验证：

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda); import diff_gaussian_rasterization, simple_knn._C"
```

## 运行训练

示例：

```bash
uv run python train.py \
  -s /path/to/llff_scene \
  -m ./output/scene_name \
  --mvs_config ./mvs_modules/configs/config_mvsformer.json \
  --n_sparse 3 \
  -r 8 --eval
```

也可以用参数化脚本：

```bash
bash scripts/llff_repro.sh /path/to/nerf_llff_data trex ./output 3 8
```

批量跑 LLFF benchmark：

```bash
bash scripts/llff_batch.sh /home/xy3/proj/cjf-bs/nerf_llff_data /home/xy3/proj/cjf-bs/output/llff_batch
```

如果希望同时打印到终端并写入日志文件：

```bash
bash scripts/run_llff_benchmark_logged.sh /home/xy3/proj/cjf-bs/nerf_llff_data /home/xy3/proj/cjf-bs/output/llff_batch
```

批跑过程中会持续刷新：

```bash
/home/xy3/proj/cjf-bs/output/llff_batch/LLFF_BENCHMARK.md
```

## 生成 3/6/9 视角匹配先验

官方提供的 `match_data.npy` 只覆盖特定视角组合。要严格做 `3/6/9` 实验，需要分别生成：

- `match_data_n3.npy`
- `match_data_n6.npy`
- `match_data_n9.npy`

脚本：

```bash
uv run python scripts/generate_llff_match_priors.py \
  --llff-root /home/xy3/proj/cjf-bs/nerf_llff_data \
  --scenes fern flower fortress horns leaves orchids room trex \
  --n-sparse 3 6 9 \
  --gim-root /path/to/gim \
  --weights /path/to/gim_dkm_100h.ckpt
```

训练时会优先读取 `match_data_n{n_sparse}.npy`，如果不存在，再回退到旧的 `match_data.npy`。

## 已做的最小兼容补丁

- `utils/camera_utils.py`
  - 改为优先读取 `args.mvs_config`
  - 避免对相机内参 `K` 原地修改，减少重复加载时的缩放污染
