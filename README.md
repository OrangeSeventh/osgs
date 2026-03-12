https://aistudio.baidu.com/datasetdetail/259774
下载数据集
解压到当前仓库的nerf_llff_data文件夹

https://drive.google.com/file/d/1gk97V4IROnR1Nprq10W9NCFUv2mxXR_-/view
下载权重,解压到models/gim_dkm_100h.ckpt

预处理权重命令:

```bash
cd src

uv run python scripts/generate_llff_match_priors.py \
  --llff-root nerf_llff_data \
  --scenes fern flower fortress horns leaves orchids room trex \
  --n-sparse 3 6 9 \
  --gim-root src/submodules/gim \
  --weights models/gim_dkm_100h.ckpt
```


src 源代码
sysu-thesis 中山大学latex模板