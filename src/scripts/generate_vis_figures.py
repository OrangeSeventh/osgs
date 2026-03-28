#!/usr/bin/env python3
"""
生成论文第四章可视化对比图。

图1（消融对比）：对 room 和 fortress 场景，展示
  列：GT | SCG baseline | + 不透明度衰减 | 完整方法
  （2行×4列）

图2（困难场景分析）：对 fortress（成功场景）和 leaves（困难场景），展示
  列：GT | 渲染结果 | 深度图 | 误差图
  （2行×4列）
"""

import os
from PIL import Image, ImageDraw, ImageFont

BASE = "output/ablation_5k6k_modules"
OUT = "sysu-thesis/image/chap04/experiment"
os.makedirs(OUT, exist_ok=True)

CONFIGS = {
    "scg": "SCG 基线",
    "only_opacity_decay": "+ 不透明度衰减",
    "full_all": "完整方法",
}

# 选取帧编号：每个场景挑视觉效果好的中间帧
FRAME = {
    "room": "00003",
    "fortress": "00002",
    "leaves": "00001",
}

GAP = 4          # 图片间距（像素）
LABEL_H = 28     # 顶部标签高度
FONT_SIZE = 16


def load_img(path):
    return Image.open(path).convert("RGB")


def try_font(size):
    """尝试加载系统字体，退回默认字体"""
    for name in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]:
        if os.path.exists(name):
            try:
                return ImageFont.truetype(name, size)
            except Exception:
                pass
    return ImageFont.load_default()


def add_label(img, text, font):
    """在图片顶部添加半透明标签"""
    w, h = img.size
    out = Image.new("RGB", (w, h + LABEL_H), (255, 255, 255))
    out.paste(img, (0, LABEL_H))
    draw = ImageDraw.Draw(out)
    # 测量文字宽度
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
    except AttributeError:
        tw = len(text) * 8
    x = (w - tw) // 2
    draw.rectangle([0, 0, w, LABEL_H], fill=(50, 50, 50))
    draw.text((x, 4), text, fill=(255, 255, 255), font=font)
    return out


def hstack(imgs, gap=GAP):
    """水平拼接图片列表（等高）"""
    h = imgs[0].height
    total_w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (total_w, h), (200, 200, 200))
    x = 0
    for im in imgs:
        out.paste(im, (x, 0))
        x += im.width + gap
    return out


def vstack(imgs, gap=GAP):
    """垂直拼接图片列表（等宽）"""
    w = imgs[0].width
    total_h = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (w, total_h), (200, 200, 200))
    y = 0
    for im in imgs:
        out.paste(im, (0, y))
        y += im.height + gap
    return out


font = try_font(FONT_SIZE)

# ─────────────────────────────────────────────────
# 图1：消融对比图（room + fortress）
# 列：GT | SCG | +OD | Full
# ─────────────────────────────────────────────────
col_labels = ["Ground Truth", "SCG Baseline", "+ Opacity Decay", "Full Method"]
configs_order = ["scg", "only_opacity_decay", "full_all"]

rows = []
for scene in ["room", "fortress"]:
    frame = FRAME[scene]
    gt_path = f"{BASE}/scg/{scene}_n3_r8_eval/test/ours_6000/gt/{frame}.png"
    gt_img = add_label(load_img(gt_path), col_labels[0], font)
    cols = [gt_img]
    for i, cfg in enumerate(configs_order):
        path = f"{BASE}/{cfg}/{scene}_n3_r8_eval/test/ours_6000/renders/{frame}.png"
        img = add_label(load_img(path), col_labels[i + 1], font)
        cols.append(img)
    rows.append(hstack(cols))

fig1 = vstack(rows)
out_path = f"{OUT}/llff_ablation_compare.png"
fig1.save(out_path)
print(f"保存: {out_path}  size={fig1.size}")

# ─────────────────────────────────────────────────
# 图2：成功/困难场景质量分析（fortress + leaves）
# 列：GT | 渲染结果 | 深度图 | 误差图
# fortress 用 full_all（9个config里最好），leaves 用 full_all 3视角
# ─────────────────────────────────────────────────
col_labels2 = ["Ground Truth", "Rendered", "Depth", "Error Map"]

rows2 = []
for scene in ["fortress", "leaves"]:
    frame = FRAME[scene]
    cfg = "full_all"
    base_dir = f"{BASE}/{cfg}/{scene}_n3_r8_eval/test/ours_6000"
    gt_img   = add_label(load_img(f"{base_dir}/gt/{frame}.png"),        col_labels2[0], font)
    rend_img = add_label(load_img(f"{base_dir}/renders/{frame}.png"),   col_labels2[1], font)
    dep_path  = f"{base_dir}/depth/{frame}.png"
    err_path  = f"{base_dir}/error_map/{frame}.png"
    dep_img  = add_label(load_img(dep_path),  col_labels2[2], font)
    err_img  = add_label(load_img(err_path),  col_labels2[3], font)
    rows2.append(hstack([gt_img, rend_img, dep_img, err_img]))

fig2 = vstack(rows2)
out_path2 = f"{OUT}/llff_quality_analysis.png"
fig2.save(out_path2)
print(f"保存: {out_path2}  size={fig2.size}")
