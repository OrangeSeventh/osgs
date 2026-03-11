from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF


DEFAULT_SCENES = ["fern", "flower", "fortress", "horns", "leaves", "orchids", "room", "trex"]


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image[:, :, ::-1]


def resize_image(image: np.ndarray, size: tuple[int, int], interp: str) -> np.ndarray:
    if not interp.startswith("cv2_"):
        raise ValueError(f"Unsupported interpolation: {interp}")
    cv2_interp = getattr(cv2, "INTER_" + interp[len("cv2_"):].upper())
    h, w = image.shape[:2]
    if cv2_interp == cv2.INTER_AREA and (w < size[0] or h < size[1]):
        cv2_interp = cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=cv2_interp)


def preprocess(image: np.ndarray, resize_max: int | None = None, dfactor: int = 8) -> tuple[torch.Tensor, np.ndarray]:
    image = image.astype(np.float32, copy=False)
    size = image.shape[:2][::-1]
    scale = np.array([1.0, 1.0])

    if resize_max:
        scale = resize_max / max(size)
        if scale < 1.0:
            size_new = tuple(int(round(x * scale)) for x in size)
            image = resize_image(image, size_new, "cv2_area")
            scale = np.array(size) / np.array(size_new)

    image = image.transpose((2, 0, 1))
    image = torch.from_numpy(image / 255.0).float()

    size_new = tuple(int(x // dfactor * dfactor) for x in image.shape[-2:])
    image = TF.resize(image, size=size_new)
    scale = np.array(size) / np.array(size_new)[::-1]
    return image, scale


def prepare_dkm_import(gim_root: Path | None) -> None:
    if gim_root is not None:
        sys.path.insert(0, str(gim_root))


def load_model(weights_path: Path, device: str, gim_root: Path | None):
    prepare_dkm_import(gim_root)
    try:
        from networks.dkm.models.model_zoo.DKMv3 import DKMv3
    except ImportError as exc:
        try:
            from dkm.models.model_zoo.DKMv3 import DKMv3
        except ImportError as inner_exc:
            raise RuntimeError(
                "无法导入 DKMv3。请确认 --gim-root 指向 clone 下来的 GIM 仓库根目录，"
                "并且该目录下包含 networks/dkm 或 dkm 包。"
            ) from inner_exc

    model = DKMv3(weights=None, h=672, w=896)
    state_dict = torch.load(weights_path, map_location="cpu")
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    for key in list(state_dict.keys()):
        if key.startswith("model."):
            state_dict[key.replace("model.", "", 1)] = state_dict.pop(key)
        if key.startswith("encoder.net.fc"):
            state_dict.pop(key, None)

    model.load_state_dict(state_dict)
    return model.eval().to(device)


def select_sparse_train_filenames(image_dir: Path, hold: int, n_sparse: int) -> list[str]:
    filenames = sorted(fn.name for fn in image_dir.iterdir() if fn.is_file())
    train_filenames = [name for idx, name in enumerate(filenames) if idx % hold != 0]
    if not train_filenames:
        raise RuntimeError(f"{image_dir} 没有可用训练图像")

    n_sparse = max(1, min(n_sparse, len(train_filenames)))
    idx_train = [round(i) for i in np.linspace(0, len(train_filenames) - 1, n_sparse)]
    return [name for idx, name in enumerate(train_filenames) if idx in idx_train]


def compute_pair_matches(model, image0: torch.Tensor, image1: torch.Tensor, max_matches: int) -> tuple[np.ndarray, np.ndarray] | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dense_matches, dense_certainty = model.match(image0, image1)
        sparse_matches, _ = model.sample(dense_matches, dense_certainty, max_matches)

    if sparse_matches.shape[0] < 8:
        return None

    height0, width0 = image0.shape[-2:]
    height1, width1 = image1.shape[-2:]

    kpts0 = sparse_matches[:, :2]
    kpts0 = torch.stack((width0 * (kpts0[:, 0] + 1) / 2, height0 * (kpts0[:, 1] + 1) / 2), dim=-1)
    kpts1 = sparse_matches[:, 2:]
    kpts1 = torch.stack((width1 * (kpts1[:, 0] + 1) / 2, height1 * (kpts1[:, 1] + 1) / 2), dim=-1)

    _, mask = cv2.findFundamentalMat(
        kpts0.cpu().numpy(),
        kpts1.cpu().numpy(),
        cv2.USAC_MAGSAC,
        ransacReprojThreshold=1.0,
        confidence=0.999999,
        maxIters=10000,
    )
    if mask is None:
        return None

    mask = mask.ravel() > 0
    if mask.sum() < 8:
        return None

    match01 = ((sparse_matches[:, :2] + 1) / 2)[mask].cpu().numpy()
    match10 = ((sparse_matches[:, 2:] + 1) / 2)[mask].cpu().numpy()
    return match01, match10


def generate_scene_match_prior(
    model,
    scene_dir: Path,
    n_sparse: int,
    hold: int,
    max_matches: int,
    resize_max: int | None,
    device: str,
    overwrite: bool,
) -> Path:
    image_dir = scene_dir / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing images directory: {image_dir}")

    output_path = scene_dir / f"match_data_n{n_sparse}.npy"
    if output_path.exists() and not overwrite:
        print(f"[skip] {scene_dir.name} n={n_sparse} -> {output_path.name} 已存在")
        return output_path

    filenames = select_sparse_train_filenames(image_dir, hold=hold, n_sparse=n_sparse)
    print(f"[scene] {scene_dir.name} n={n_sparse} selected={filenames}")

    match_data: dict[str, dict[str, np.ndarray]] = {}
    preprocessed: dict[str, torch.Tensor] = {}
    for filename in filenames:
        image, _ = preprocess(read_image(image_dir / filename), resize_max=resize_max)
        preprocessed[filename] = image.to(device)[None]

    for i in range(len(filenames) - 1):
        img_name0 = Path(filenames[i]).stem
        match_data.setdefault(img_name0, {})
        image0 = preprocessed[filenames[i]]

        for j in range(i + 1, len(filenames)):
            img_name1 = Path(filenames[j]).stem
            match_data.setdefault(img_name1, {})
            image1 = preprocessed[filenames[j]]

            pair_matches = compute_pair_matches(model, image0, image1, max_matches=max_matches)
            if pair_matches is None:
                print(f"[warn] {scene_dir.name} {img_name0}<->{img_name1} 有效匹配不足，已跳过")
                continue

            match01, match10 = pair_matches
            match_data[img_name0][img_name1] = match01
            match_data[img_name1][img_name0] = match10
            print(f"[pair] {scene_dir.name} {img_name0}<->{img_name1} matches={match01.shape[0]}")

    np.save(output_path, match_data)
    print(f"[done] wrote {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LLFF match priors for SCGaussian")
    parser.add_argument("--llff-root", required=True, help="Path to nerf_llff_data root")
    parser.add_argument("--scenes", nargs="*", default=DEFAULT_SCENES, help="Scenes to process")
    parser.add_argument("--n-sparse", nargs="+", type=int, required=True, help="Sparse-view counts, e.g. 3 6 9")
    parser.add_argument("--hold", type=int, default=8, help="LLFF hold-out interval")
    parser.add_argument("--max-matches", type=int, default=2000, help="Number of sampled sparse matches per image pair")
    parser.add_argument("--resize-max", type=int, default=None, help="Optional max image size before matching")
    parser.add_argument("--weights", required=True, help="Path to gim_dkm_100h.ckpt")
    parser.add_argument("--gim-root", default=None, help="Path to the cloned GIM repository root")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    llff_root = Path(args.llff_root)
    gim_root = Path(args.gim_root).resolve() if args.gim_root else None
    weights_path = Path(args.weights).resolve()

    if not llff_root.exists():
        raise FileNotFoundError(f"LLFF root not found: {llff_root}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = load_model(weights_path=weights_path, device=args.device, gim_root=gim_root)
    print(f"[model] device={args.device} weights={weights_path}")

    for scene in args.scenes:
        scene_dir = llff_root / scene
        if not scene_dir.exists():
            print(f"[skip] scene not found: {scene_dir}")
            continue
        for n_sparse in args.n_sparse:
            generate_scene_match_prior(
                model=model,
                scene_dir=scene_dir,
                n_sparse=n_sparse,
                hold=args.hold,
                max_matches=args.max_matches,
                resize_max=args.resize_max,
                device=args.device,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
