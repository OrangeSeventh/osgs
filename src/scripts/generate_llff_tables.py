from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


SCENES = ["fern", "flower", "fortress", "horns", "leaves", "orchids", "room", "trex"]
METRICS = ["PSNR", "SSIM", "LPIPS", "AVG"]
PAPER_BASELINES = [
    {
        "method": "Mip-NeRF [1]",
        "approach": "NeRF-based",
        "llff": {"PSNR": "14.62", "SSIM": "0.351", "LPIPS": "0.495", "AVG": "0.246"},
        "ibrnet": {"PSNR": "15.83", "SSIM": "0.406", "LPIPS": "0.488", "AVG": "0.223"},
    },
    {
        "method": "RegNeRF [32]",
        "approach": "NeRF-based",
        "llff": {"PSNR": "19.08", "SSIM": "0.587", "LPIPS": "0.336", "AVG": "0.149"},
        "ibrnet": {"PSNR": "19.05", "SSIM": "0.542", "LPIPS": "0.377", "AVG": "0.152"},
    },
    {
        "method": "FreeNeRF [58]",
        "approach": "NeRF-based",
        "llff": {"PSNR": "19.63", "SSIM": "0.612", "LPIPS": "0.308", "AVG": "0.134"},
        "ibrnet": {"PSNR": "19.76", "SSIM": "0.588", "LPIPS": "0.333", "AVG": "0.135"},
    },
    {
        "method": "SparseNeRF [51]",
        "approach": "NeRF-based",
        "llff": {"PSNR": "19.86", "SSIM": "0.624", "LPIPS": "0.328", "AVG": "0.127"},
        "ibrnet": {"PSNR": "19.90", "SSIM": "0.593", "LPIPS": "0.364", "AVG": "0.137"},
    },
    {
        "method": "3DGS [19]",
        "approach": "3DGS-based",
        "llff": {"PSNR": "16.46", "SSIM": "0.440", "LPIPS": "0.401", "AVG": "0.192"},
        "ibrnet": {"PSNR": "17.79", "SSIM": "0.538", "LPIPS": "0.377", "AVG": "0.166"},
    },
    {
        "method": "FSGS [65]",
        "approach": "3DGS-based",
        "llff": {"PSNR": "20.43", "SSIM": "0.682", "LPIPS": "0.248", "AVG": "-"},
        "ibrnet": {"PSNR": "19.84", "SSIM": "0.648", "LPIPS": "0.306", "AVG": "0.130"},
    },
    {
        "method": "DNGaussian [23]",
        "approach": "3DGS-based",
        "llff": {"PSNR": "19.12", "SSIM": "0.591", "LPIPS": "0.294", "AVG": "0.132"},
        "ibrnet": {"PSNR": "19.01", "SSIM": "0.616", "LPIPS": "0.374", "AVG": "0.151"},
    },
    {
        "method": "SCGaussian (Ours)",
        "approach": "3DGS-based",
        "llff": {"PSNR": "20.77", "SSIM": "0.705", "LPIPS": "0.218", "AVG": "0.105"},
        "ibrnet": {"PSNR": "21.59", "SSIM": "0.731", "LPIPS": "0.233", "AVG": "0.097"},
    },
]


def parse_cfg_args(cfg_path: Path) -> dict:
    text = cfg_path.read_text().strip()
    if not text.startswith("Namespace(") or not text.endswith(")"):
        return {}
    inner = text[len("Namespace("):-1]
    namespace = {}
    for item in re.split(r",\s*(?=[A-Za-z_]\w*=)", inner):
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        try:
            namespace[key] = ast.literal_eval(value)
        except Exception:
            namespace[key] = value
    return namespace


def collect_runs(output_root: Path) -> list[dict]:
    runs = []
    for result_path in sorted(output_root.glob("*/results.json")):
        model_dir = result_path.parent
        cfg_path = model_dir / "cfg_args"
        if not cfg_path.exists():
            continue

        cfg = parse_cfg_args(cfg_path)
        scene = cfg.get("source_path", "").rstrip("/").split("/")[-1]
        if scene not in SCENES:
            match = re.match(r"(?P<scene>[a-z]+)_n(?P<n>\d+)_r(?P<r>\d+)_eval", model_dir.name)
            if not match:
                continue
            scene = match.group("scene")

        resolution = int(cfg.get("resolution", re.search(r"_r(\d+)_", model_dir.name).group(1)))
        n_sparse_match = re.search(r"_n(\d+)_", model_dir.name)
        n_sparse = int(cfg.get("n_sparse", n_sparse_match.group(1) if n_sparse_match else 3))

        metrics = json.loads(result_path.read_text())
        if not metrics:
            continue
        method_metrics = next(iter(metrics.values()))
        runs.append(
            {
                "scene": scene,
                "resolution": resolution,
                "n_sparse": n_sparse,
                "model_dir": model_dir,
                "metrics": {k: float(method_metrics[k]) for k in METRICS if k in method_metrics},
            }
        )
    return runs


def format_metric(metric: str, value: float | None) -> str:
    if value is None:
        return "-"
    if metric == "PSNR":
        return f"{value:.2f}"
    return f"{value:.3f}"


def is_best(metric: str, value: float | None, summaries: list[dict]) -> bool:
    if value is None:
        return False
    values = [item[metric] for item in summaries if item[metric] is not None]
    if not values:
        return False
    if metric in {"PSNR", "SSIM"}:
        return value == max(values)
    return value == min(values)


def format_summary_metric(metric: str, value: float | None, summaries: list[dict]) -> str:
    text = format_metric(metric, value)
    if is_best(metric, value, summaries):
        return f"**{text}**"
    return text


def summarize(runs: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, int], list[dict]] = {}
    for run in runs:
        grouped.setdefault((run["n_sparse"], run["resolution"]), []).append(run)

    summaries = []
    for key, items in sorted(grouped.items()):
        completed_scenes = {item["scene"] for item in items}
        entry = {
            "n_sparse": key[0],
            "resolution": key[1],
            "completed": len(completed_scenes),
            "runs": sorted(items, key=lambda item: SCENES.index(item["scene"])),
        }
        for metric in METRICS:
            values = [item["metrics"].get(metric) for item in items if metric in item["metrics"]]
            entry[metric] = sum(values) / len(values) if values else None
        summaries.append(entry)
    return summaries


def render_markdown(summaries: list[dict]) -> str:
    lines = [
        "# LLFF Benchmark",
        "",
        "Best results are in bold.",
        "",
        "## Paper Baseline",
        "",
        "以下表格来自 `paper/SCGS/full.md` 中的 SCGaussian 论文 Table 1，已转成 Markdown，便于和当前复现结果直接对比。",
        "",
        "| Method | Approach | LLFF PSNR↑ | LLFF SSIM↑ | LLFF LPIPS↓ | LLFF AVG↓ | IBRNet PSNR↑ | IBRNet SSIM↑ | IBRNet LPIPS↓ | IBRNet AVG↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in PAPER_BASELINES:
        lines.append(
            f"| {row['method']} | {row['approach']} | "
            f"{row['llff']['PSNR']} | {row['llff']['SSIM']} | {row['llff']['LPIPS']} | {row['llff']['AVG']} | "
            f"{row['ibrnet']['PSNR']} | {row['ibrnet']['SSIM']} | {row['ibrnet']['LPIPS']} | {row['ibrnet']['AVG']} |"
        )

    lines.extend(
        [
            "",
            "## Reproduction Vs Paper",
            "",
            "这里只对比 `3 views` 设置，因为论文表中的 LLFF 结果对应 3 个训练视角。",
            "",
            "| Source | Views | Resolution | LLFF PSNR↑ | LLFF SSIM↑ | LLFF LPIPS↓ | LLFF AVG↓ | Completed |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            "| SCGaussian paper | 3 | paper default | 20.77 | 0.705 | 0.218 | 0.105 | 8/8 |",
        ]
    )

    three_view_summaries = [item for item in summaries if item["n_sparse"] == 3]
    for item in three_view_summaries:
        lines.append(
            "| sxproj/ours | "
            f"{item['n_sparse']} | 1/{item['resolution']} | "
            f"{format_metric('PSNR', item['PSNR'])} | "
            f"{format_metric('SSIM', item['SSIM'])} | "
            f"{format_metric('LPIPS', item['LPIPS'])} | "
            f"{format_metric('AVG', item['AVG'])} | "
            f"{item['completed']}/8 |"
        )

    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Method | Views | Resolution | PSNR↑ | SSIM↑ | LPIPS↓ | AVG↓ | Completed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for item in summaries:
        lines.append(
            "| sxproj/ours | "
            f"{item['n_sparse']} | 1/{item['resolution']} | "
            f"{format_summary_metric('PSNR', item['PSNR'], summaries)} | "
            f"{format_summary_metric('SSIM', item['SSIM'], summaries)} | "
            f"{format_summary_metric('LPIPS', item['LPIPS'], summaries)} | "
            f"{format_summary_metric('AVG', item['AVG'], summaries)} | "
            f"{item['completed']}/8 |"
        )

    for item in summaries:
        lines.extend(
            [
                "",
                f"## {item['n_sparse']} Views, 1/{item['resolution']} Resolution",
                "",
                "| Scene | PSNR↑ | SSIM↑ | LPIPS↓ | AVG↓ | Output |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        run_map = {run["scene"]: run for run in item["runs"]}
        for scene in SCENES:
            run = run_map.get(scene)
            if run is None:
                lines.append(f"| {scene} | - | - | - | - | - |")
                continue
            output_path = run["model_dir"].as_posix()
            lines.append(
                f"| {scene} | "
                f"{format_metric('PSNR', run['metrics'].get('PSNR'))} | "
                f"{format_metric('SSIM', run['metrics'].get('SSIM'))} | "
                f"{format_metric('LPIPS', run['metrics'].get('LPIPS'))} | "
                f"{format_metric('AVG', run['metrics'].get('AVG'))} | "
                f"`{output_path}` |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    markdown_path = Path(args.markdown)

    runs = collect_runs(output_root)
    summaries = summarize(runs)
    markdown = render_markdown(summaries)
    markdown_path.write_text(markdown)
    print(f"wrote {markdown_path}")


if __name__ == "__main__":
    main()
