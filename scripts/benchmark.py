"""Render the README chart from the installed command's comparison handler."""

import argparse
from pathlib import Path
from statistics import mean

from rid_fusion.desktop_api import build_parser, comparison

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "comparison.svg"
METHODS = {
    "best_single_source": ("Best single source", "#62758c"),
    "simple_average": ("Simple average", "#4175bd"),
    "covariance_weighted": ("Inverse variance", "#007968"),
}


def render() -> str:
    """Average per-run horizontal RMSE over ten equally weighted seeds."""
    parser = build_parser()
    runs = []
    for seed in range(42, 52):
        args = parser.parse_args(
            [
                "compare",
                "--duration",
                "30",
                "--seed",
                str(seed),
                "--protocols",
                "wifi_ble_nr",
            ]
        )
        scores = comparison(args)["comparison"]
        if any(not score["sample_count"] for score in scores.values()):
            raise ValueError(f"Missing ground truth for seed {seed}")
        runs.append(scores)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 254" role="img" aria-labelledby="title">',
        '<title id="title">Mean horizontal RMSE in metres, lower is better</title>',
        '<rect width="760" height="254" rx="12" fill="#f4f7fb"/>',
        '<g font-family="Arial, sans-serif" font-size="17" fill="#142f46">',
        '<text x="24" y="36" font-size="22" font-weight="bold">Horizontal RMSE · lower is better</text>',
        '<text x="24" y="63" fill="#455e75">Wi-Fi + BLE + NR  /  10 simulated runs  /  30 s each  /  seeds 42–51</text>',
    ]
    scores = {
        key: mean(run[key]["horizontal_rmse_m"] for run in runs) for key in METHODS
    }
    for i, (key, (label, color)) in enumerate(METHODS.items()):
        value = scores[key]
        width = 410 * value / max(scores.values())
        y = 105 + 53 * i
        svg.extend(
            [
                f'<text x="24" y="{y + 6}">{label}</text>',
                f'<rect x="204" y="{y - 15}" width="{width:.2f}" height="30" rx="4" fill="{color}"/>',
                f'<text x="{220 + width:.2f}" y="{y + 6}" font-weight="bold">{value:.3f} m</text>',
            ]
        )
        print(f"{label}: {value:.3f} m")
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Fail if the committed chart is stale"
    )
    chart = render()
    if cli.parse_args().check:
        if OUTPUT.read_text(encoding="utf-8") != chart:
            raise SystemExit(
                "Chart changed. Run python scripts/benchmark.py and review the results."
            )
    else:
        OUTPUT.write_text(chart, encoding="utf-8")
