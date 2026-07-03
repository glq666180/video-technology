from __future__ import annotations

import argparse
from pathlib import Path

from road_damage_utils import ensure_dir, risk_level


PRIORITY_ORDER = {
    "urgent_repair": 0,
    "high_priority": 1,
    "medium_priority": 2,
    "low_priority": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create repair-priority CSV and charts from image_results.csv.")
    parser.add_argument("--input", type=Path, default=Path("outputs/csv/image_results.csv"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/csv/repair_priority.csv"))
    parser.add_argument("--charts-dir", type=Path, default=Path("outputs/charts"))
    parser.add_argument("--top-k", type=int, default=10)
    return parser.parse_args()


def build_priority_table(df: pd.DataFrame) -> pd.DataFrame:
    import pandas as pd

    rows = []
    for source, group in df.groupby("source"):
        risks = group["risk_score"].astype(float).sort_values(ascending=False).tolist()
        top3 = risks[:3]
        max_risk = max(risks)
        avg_risk = sum(risks) / len(risks)
        image_score = max_risk * 0.6 + (sum(top3) / len(top3)) * 0.4
        _, priority = risk_level(image_score)
        main_idx = group["risk_score"].astype(float).idxmax()
        rows.append(
            {
                "image_name": source,
                "damage_count": int(len(group)),
                "max_risk": round(max_risk, 4),
                "avg_risk": round(avg_risk, 4),
                "image_score": round(image_score, 4),
                "priority": priority,
                "main_damage": group.loc[main_idx, "class_code"],
            }
        )
    priority_df = pd.DataFrame(rows)
    if priority_df.empty:
        return priority_df
    priority_df["_priority_order"] = priority_df["priority"].map(PRIORITY_ORDER)
    priority_df = priority_df.sort_values(["_priority_order", "image_score"], ascending=[True, False])
    return priority_df.drop(columns=["_priority_order"])


def save_bar(series: pd.Series, title: str, ylabel: str, path: Path, color: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    series.plot(kind="bar", ax=ax, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_hist(series: pd.Series, title: str, xlabel: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(series.astype(float), bins=20, color="#70AD47", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def create_charts(df: pd.DataFrame, priority_df: pd.DataFrame, charts_dir: Path, top_k: int) -> None:
    ensure_dir(charts_dir)
    if df.empty:
        return
    save_bar(df["class_code"].value_counts().sort_index(), "Damage Class Count", "Detections", charts_dir / "class_count.png", "#4472C4")
    priority_counts = df["priority"].value_counts().reindex(list(PRIORITY_ORDER), fill_value=0)
    save_bar(priority_counts, "Detection Priority Distribution", "Detections", charts_dir / "priority_distribution.png", "#ED7D31")
    save_hist(df["confidence"], "Confidence Distribution", "Confidence", charts_dir / "confidence_distribution.png")
    if not priority_df.empty:
        top = priority_df.head(top_k).set_index("image_name")["image_score"].sort_values()
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 6))
        top.plot(kind="barh", ax=ax, color="#A5A5A5")
        ax.set_title(f"Top {min(top_k, len(priority_df))} Risk Images")
        ax.set_xlabel("Image Score")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(charts_dir / "top_risk_images.png", dpi=160)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Detection CSV not found: {args.input}")
    import pandas as pd

    df = pd.read_csv(args.input)
    required = {"source", "class_code", "confidence", "risk_score", "priority"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {args.input}: {sorted(missing)}")
    priority_df = build_priority_table(df)
    ensure_dir(args.out_csv.parent)
    priority_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    create_charts(df, priority_df, args.charts_dir, top_k=args.top_k)
    print(f"Repair priority CSV: {args.out_csv}")
    print(f"Charts directory: {args.charts_dir}")
    print(f"Images ranked: {len(priority_df)}")


if __name__ == "__main__":
    main()
