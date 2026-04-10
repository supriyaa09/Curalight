from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def build_rows(images_root: Path) -> pd.DataFrame:
    rows = []
    class_map = {
        "negative": 0,
        "positive": 1,
    }

    for class_name, label in class_map.items():
        class_dir = images_root / class_name
        if not class_dir.exists():
            continue

        for img_path in class_dir.glob("*.png"):
            rel_path = img_path.relative_to(images_root).as_posix()
            rows.append({"image_path": rel_path, "label": label})

    if not rows:
        raise ValueError(f"No PNG files found under {images_root}")

    return pd.DataFrame(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    images_root = project_root / "data" / "raw" / "kaggle_pancreas_seg" / "images"
    split_dir = project_root / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    df = build_rows(images_root)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["label"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=42,
    )

    train_df.to_csv(split_dir / "train.csv", index=False)
    val_df.to_csv(split_dir / "val.csv", index=False)
    test_df.to_csv(split_dir / "test.csv", index=False)

    print(f"Total: {len(df)}")
    print(f"Train: {len(train_df)}")
    print(f"Val: {len(val_df)}")
    print(f"Test: {len(test_df)}")
    print(f"Image root for config: {images_root.as_posix()}")


if __name__ == "__main__":
    main()
