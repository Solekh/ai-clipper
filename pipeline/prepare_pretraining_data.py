"""Align extracted feature rows with replay labels for pre-training.

Run split.py --val 0.1 --test 0.1 before this script to assign video-level splits.
"""
import numpy as np
import pandas as pd

from config import DATA, FEATURE_DIR, FEATURE_SETS, LABEL_DIR, PIECE_SEC, SPLIT_FILE


OUTPUT_FILE = DATA / "pretraining_dataset.csv"
LABEL_COLUMNS = ["piece", "start_sec", "end_sec", "label"]


def _read_pieces(path, required_columns, description):
    frame = pd.read_csv(path)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{description} file {path} is missing columns: {sorted(missing)}")
    pieces = pd.to_numeric(frame["piece"], errors="raise")
    if pieces.isna().any() or (pieces % 1 != 0).any():
        raise ValueError(f"{description} file {path} has invalid piece indices")
    frame["piece"] = pieces.astype("int64")
    if frame["piece"].duplicated().any():
        raise ValueError(f"{description} file {path} has duplicate piece indices")
    return frame


def prepare():
    feature_files = {path.stem: path for path in FEATURE_DIR.glob("*.csv")}
    label_files = {path.stem: path for path in LABEL_DIR.glob("*.csv")}
    video_ids = sorted(feature_files.keys() & label_files.keys())
    if not video_ids:
        raise RuntimeError("No videos have both feature and label files.")

    split = pd.read_csv(SPLIT_FILE, dtype={"video_id": str})
    if not {"video_id", "split"}.issubset(split.columns):
        raise ValueError(f"{SPLIT_FILE} must contain video_id and split columns")
    if split["video_id"].duplicated().any():
        raise ValueError(f"{SPLIT_FILE} contains duplicate video IDs")
    if not set(split["split"]).issubset({"train", "val", "test"}):
        raise ValueError(f"{SPLIT_FILE} contains an unknown split name")
    if set(split["video_id"]) != set(video_ids):
        raise ValueError("Split manifest video IDs do not match videos with both feature and label files")
    split_by_video = split.set_index("video_id")["split"]

    feature_columns = FEATURE_SETS["B"]
    expected_feature_columns = ["piece", *feature_columns]
    aligned_tables = []
    ignored_rows = 0
    unmatched_ignored_labels = 0
    feature_only_videos = sorted(feature_files.keys() - label_files.keys())
    label_only_videos = sorted(label_files.keys() - feature_files.keys())

    for video_id in video_ids:
        features = _read_pieces(feature_files[video_id], expected_feature_columns, "Feature")
        labels = _read_pieces(label_files[video_id], LABEL_COLUMNS, "Label")
        label_values = pd.to_numeric(labels["label"], errors="raise")
        if label_values.isna().any() or not set(label_values.unique()).issubset({-1, 0, 1}):
            raise ValueError(f"Label file for {video_id} contains values outside -1, 0, and 1")
        labels["label"] = label_values.astype("int64")

        merged = features.merge(labels, on="piece", how="outer", validate="one_to_one", indicator=True)
        feature_only = merged[merged["_merge"] == "left_only"]
        label_only = merged[merged["_merge"] == "right_only"]
        if not feature_only.empty:
            raise ValueError(f"{video_id} has {len(feature_only)} feature pieces without labels")
        if not label_only.empty and (label_only["label"] != -1).any():
            raise ValueError(f"{video_id} has labeled pieces without matching features")
        unmatched_ignored_labels += len(label_only)

        paired = merged[merged["_merge"] == "both"].drop(columns="_merge")
        if not ((paired["start_sec"] == paired["piece"] * PIECE_SEC)
                & (paired["end_sec"] == paired["start_sec"] + PIECE_SEC)).all():
            raise ValueError(f"{video_id} has labels whose time ranges do not match piece indices")

        ignored_rows += int((paired["label"] == -1).sum())
        paired = paired[paired["label"] >= 0].copy()
        numeric_features = paired[feature_columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(numeric_features.to_numpy(dtype=float)).all():
            raise ValueError(f"{video_id} contains missing or non-finite feature values")
        paired[feature_columns] = numeric_features
        paired.insert(0, "video_id", video_id)
        paired.insert(1, "split", split_by_video.loc[video_id])
        aligned_tables.append(paired[
            ["video_id", "split", "piece", "start_sec", "end_sec", "label", *feature_columns]
        ])

    dataset = pd.concat(aligned_tables, ignore_index=True).sort_values(
        ["video_id", "piece"], kind="stable"
    )
    if dataset.empty:
        raise RuntimeError("No non-ignored feature/label rows were available.")
    if dataset[["video_id", "piece"]].duplicated().any():
        raise RuntimeError("Prepared dataset contains duplicate video/piece pairs.")

    temp_file = OUTPUT_FILE.with_suffix(OUTPUT_FILE.suffix + ".tmp")
    dataset.to_csv(temp_file, index=False)
    temp_file.replace(OUTPUT_FILE)

    print(f"Matched videos: {len(video_ids)}")
    print(f"Videos with features but no labels: {len(feature_only_videos)}")
    print(f"Label-only videos excluded: {len(label_only_videos)}")
    print(f"Unmatched ignored label pieces excluded: {unmatched_ignored_labels}")
    print(f"Paired ignored pieces excluded: {ignored_rows}")
    print(f"Prepared rows: {len(dataset)}")
    print(f"Class counts: {dataset['label'].value_counts().sort_index().to_dict()}")
    print(f"Video split counts: {split['split'].value_counts().sort_index().to_dict()}")
    print(f"Prepared rows by split and label:\n{dataset.groupby(['split', 'label']).size().unstack(fill_value=0)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    prepare()
