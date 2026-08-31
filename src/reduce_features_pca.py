from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.utils import ensure_dir


def resolve_feature_path(path_value: str, output_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else output_root / path


def sample_rows(arr: np.ndarray, max_rows: int) -> np.ndarray:
    if arr.shape[0] <= max_rows:
        return arr
    idx = np.linspace(0, arr.shape[0] - 1, max_rows, dtype=np.int64)
    return arr[idx]


def iter_sampled_train_arrays(
    df: pd.DataFrame,
    output_root: Path,
    max_frames_per_video: int,
):
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    for _, row in train_df.iterrows():
        arr = np.load(resolve_feature_path(row["feature_path"], output_root))["features"].astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            continue
        yield sample_rows(arr, max_frames_per_video)


def flush_batches(chunks: list[np.ndarray], min_rows: int) -> tuple[np.ndarray | None, list[np.ndarray]]:
    if not chunks:
        return None, chunks
    total = sum(chunk.shape[0] for chunk in chunks)
    if total < min_rows:
        return None, chunks
    batch = np.concatenate(chunks, axis=0)
    return batch, []


def fit_scaler(
    df: pd.DataFrame,
    output_root: Path,
    max_frames_per_video: int,
) -> StandardScaler:
    scaler = StandardScaler()
    for arr in tqdm(
        iter_sampled_train_arrays(df, output_root, max_frames_per_video),
        total=int((df["split"] == "train").sum()),
        desc="Fitting scaler",
    ):
        scaler.partial_fit(arr)
    return scaler


def fit_pca(
    df: pd.DataFrame,
    output_root: Path,
    scaler: StandardScaler,
    n_components: int,
    max_frames_per_video: int,
    batch_size: int,
) -> IncrementalPCA:
    pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    chunks: list[np.ndarray] = []

    for arr in tqdm(
        iter_sampled_train_arrays(df, output_root, max_frames_per_video),
        total=int((df["split"] == "train").sum()),
        desc="Fitting PCA",
    ):
        chunks.append(scaler.transform(arr).astype(np.float32))
        batch, chunks = flush_batches(chunks, max(n_components, batch_size))
        if batch is not None:
            pca.partial_fit(batch)

    if chunks:
        batch = np.concatenate(chunks, axis=0)
        if batch.shape[0] >= n_components:
            pca.partial_fit(batch)

    return pca


def transform_features(
    df: pd.DataFrame,
    output_root: Path,
    feature_dir: Path,
    scaler: StandardScaler,
    pca: IncrementalPCA,
    model_name: str,
) -> pd.DataFrame:
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Transforming features"):
        src_path = resolve_feature_path(row["feature_path"], output_root)
        dst_path = feature_dir / Path(row["feature_path"]).name

        arr = np.load(src_path)["features"].astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            reduced = np.zeros((0, pca.n_components_), dtype=np.float32)
        else:
            reduced = pca.transform(scaler.transform(arr)).astype(np.float32)

        np.savez_compressed(
            dst_path,
            features=reduced,
            label=np.array([int(row["label"])], dtype=np.int64),
        )

        out_row = row.to_dict()
        out_row["feature_path"] = str(dst_path.relative_to(output_root))
        out_row["num_frames"] = int(reduced.shape[0])
        out_row["feature_dim"] = int(reduced.shape[1]) if reduced.ndim == 2 else int(pca.n_components_)
        out_row["model"] = model_name
        rows.append(out_row)

    return pd.DataFrame(rows)


def main(
    feature_index: str,
    output_root: str,
    n_components: int,
    max_fit_frames_per_video: int,
    batch_size: int,
    output_name: str,
) -> None:
    output_root_path = Path(output_root)
    index_path = Path(feature_index)
    df = pd.read_csv(index_path)

    feature_dir = ensure_dir(output_root_path / f"features_{output_name}")
    index_dir = ensure_dir(output_root_path / "indices")
    artifact_dir = ensure_dir(output_root_path / output_name)

    print(f"[INFO] Source index: {index_path}")
    print(f"[INFO] Output feature dir: {feature_dir}")
    print(f"[INFO] PCA components: {n_components}")
    print(f"[INFO] Max fit frames/video: {max_fit_frames_per_video}")

    scaler = fit_scaler(df, output_root_path, max_fit_frames_per_video)
    pca = fit_pca(
        df,
        output_root_path,
        scaler,
        n_components=n_components,
        max_frames_per_video=max_fit_frames_per_video,
        batch_size=batch_size,
    )

    with open(artifact_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(artifact_dir / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)

    reduced_df = transform_features(
        df,
        output_root_path,
        feature_dir,
        scaler,
        pca,
        model_name=f"EfficientNetV2-M+PCA{n_components}",
    )
    out_index = index_dir / f"feature_index_{output_name}.csv"
    reduced_df.to_csv(out_index, index=False)

    explained = float(np.sum(pca.explained_variance_ratio_))
    with open(artifact_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"source_index={index_path}\n")
        f.write(f"n_components={n_components}\n")
        f.write(f"max_fit_frames_per_video={max_fit_frames_per_video}\n")
        f.write(f"explained_variance_ratio_sum={explained:.6f}\n")
        f.write(f"output_index={out_index}\n")

    print(f"[DONE] Saved reduced index: {out_index}")
    print(f"[DONE] Explained variance ratio sum: {explained:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-index", type=str, required=True)
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--n-components", type=int, default=512)
    parser.add_argument("--max-fit-frames-per-video", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--output-name", type=str, default="efficientnet_pca512")
    args = parser.parse_args()

    main(
        feature_index=args.feature_index,
        output_root=args.output_root,
        n_components=args.n_components,
        max_fit_frames_per_video=args.max_fit_frames_per_video,
        batch_size=args.batch_size,
        output_name=args.output_name,
    )
