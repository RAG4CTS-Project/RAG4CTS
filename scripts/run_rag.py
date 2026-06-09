import argparse
import gc
import glob
import os
import sys
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

try:
    from tqdm import tqdm
except ImportError:
    print("Error: 'tqdm' module not found. Please run 'pip install tqdm'.")

    def tqdm(iterable, **kwargs):
        return iterable


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

sys.path.insert(0, PROJECT_ROOT)

try:
    from RAG4CTS.rag_pipeline import RAGPipeline
    from RAG4CTS.retriever import Retriever
    from scripts.dataset_configs import BACKBONE_CONFIGS, DATASET_CONFIGS, MODELS_ROOT, RESULTS_ROOT, get_sample_length
except ImportError:
    print("Error: Could not import project modules from the project root.")
    sys.exit(1)


warnings.filterwarnings("ignore")


def normalize_forecast_frame(fc):
    if "0.5" in fc.columns:
        return fc
    if "mean" in fc.columns:
        return fc.rename(columns={"mean": "0.5"})
    if "target" in fc.columns:
        return fc.rename(columns={"target": "0.5"})
    raise ValueError("Forecast output does not contain a supported prediction column.")


class GlobalScaler:
    def __init__(self, features):
        self.features = features
        self.stats = {}
        self.fitted = False

    def fit(self, kb_data_list):
        if not kb_data_list:
            return
        full_df = pd.concat([item["df"] for item in kb_data_list], ignore_index=True)
        for col in self.features:
            if col in full_df.columns:
                mu = full_df[col].mean()
                sigma = full_df[col].std()
                if sigma == 0 or np.isnan(sigma):
                    sigma = 1.0
                self.stats[col] = (mu, sigma)
        self.fitted = True

    def transform(self, df):
        if not self.fitted:
            return df
        df_norm = df.copy()
        for col in self.features:
            if col in df_norm.columns and col in self.stats:
                mu, sigma = self.stats[col]
                df_norm[col] = (df_norm[col] - mu) / sigma
        return df_norm


class LocalCsvLoader:
    def __init__(self, root_dir, feature_cols, sample_length):
        self.root = root_dir
        self.cols = feature_cols
        self.sample_length = sample_length

    def _align_columns(self, df):
        df_cols_map = {c.strip().lower(): c for c in df.columns}
        rename_dict = {}
        for target_col in self.cols:
            target_lower = target_col.strip().lower()
            if target_lower not in df_cols_map:
                return None
            rename_dict[df_cols_map[target_lower]] = target_col
        return df.rename(columns=rename_dict)

    def _finalize_segment(self, sample_id, df):
        aligned_df = self._align_columns(df)
        if aligned_df is None:
            return None, f"column mismatch: expected {self.cols}"

        if "time" in aligned_df.columns:
            aligned_df["time"] = pd.to_datetime(aligned_df["time"])
            aligned_df = aligned_df.sort_values("time").reset_index(drop=True)
        else:
            aligned_df["time"] = pd.date_range(start="2024-01-01", periods=len(aligned_df), freq="s")

        if len(aligned_df) < self.sample_length:
            return None, f"too short: length is {len(aligned_df)}, need {self.sample_length}"

        return {"id": str(sample_id), "df": aligned_df[self.cols + ["time"]].iloc[: self.sample_length].copy()}, None

    def load_segments(self, desc):
        print(f"    Scanning {desc} in {self.root}...")
        loaded = []
        files = sorted(glob.glob(os.path.join(self.root, "*.csv")))
        print(f"    [Debug] Found {len(files)} CSV files in directory.")

        for i, file_path in enumerate(tqdm(files, desc=f"    Loading {desc}", unit="file", leave=False)):
            try:
                df = pd.read_csv(file_path)
                if "sample_id" in df.columns:
                    group_count = 0
                    for sample_id, group_df in df.groupby("sample_id", sort=False):
                        segment, error = self._finalize_segment(sample_id, group_df)
                        if segment is None:
                            if i < 3 and group_count < 3:
                                print(f"\n    [Debug] Group skipped ({sample_id}): {error}")
                        else:
                            loaded.append(segment)
                        group_count += 1
                else:
                    segment, error = self._finalize_segment(os.path.basename(file_path), df)
                    if segment is None:
                        if i < 3:
                            print(f"\n    [Debug] File skipped: {error}")
                        continue
                    loaded.append(segment)
            except Exception as exc:
                if i < 3:
                    print(f"\n    [Debug] File error on {os.path.basename(file_path)}: {exc}")

        print(f"    Loaded valid segments: {len(loaded)}")
        return loaded


def resolve_device(gpu_index):
    if gpu_index >= 0 and torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        device_map = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device_map = "cpu"
        dtype = torch.float32
    return device_map, dtype


class Chronos2Adapter:
    def __init__(self, model_dir, device_map, dtype):
        try:
            from chronos import Chronos2Pipeline
        except ImportError as exc:
            raise ImportError("chronos is not installed. Please install chronos-forecasting.") from exc

        self.model_dir = model_dir
        self.device_map = device_map
        self.dtype = dtype

        try:
            self.pipeline = Chronos2Pipeline.from_pretrained(
                self.model_dir,
                device_map=self.device_map,
                dtype=self.dtype,
            )
        except TypeError:
            self.pipeline = Chronos2Pipeline.from_pretrained(
                self.model_dir,
                device_map=self.device_map,
                torch_dtype=self.dtype,
            )

    def predict_df(self, input_df, future_df=None, **kwargs):
        fc = self.pipeline.predict_df(input_df, future_df=future_df, **kwargs)
        return normalize_forecast_frame(fc)


class TabPFNTSAdapter:
    def __init__(self, mode="local", access_token=None):
        try:
            from tabpfn_time_series import TabPFNTSPipeline, TabPFNMode
        except ImportError as exc:
            raise ImportError(
                "tabpfn-time-series is not installed. Install it before using the tabpfn-ts backbone."
            ) from exc

        self.mode = mode.lower()
        pipeline_mode = TabPFNMode.LOCAL

        if self.mode != "local":
            try:
                from tabpfn_client import set_access_token
            except ImportError as exc:
                raise ImportError(
                    "tabpfn-client is not installed. Install it before using non-local tabpfn-ts mode."
                ) from exc
            token = access_token or os.environ.get("TABPFN_TOKEN") or os.environ.get("TABPFN_API_TOKEN")
            if not token:
                raise ValueError("TabPFN cloud/client mode requires TABPFN_TOKEN or --tabpfn_token.")
            set_access_token(token)
            if hasattr(TabPFNMode, "CLIENT"):
                pipeline_mode = TabPFNMode.CLIENT
            elif hasattr(TabPFNMode, "CLOUD"):
                pipeline_mode = TabPFNMode.CLOUD

        self.pipeline = TabPFNTSPipeline(tabpfn_mode=pipeline_mode)

    def predict_df(self, input_df, future_df=None, **kwargs):
        fc = self.pipeline.predict_df(context_df=input_df, future_df=future_df)
        return normalize_forecast_frame(fc)


def create_model_adapter(args):
    backbone_key = args.backbone
    if backbone_key == "chronos-2":
        device_map, dtype = resolve_device(args.gpu)
        model_dir = BACKBONE_CONFIGS[backbone_key]["model_dir"]
        print(f"Initializing {BACKBONE_CONFIGS[backbone_key]['display_name']}...")
        return Chronos2Adapter(model_dir=model_dir, device_map=device_map, dtype=dtype)
    if backbone_key == "tabpfn-ts":
        print(f"Initializing {BACKBONE_CONFIGS[backbone_key]['display_name']}...")
        return TabPFNTSAdapter(mode=args.tabpfn_mode, access_token=args.tabpfn_token)
    raise ValueError(f"Unsupported backbone: {backbone_key}")


def build_rag_config(dataset_config, max_k):
    return {
        "feature_mapping": {
            "target": dataset_config["target"],
            "covariates": dataset_config["covariates_list"],
        },
        "model_window": deepcopy(dataset_config["model_window"]),
        "rag_settings": {"max_k": max_k},
        "use_hint": True,
    }


def load_dataset_segments(dataset_config):
    sample_length = get_sample_length(dataset_config)
    print("Loading Knowledge Base...")
    kb_loader = LocalCsvLoader(
        dataset_config["kb_root"], dataset_config["all_features"], sample_length
    )
    kb_list = kb_loader.load_segments("KB")
    if not kb_list:
        return [], [], None, None

    print(f"\nComputing mutual information weights for {len(dataset_config['covariates_list'])} physical covariates...")
    var_weights = Retriever.compute_variable_weights(
        kb_list, dataset_config["target"], dataset_config["covariates_list"]
    )
    print(f"    Dynamic weights calculated: {var_weights}\n")

    print("Fitting scaler and normalizing KB...")
    scaler = GlobalScaler(dataset_config["all_features"])
    scaler.fit(kb_list)
    kb_std = [{"df": scaler.transform(item["df"]), "id": item["id"]} for item in kb_list]

    query_loader = LocalCsvLoader(
        dataset_config["query_root"], dataset_config["all_features"], sample_length
    )
    query_cases = query_loader.load_segments("Query")
    return kb_std, query_cases, scaler, var_weights


def get_result_dir(dataset_config, backbone_key):
    return os.path.join(RESULTS_ROOT, backbone_key, dataset_config["results_subdir"])


def run_experiment(dataset_key, args):
    dataset_config = DATASET_CONFIGS[dataset_key]
    print(f"\n{'=' * 70}")
    print(
        f"STARTING {dataset_config['dataset_name'].upper()} RAG RUN: "
        f"{dataset_config['dataset_key']} | backbone={args.backbone} | gpu={args.gpu}"
    )
    print(f"{'=' * 70}\n")

    model_adapter = create_model_adapter(args)

    kb_std, query_cases, scaler, var_weights = load_dataset_segments(dataset_config)
    if not kb_std or not query_cases:
        print("No valid KB or Query samples were loaded.")
        return

    if args.max_queries is not None:
        query_cases = query_cases[: args.max_queries]
    print(f"    Total query samples to run: {len(query_cases)}")
    if not query_cases:
        return

    rag_config = build_rag_config(dataset_config, args.max_k)
    rag = RAGPipeline(
        rag_config,
        model_adapter,
        active_covariates=dataset_config["covariates_list"],
        use_hint=True,
        variable_weights=var_weights,
    )
    rag.retriever = rag.retriever.__class__(rag_config, use_decay=True, variable_weights=var_weights)

    mode_name = dataset_config["default_mode_name"]
    mode_res_dir = get_result_dir(dataset_config, args.backbone)
    os.makedirs(mode_res_dir, exist_ok=True)
    result_file = os.path.join(mode_res_dir, "results.csv")

    print(f"\nRunning mode: [{mode_name}] | covariates: {dataset_config['covariates_list']}")

    results = []
    for item in tqdm(query_cases, desc=f"    Processing {mode_name}", unit="sample"):
        q_std = scaler.transform(item["df"])

        res_base = rag.predict_with_fixed_k(q_std, kb_std, k=0, strategy="unweighted_euclidean")
        res_base["exp_name"] = "Base"
        res_base["sample_id"] = item["id"]
        res_base["backbone"] = args.backbone
        res_base["dataset"] = dataset_key
        results.append(res_base)

        res_dyn = rag.optimize_k_and_predict(
            q_std, kb_std, max_k=args.max_k, strategy="coarse_wcos_fine_weuc"
        )
        res_dyn["exp_name"] = "Ours_Dynamic"
        res_dyn["sample_id"] = item["id"]
        res_dyn["backbone"] = args.backbone
        res_dyn["dataset"] = dataset_key
        results.append(res_dyn)

    if results:
        pd.DataFrame(results).to_csv(result_file, index=False)

    final_macro = (
        pd.DataFrame(results)
        .groupby(["dataset", "backbone", "exp_name"], as_index=False)[["mse", "mae", "avg_time", "k"]]
        .mean()
    )
    final_macro.to_csv(os.path.join(mode_res_dir, "final_macro.csv"), index=False)

    print("\n" + "=" * 50)
    print(f"Final results for {dataset_key} | backbone={args.backbone} | mode={mode_name}:")
    print(final_macro)
    print("=" * 50 + "\n")

    del rag
    gc.collect()
    print(f"All experiments for {dataset_key} with {args.backbone} finished!")


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=sorted(DATASET_CONFIGS.keys()))
    parser.add_argument("--backbone", type=str, default="chronos-2", choices=sorted(BACKBONE_CONFIGS.keys()))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--max_k", type=int, default=12)
    parser.add_argument("--tabpfn_mode", type=str, default="local", choices=["local", "client", "cloud"])
    parser.add_argument("--tabpfn_token", type=str, default=None)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_experiment(args.dataset, args)
    except Exception as exc:
        print(f"Run failed: {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
