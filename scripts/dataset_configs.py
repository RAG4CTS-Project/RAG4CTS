import os


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATASETS_ROOT = os.path.join(PROJECT_ROOT, "datasets")
MODELS_ROOT = os.path.join(PROJECT_ROOT, "models")
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")


DATASET_CONFIGS = {
    "Battery": {
        "dataset_key": "Battery",
        "dataset_name": "NASA Battery",
        "dataset_root": os.path.join(DATASETS_ROOT, "NASA_battery"),
        "kb_root": os.path.join(DATASETS_ROOT, "NASA_battery", "KB"),
        "query_root": os.path.join(DATASETS_ROOT, "NASA_battery", "Query"),
        "kb_file": os.path.join(DATASETS_ROOT, "NASA_battery", "KB", "kb.csv"),
        "query_file": os.path.join(DATASETS_ROOT, "NASA_battery", "Query", "query.csv"),
        "target": "Voltage_measured",
        "covariates_list": ["Temperature_measured", "Current_measured"],
        "all_features": ["Temperature_measured", "Current_measured", "Voltage_measured"],
        "sample_length": 60,
        "query_ratio": 0.15,
        "model_window": {"left_padding": 48, "core_window": 12, "right_padding": 0, "total_size": 60},
        "default_mode_name": "full_2_covs",
        "results_subdir": os.path.join("battery", "full_2_covs"),
    },
    "Metro": {
        "dataset_key": "Metro",
        "dataset_name": "MetroPT-3",
        "dataset_root": os.path.join(DATASETS_ROOT, "metropt3"),
        "kb_root": os.path.join(DATASETS_ROOT, "metropt3", "KB"),
        "query_root": os.path.join(DATASETS_ROOT, "metropt3", "Query"),
        "kb_file": os.path.join(DATASETS_ROOT, "metropt3", "KB", "kb.csv"),
        "query_file": os.path.join(DATASETS_ROOT, "metropt3", "Query", "query.csv"),
        "target": "TP2",
        "covariates_list": ["Motor_Current", "Oil_Temperature"],
        "all_features": ["Motor_Current", "Oil_Temperature", "TP2"],
        "sample_length": 60,
        "query_ratio": 0.15,
        "model_window": {"left_padding": 48, "core_window": 12, "right_padding": 0, "total_size": 60},
        "default_mode_name": "full_2_covs",
        "results_subdir": os.path.join("metro", "full_2_covs"),
    },
    "UCI": {
        "dataset_key": "UCI",
        "dataset_name": "Hydraulic System",
        "dataset_root": os.path.join(DATASETS_ROOT, "Hydraulic_system"),
        "kb_root": os.path.join(DATASETS_ROOT, "Hydraulic_system", "KB"),
        "query_root": os.path.join(DATASETS_ROOT, "Hydraulic_system", "Query"),
        "kb_file": os.path.join(DATASETS_ROOT, "Hydraulic_system", "KB", "kb.csv"),
        "query_file": os.path.join(DATASETS_ROOT, "Hydraulic_system", "Query", "query.csv"),
        "target": "PS1",
        "covariates_list": ["TS1", "VS1", "SE"],
        "all_features": ["TS1", "VS1", "SE", "PS1"],
        "sample_length": 60,
        "query_ratio": 0.15,
        "model_window": {"left_padding": 30, "core_window": 30, "right_padding": 0, "total_size": 60},
        "default_mode_name": "full_3_covs",
        "results_subdir": os.path.join("uci", "full_3_covs"),
    },
}


BACKBONE_CONFIGS = {
    "chronos-2": {
        "backbone_key": "chronos-2",
        "display_name": "Chronos-2",
        "model_dir": os.path.join(MODELS_ROOT, "chronos-2"),
        "supports_local_gpu": True,
    },
    "tabpfn-ts": {
        "backbone_key": "tabpfn-ts",
        "display_name": "TabPFN-TS",
        "supports_local_gpu": True,
    },
}


def get_sample_length(dataset_config):
    sample_length = int(dataset_config["sample_length"])
    total_size = int(dataset_config["model_window"]["total_size"])
    if sample_length != total_size:
        raise ValueError(
            f"Dataset config mismatch: sample_length={sample_length} but model_window.total_size={total_size}."
        )
    return sample_length
