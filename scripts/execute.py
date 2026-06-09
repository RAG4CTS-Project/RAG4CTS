import argparse
from types import SimpleNamespace

from dataset_configs import BACKBONE_CONFIGS, DATASET_CONFIGS
from run_rag import run_experiment


DEFAULT_DATASETS = ["Battery", "Metro", "UCI"]
DEFAULT_BACKBONES = ["chronos-2"]


def resolve_requested_values(requested, available, default_values):
    if not requested:
        return default_values
    lowered = [item.lower() for item in requested]
    if "all" in lowered:
        return list(default_values)
    return requested


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["all"], choices=sorted(list(DATASET_CONFIGS.keys()) + ["all"]))
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=DEFAULT_BACKBONES,
        choices=sorted(list(BACKBONE_CONFIGS.keys()) + ["all"]),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max_queries", type=int, default=None)
    parser.add_argument("--max_k", type=int, default=12)
    parser.add_argument("--tabpfn_mode", type=str, default="local", choices=["local", "client", "cloud"])
    parser.add_argument("--tabpfn_token", type=str, default=None)
    parser.add_argument("--continue_on_error", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    datasets = resolve_requested_values(args.datasets, DATASET_CONFIGS.keys(), DEFAULT_DATASETS)
    backbones = resolve_requested_values(args.backbones, BACKBONE_CONFIGS.keys(), DEFAULT_BACKBONES)

    print(f"Datasets to run: {datasets}")
    print(f"Backbones to run: {backbones}")

    failures = []
    for backbone in backbones:
        for dataset in datasets:
            runtime_args = SimpleNamespace(
                dataset=dataset,
                backbone=backbone,
                gpu=args.gpu,
                max_queries=args.max_queries,
                max_k=args.max_k,
                tabpfn_mode=args.tabpfn_mode,
                tabpfn_token=args.tabpfn_token,
            )
            try:
                run_experiment(dataset, runtime_args)
            except Exception as exc:
                failures.append((dataset, backbone, str(exc)))
                print(f"Run failed: dataset={dataset}, backbone={backbone}, error={exc}")
                if not args.continue_on_error:
                    raise

    if failures:
        print("\nFailed runs:")
        for dataset, backbone, error in failures:
            print(f"  - dataset={dataset}, backbone={backbone}, error={error}")
    else:
        print("\nAll requested runs finished successfully.")


if __name__ == "__main__":
    main()
