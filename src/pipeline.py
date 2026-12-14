"""End-to-end reproducible ML-05 pipeline runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from src.acceptance_tests import run_acceptance_tests
from src.config_loader import ROOT_DIR, load_config
from src.data_generator import generate_raw_datasets
from src.eda import run_eda
from src.models import train_and_evaluate
from src.policies import run_policy_simulation
from src.reconcile_and_clean import run_reconciliation_and_cleaning
from src.report_generator import generate_final_report


def run_full_pipeline(
    regenerate_raw: bool = False,
    root_dir: Path | None = None,
) -> Dict[str, Any]:
    """Execute data verification, reconciliation, EDA, model training, policy simulation, and acceptance tests."""
    root = root_dir or ROOT_DIR
    cfg = load_config(root / "config" / "project_config.yaml")

    raw_dir = root / "data" / "raw"
    if regenerate_raw or not (raw_dir / "canteen_daily_log_raw.csv").exists():
        generate_raw_datasets(config=cfg, output_dir=root, overwrite=regenerate_raw)

    recon_res = run_reconciliation_and_cleaning(config=cfg, root_dir=root)
    eda_res = run_eda(cleaned_df=recon_res["cleaned_df"], config=cfg, root_dir=root)
    model_res = train_and_evaluate(cleaned_df=recon_res["cleaned_df"], config=cfg, root_dir=root)
    policy_res = run_policy_simulation(holdout_df=model_res["holdout_out"], config=cfg, root_dir=root)
    at_res = run_acceptance_tests(config=cfg, root_dir=root)
    report_res = generate_final_report(config=cfg, root_dir=root)

    return {
        "reconciliation": recon_res["summary"],
        "eda": eda_res,
        "results_table": model_res["results_df"].to_dict("records"),
        "policy_summary": policy_res["summary_df"].to_dict("records"),
        "acceptance_tests": at_res,
        "report": {k: str(v) for k, v in report_res.items()},
    }


if __name__ == "__main__":
    import json

    summary = run_full_pipeline(regenerate_raw=False)
    print(json.dumps({"all_acceptance_tests_passed": summary["acceptance_tests"]["all_passed"]}, indent=2))
