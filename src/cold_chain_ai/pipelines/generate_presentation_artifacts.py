from __future__ import annotations

from cold_chain_ai.evaluation.reporting import generate_all_evaluation_reports


def main() -> None:
    summaries = generate_all_evaluation_reports()
    for name, summary in summaries.items():
        print(name)
        for metric_name, metric_value in summary.metrics.items():
            print(f"  {metric_name}: {metric_value}")
        for figure in summary.figure_paths:
            print(f"  figure: {figure}")


if __name__ == "__main__":
    main()
