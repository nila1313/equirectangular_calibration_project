import os
import csv
import argparse
import numpy as np


def read_csv_rows(csv_path):
    if not os.path.exists(csv_path):
        print(f"Warning: file not found: {csv_path}")
        return []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def safe_float(value):
    try:
        if value == "" or value is None:
            return None
        return float(value)
    except Exception:
        return None


def summarize_errors(rows, subset_filter=None):
    """
    subset_filter:
        None  -> use all rows
        1     -> only rows where in_calibration_subset == 1
        0     -> only rows where in_calibration_subset == 0
    """

    mean_errors = []
    rmse_errors = []
    max_errors = []
    frame_count = 0

    for row in rows:
        if subset_filter is not None:
            if "in_calibration_subset" not in row:
                continue

            try:
                in_subset = int(row["in_calibration_subset"])
            except Exception:
                continue

            if in_subset != subset_filter:
                continue

        if "solvepnp_success" in row:
            try:
                if int(row["solvepnp_success"]) != 1:
                    continue
            except Exception:
                pass

        mean_error = safe_float(row.get("mean_error_px"))
        rmse_error = safe_float(row.get("rmse_error_px"))
        max_error = safe_float(row.get("max_error_px"))

        if mean_error is not None:
            mean_errors.append(mean_error)

        if rmse_error is not None:
            rmse_errors.append(rmse_error)

        if max_error is not None:
            max_errors.append(max_error)

        if mean_error is not None or rmse_error is not None:
            frame_count += 1

    def avg(values):
        if len(values) == 0:
            return ""
        return float(np.mean(values))

    def median(values):
        if len(values) == 0:
            return ""
        return float(np.median(values))

    def max_value(values):
        if len(values) == 0:
            return ""
        return float(np.max(values))

    return {
        "frames": frame_count,
        "mean_of_mean_error_px": avg(mean_errors),
        "median_of_mean_error_px": median(mean_errors),
        "mean_of_rmse_error_px": avg(rmse_errors),
        "median_of_rmse_error_px": median(rmse_errors),
        "max_error_px": max_value(max_errors),
    }


def get_worst_frames(rows, top_k=5):
    scored = []

    for row in rows:
        if "solvepnp_success" in row:
            try:
                if int(row["solvepnp_success"]) != 1:
                    continue
            except Exception:
                pass

        rmse = safe_float(row.get("rmse_error_px"))
        if rmse is None:
            continue

        scored.append((rmse, row))

    scored.sort(reverse=True, key=lambda x: x[0])

    worst = []
    for rmse, row in scored[:top_k]:
        worst.append({
            "frame_name": row.get("frame_name", ""),
            "rmse_error_px": rmse,
            "mean_error_px": safe_float(row.get("mean_error_px")),
            "max_error_px": safe_float(row.get("max_error_px")),
            "in_calibration_subset": row.get("in_calibration_subset", "")
        })

    return worst


def write_summary_csv(output_csv, experiment_summaries):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "experiment",
            "group",
            "frames",
            "mean_of_mean_error_px",
            "median_of_mean_error_px",
            "mean_of_rmse_error_px",
            "median_of_rmse_error_px",
            "max_error_px"
        ])

        for item in experiment_summaries:
            writer.writerow([
                item["experiment"],
                item["group"],
                item["frames"],
                item["mean_of_mean_error_px"],
                item["median_of_mean_error_px"],
                item["mean_of_rmse_error_px"],
                item["median_of_rmse_error_px"],
                item["max_error_px"]
            ])


def write_worst_frames_csv(output_csv, worst_frame_rows):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "experiment",
            "frame_name",
            "rmse_error_px",
            "mean_error_px",
            "max_error_px",
            "in_calibration_subset"
        ])

        for row in worst_frame_rows:
            writer.writerow([
                row["experiment"],
                row["frame_name"],
                row["rmse_error_px"],
                row["mean_error_px"],
                row["max_error_px"],
                row["in_calibration_subset"]
            ])


def main():
    parser = argparse.ArgumentParser(
        description="Compare calibration experiments."
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/calibration_experiment_comparison"
    )

    args = parser.parse_args()

    experiments = [
        {
            "name": "all_22_baseline",
            "csv": "outputs/direct_baseline_calibration/per_frame_reprojection_errors.csv",
            "type": "baseline"
        },
        {
            "name": "B_min8_evaluate_all_A",
            "csv": "outputs/subset_calibration/B_min8_evaluate_all_A/per_frame_evaluation_on_all_A.csv",
            "type": "subset"
        },
        {
            "name": "B_min9_evaluate_all_A",
            "csv": "outputs/subset_calibration/B_min9_evaluate_all_A/per_frame_evaluation_on_all_A.csv",
            "type": "subset"
        },
        {
            "name": "B_exclude_bad_evaluate_all_A",
            "csv": "outputs/subset_calibration/B_exclude_bad_evaluate_all_A/per_frame_evaluation_on_all_A.csv",
            "type": "subset"
        }
    ]

    experiment_summaries = []
    worst_frame_rows = []

    for exp in experiments:
        rows = read_csv_rows(exp["csv"])

        if len(rows) == 0:
            continue

        # All available frames
        all_summary = summarize_errors(rows, subset_filter=None)
        all_summary["experiment"] = exp["name"]
        all_summary["group"] = "all_A"
        experiment_summaries.append(all_summary)

        if exp["type"] == "subset":
            # Calibration subset B
            b_summary = summarize_errors(rows, subset_filter=1)
            b_summary["experiment"] = exp["name"]
            b_summary["group"] = "calibration_subset_B"
            experiment_summaries.append(b_summary)

            # Evaluation-only A minus B
            eval_summary = summarize_errors(rows, subset_filter=0)
            eval_summary["experiment"] = exp["name"]
            eval_summary["group"] = "evaluation_only_A_minus_B"
            experiment_summaries.append(eval_summary)

        worst = get_worst_frames(rows, top_k=5)

        for w in worst:
            w["experiment"] = exp["name"]
            worst_frame_rows.append(w)

    summary_csv = os.path.join(args.output_dir, "experiment_summary.csv")
    worst_csv = os.path.join(args.output_dir, "worst_frames_by_experiment.csv")

    write_summary_csv(summary_csv, experiment_summaries)
    write_worst_frames_csv(worst_csv, worst_frame_rows)

    print("Done.")
    print(f"Saved summary: {summary_csv}")
    print(f"Saved worst-frame report: {worst_csv}")
    print()
    print("Quick summary:")
    print("--------------")

    for row in experiment_summaries:
        print(
            f"{row['experiment']} | {row['group']} | "
            f"frames={row['frames']} | "
            f"mean RMSE={row['mean_of_rmse_error_px']} | "
            f"max error={row['max_error_px']}"
        )


if __name__ == "__main__":
    main()