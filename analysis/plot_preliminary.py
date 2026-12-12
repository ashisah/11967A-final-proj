"""Render slide figures from completed validation artifacts, without inference.

Run: .venv-plots/bin/python -m analysis.plot_preliminary
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from src.prompts import parse_output, prompt_digest, render_prompt

OUT = ROOT / "results/figures/preliminary_validation"
COLORS = {"zero": "#354D6B", "random": "#7690B4", "retrieval": "#087F8C",
          "retrieval_light": "#57A99C", "score": "#D9992C", "baseline": "#717986", "ink": "#203043"}


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def confusion(rows, labels):
    indices = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels) + 1), dtype=int)
    for row in rows:
        cm[indices[row["gold_label"]], indices.get(row["parsed_prediction"], len(labels))] += 1
    return cm


def metrics_from_confusion(cm):
    true_positive = np.diag(cm[:, :-1]).astype(float)
    denominator = cm.sum(axis=1) + cm[:, :-1].sum(axis=0)
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros_like(true_positive), where=denominator != 0)
    return {"macro_f1": float(f1.mean()), "accuracy": float(true_positive.sum() / cm.sum()),
            "correct": int(true_positive.sum()), "errors": int(cm.sum() - true_positive.sum()),
            "invalid_outputs": int(cm[:, -1].sum())}


def load_and_validate():
    pointer = read_json(ROOT / "results/validation/qwen25_15b_q4_k_m/latest_full_suite.json")
    suite = ROOT / pointer["path"]
    assert checksum(suite / "summary.json") == pointer["summary_sha256"]
    summary = read_json(suite / "summary.json")
    assert summary["status"] == "complete" and summary["base_config"]["validation_examples_per_class"] is None
    assert len(summary["runs"]) == 9 and not summary["test_accessed"]
    assert summary["selected_zero_generation"] == "zero_definitions_generate"
    assert summary["selected_few_generation"] == "few_2_balanced_similarity_generate"
    split = read_json(ROOT / "data/splits/manifest.json")
    taxonomy = read_json(ROOT / "configs/intents.json")
    labels = sorted(taxonomy)
    assert len(labels) == 12
    data = {}
    for name in ["train", "validation"]:
        spec = split["files"][name]
        path = ROOT / spec["path"]
        assert checksum(path) == spec["sha256"]
        data[name] = {row["example_id"]: row for row in read_rows(path)}
    assert len(data["validation"]) == 1019
    assert len(data["train"]) == 8169
    assert not ({r["group_id"] for r in data["train"].values()} & {r["group_id"] for r in data["validation"].values()})
    ids = sorted(data["validation"])
    baseline_pointer = read_json(ROOT / "results/validation/tfidf_logreg/latest.json")
    baseline_path = ROOT / baseline_pointer["path"]
    assert checksum(baseline_path / "manifest.json") == baseline_pointer["manifest_sha256"]
    items = {item["configuration"]: dict(item) for item in summary["runs"]}
    items["baseline"] = {"path": str(baseline_path.relative_to(ROOT)), "metrics": read_json(baseline_path / "metrics.json")}
    input_hashes = {str(suite.relative_to(ROOT) / "summary.json"): checksum(suite / "summary.json")}
    for key, item in items.items():
        path = ROOT / item["path"]
        manifest = read_json(path / "manifest.json")
        if key != "baseline":
            assert manifest["status"] == "complete"
        assert not manifest["test_accessed"]
        assert manifest["split_manifest_sha256"] == checksum(ROOT / "data/splits/manifest.json")
        for filename, expected in manifest["outputs_sha256"].items():
            assert checksum(path / filename) == expected, (key, filename)
        rows_by_id = {row["example_id"]: row for row in read_rows(path / "predictions.jsonl")}
        assert len(rows_by_id) == 1019 and set(rows_by_id) == set(ids)
        rows = [rows_by_id[example_id] for example_id in ids]
        for row in rows:
            query = data["validation"][row["example_id"]]
            assert row["gold_label"] == query["label"] and row["instruction"] == query["instruction"]
            if key != "baseline":
                cfg = item["config"]
                demos = [data["train"][i] for i in row["demonstration_ids"]]
                counts = Counter(r["label"] for r in demos)
                assert all(counts[label] == cfg["shots_per_class"] for label in labels)
                assert len({r["group_id"] for r in demos}) == len(demos)
                prompt = render_prompt(query["instruction"], taxonomy, cfg["prompt_format"], demos)
                assert row["rendered_prompt"] == prompt and row["prompt_sha256"] == prompt_digest(prompt)
                if cfg["mode"] == "generate":
                    assert parse_output(row["raw_output"], labels)["parsed_prediction"] == row["parsed_prediction"]
                else:
                    assert row["raw_output"] is None
                    scores = row["candidate_scores"]
                    assert row["parsed_prediction"] == min(labels, key=lambda label: (-scores[label], label))
                    assert math.isclose(sum(row["normalized_candidate_scores"].values()), 1, abs_tol=1e-12)
            assert row["correct"] == (row["gold_label"] == row["parsed_prediction"])
        item["rows"] = rows
        item["cm"] = confusion(rows, labels)
        recalculated = metrics_from_confusion(item["cm"])
        for name, actual in recalculated.items():
            expected = item["metrics"].get(name, 0 if name == "invalid_outputs" else None)
            assert math.isclose(actual, expected, abs_tol=1e-12), (key, name, actual, expected)
        for name in ["predictions.jsonl", "metrics.json", "manifest.json"]:
            input_hashes[str((path / name).relative_to(ROOT))] = checksum(path / name)
    return suite, summary, items, labels, data, input_hashes


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15,
                         "axes.labelsize": 17, "axes.titlesize": 23,
                         "axes.titleweight": "bold", "text.color": COLORS["ink"],
                         "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"],
                         "ytick.color": COLORS["ink"], "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#B8C1CB",
                         "axes.axisbelow": True, "svg.fonttype": "none", "pdf.fonttype": 42})


def save(fig, name):
    for extension in ["png", "svg", "pdf"]:
        metadata = {"Date": None} if extension == "svg" else {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        fig.savefig(OUT / f"{name}.{extension}", dpi=300, facecolor="white", metadata=metadata)
    plt.close(fig)


def comparison(items):
    keys = ["zero_definitions_generate", "few_2_balanced_random_generate", "few_1_balanced_similarity_generate",
            "few_2_balanced_similarity_generate", "few_selected_score", "baseline"]
    names = ["Zero-shot\nIntent definitions", "Few-shot random\n2 examples per class", "Few-shot retrieval\n1 example per class",
             "Few-shot retrieval\n2 examples per class", "Retrieval + label scoring\n2 examples per class", "TF-IDF + logistic regression\n8,169 training messages"]
    values = [100 * items[key]["metrics"]["macro_f1"] for key in keys]
    colors = [COLORS[key] for key in ["zero", "random", "retrieval_light", "retrieval", "score", "baseline"]]
    fig, ax = plt.subplots(figsize=(13.6, 7.5))
    fig.subplots_adjust(left=0.30, right=0.95, top=0.81, bottom=0.17)
    bars = ax.barh(np.arange(len(keys)), values, color=colors, height=0.66)
    ax.invert_yaxis()
    ax.set_yticks(range(len(names)), names, fontsize=16.5)
    ax.tick_params(axis="y", length=0, pad=14)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Validation macro-F1 (%)", labelpad=12)
    ax.grid(axis="x", color="#E7EBEF", linewidth=0.8)
    ax.spines["left"].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(value + 1.1, bar.get_y() + bar.get_height()/2, f"{value:.1f}", va="center", fontsize=18, weight="bold")
    fig.text(0.045, 0.94, "Retrieved examples improve intent classification", fontsize=25, weight="bold")
    fig.text(0.045, 0.875, "12 intents, 1,019 validation messages. LLM: Qwen2.5-1.5B-Instruct, 4-bit, CPU only.", fontsize=16)
    fig.text(0.045, 0.050, "LLM rows generate labels unless marked scoring. The baseline uses 8,169 training messages.", fontsize=12, color="#5C6977")
    fig.text(0.045, 0.020, "All methods use the same validation set. Validation guided selection. Final test evaluation is pending.", fontsize=12, color="#5C6977")
    save(fig, "01_method_comparison")


def shot_curve(items):
    zero = items["zero_definitions_generate"]["metrics"]["macro_f1"] * 100
    random = [zero] + [items[f"few_{n}_balanced_random_generate"]["metrics"]["macro_f1"] * 100 for n in [1, 2]]
    retrieved = [zero] + [items[f"few_{n}_balanced_similarity_generate"]["metrics"]["macro_f1"] * 100 for n in [1, 2]]
    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    fig.subplots_adjust(left=0.12, right=0.94, top=0.77, bottom=0.22)
    for values, color, name in [(random, COLORS["random"], "Balanced random examples"), (retrieved, COLORS["retrieval"], "Similar training examples")]:
        ax.plot([0, 1, 2], values, "o-", color=color, linewidth=3.2, markersize=10, label=name)
        for x, y in enumerate(values):
            if x == 0:
                continue
            offset = 13 if name.startswith("Similar") and x == 1 else -24
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, offset), ha="center", fontsize=17, weight="bold", color=color)
    ax.annotate(f"{zero:.1f}", (0, zero), textcoords="offset points", xytext=(16, -22), fontsize=17, weight="bold")
    ax.set_xticks([0, 1, 2], ["0\n0 total", "1\n12 total", "2\n24 total"], fontsize=16)
    ax.set_xlabel("Demonstrations per class", labelpad=12)
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_ylim(50, 102)
    ax.set_xlim(-0.12, 2.15)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.grid(axis="y", color="#E7EBEF")
    ax.legend(loc="lower right", frameon=False, fontsize=14)
    fig.text(0.06, 0.94, "Similar examples outperform random demonstrations", fontsize=24, weight="bold")
    fig.text(0.06, 0.875, "Generated labels with the same intent-definition prompt", fontsize=16)
    fig.text(0.06, 0.055, "Retrieval selects demonstrations from all 8,169 labeled training messages. Model weights stay fixed.", fontsize=12)
    fig.text(0.06, 0.022, "One seed (42). Same intent-definition prompt and 1,019 validation messages for every configuration.", fontsize=12)
    save(fig, "02_few_shot_curve")


def error_matrix(items, labels):
    order = ["place_order", "change_order", "cancel_order", "delivery_options", "delivery_period", "track_order",
             "change_shipping_address", "get_refund", "track_refund", "check_refund_policy", "complaint", "contact_human_agent"]
    display = ["Place order", "Change order", "Cancel order", "Delivery options", "Delivery period", "Track order",
               "Change shipping\naddress", "Get refund", "Track refund", "Check refund\npolicy", "Complaint", "Contact human\nagent"]
    base = items["few_selected_score"]["cm"][:, :-1]
    indices = [labels.index(label) for label in order]
    cm = base[np.ix_(indices, indices)]
    percentages = cm / cm.sum(axis=1, keepdims=True) * 100
    errors = int(cm.sum() - np.trace(cm))
    refund_errors = sum(int(cm[i].sum() - cm[i, i]) for i, label in enumerate(order) if label in {"get_refund", "track_refund"})
    fig, ax = plt.subplots(figsize=(13.4, 11.3))
    fig.subplots_adjust(left=0.22, right=0.88, top=0.83, bottom=0.25)
    image = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    ax.set_xticks(range(12), display, rotation=48, ha="right", rotation_mode="anchor", fontsize=12.5)
    ax.set_yticks(range(12), display, fontsize=12.5)
    ax.tick_params(length=0, pad=7)
    ax.set_xlabel("Predicted intent", labelpad=14)
    ax.set_ylabel("True intent", labelpad=15)
    for i in range(12):
        for j in range(12):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12.5,
                        color="white" if percentages[i, j] > 55 else COLORS["ink"], weight="bold" if i != j else "normal")
    bar = fig.colorbar(image, ax=ax, fraction=0.037, pad=0.03)
    bar.set_label("Percent within true intent", fontsize=13, labelpad=12)
    bar.ax.yaxis.set_major_formatter(PercentFormatter())
    fig.text(0.05, 0.95, f"Refund requests and tracking account for {refund_errors} of {errors} errors", fontsize=23, weight="bold")
    fig.text(0.05, 0.895, "Two retrieved examples per class with candidate-label scoring", fontsize=16)
    fig.text(0.05, 0.045, "Numbers show message counts. Color shows row percentages. All 1,019 validation messages are included. Invalid outputs: 0.", fontsize=12)
    save(fig, "03_remaining_errors")


def zero_protocol(items):
    keys = ["zero_labels_generate", "zero_definitions_generate", "zero_grouped_generate"]
    names = ["Labels only", "Intent\ndefinitions", "Operational\ngroups"]
    colors = [COLORS["zero"], COLORS["retrieval"], COLORS["score"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.5))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.73, bottom=0.22, wspace=0.27)
    measures = [("macro_f1", "Macro-F1 (%)", 100), ("invalid_output_rate", "Invalid outputs (%)", 20)]
    for ax, (metric, title, upper) in zip(axes, measures):
        values = [items[k]["metrics"][metric] * 100 for k in keys]
        bars = ax.bar(range(3), values, color=colors, width=0.6)
        ax.set_ylim(0, upper)
        ax.set_xticks(range(3), names, fontsize=14.5)
        ax.set_title(title, fontsize=18, pad=20)
        ax.grid(axis="y", color="#E7EBEF")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, value + upper*0.025, f"{value:.1f}" if metric == "macro_f1" else f"{value:.2f}",
                    ha="center", va="bottom", fontsize=17, weight="bold")
    fig.text(0.05, 0.94, "Intent definitions improve zero-shot results", fontsize=24, weight="bold")
    fig.text(0.05, 0.875, "Prompt variants on the same 1,019 validation messages", fontsize=16)
    fig.text(0.05, 0.045, "Generation only. The strict parser treats invented labels and explanations as invalid. Invalid outputs count as errors.", fontsize=12)
    save(fig, "04_zero_shot_protocol")


def write_report(suite, summary, items, labels, data, input_hashes):
    zero = items[summary["selected_zero_generation"]]["metrics"]
    few = items[summary["selected_few_generation"]]["metrics"]
    scored = items["few_selected_score"]["metrics"]
    base = items["baseline"]["metrics"]
    pairs = list(zip(items[summary["selected_few_generation"]]["rows"], items["few_selected_score"]["rows"]))
    changed = [(a, b) for a, b in pairs if a["parsed_prediction"] != b["parsed_prediction"]]
    fixed = sum(not a["correct"] and b["correct"] for a, b in changed)
    errors = [r for r in items["few_selected_score"]["rows"] if not r["correct"]]
    refund_errors = sum(r["gold_label"] in {"get_refund", "track_refund"} for r in errors)
    error_pairs = Counter((r["gold_label"], r["parsed_prediction"]) for r in errors)
    largest_pairs = ", ".join(f"`{gold}` to `{predicted}` ({count})" for (gold, predicted),count in error_pairs.most_common(3))
    invalid_changed = sum(not a["valid_output"] for a,b in changed)
    slide = "\n".join([
        "Preliminary results: fulfillment intent classification", "",
        f"- Evaluated 12 intents on {len(data['validation']):,} validation messages using Qwen2.5-1.5B-Instruct (4-bit) on CPU.",
        f"- Two retrieved training examples per class (24 total) raised macro-F1 from {zero['macro_f1']*100:.1f}% to {few['macro_f1']*100:.1f}%.",
        f"- Candidate scoring reached {scored['macro_f1']*100:.1f}% and removed all {few['invalid_outputs']} invalid outputs. TF-IDF/logistic regression remains best at {base['macro_f1']*100:.1f}%.",
        f"- Refund requests and tracking account for {refund_errors} of the {len(errors)} remaining errors.", "",
        "Footer: Validation results used for selection. Single seed (42). Fine-tuning and final held-out test evaluation remain pending.", "",
        "Recommended main figure: 01_method_comparison.png", "Optional supporting figure: 02_few_shot_curve.png", ""])
    (OUT / "slide_copy.txt").write_text(slide)
    comparison_data = []
    for key, item in items.items():
        m = item["metrics"]
        comparison_data.append({"configuration": key, "examples": m["examples"], "accuracy_percent": m["accuracy"] * 100,
                                "macro_f1_percent": m["macro_f1"] * 100, "errors": m["errors"],
                                "invalid_outputs": m.get("invalid_outputs", 0), "invalid_percent": m["invalid_output_rate"] * 100,
                                "observed_seconds_per_message": m.get("seconds_per_example", m.get("prediction_milliseconds_per_example", 0)/1000)})
    with (OUT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_data[0]))
        writer.writeheader()
        writer.writerows(comparison_data)
    results = {"scope": "full validation, used for model/prompt selection", "validation_messages": 1019,
               "training_messages": len(data["train"]), "labels": labels, "configurations": comparison_data,
               "generation_gain_over_zero_shot_pp": (few["macro_f1"] - zero["macro_f1"]) * 100,
               "scoring_gain_over_generation_pp": (scored["macro_f1"] - few["macro_f1"]) * 100,
               "baseline_gap_over_best_llm_pp": (base["macro_f1"] - scored["macro_f1"]) * 100,
               "scoring_changed_predictions": len(changed), "scoring_fixed_predictions": fixed,
               "changed_predictions_previously_invalid": invalid_changed,
               "refund_errors": refund_errors, "total_llm_errors": len(errors),
               "test_evaluated": False, "fine_tuning_completed": False,
               "suite": str(suite.relative_to(ROOT)), "baseline_run": items["baseline"]["path"]}
    write_json(OUT / "figure_data.json", results)
    report = ["# Preliminary results: completed validation experiments", "", "## Slide-ready summary", "", "```text", slide.strip(), "```", "",
              "## What has been completed", "",
              f"Prepared a 12-intent Bitext fulfillment benchmark with frozen, duplicate-aware splits: {len(data['train']):,} training, 1,019 validation, and 1,020 held-out test messages. The TF-IDF/logistic-regression reference fits training data only. All nine Qwen2.5-1.5B-Instruct Q4_K_M configurations completed CPU inference on the same 1,019 validation messages (9,171 LLM prediction records). These are validation results used for configuration selection. The held-out test has not been evaluated.", "",
              "The matrix compares three zero-shot prompts, one/two demonstrations per class with balanced random versus TF-IDF similarity selection, and candidate-label scoring on the selected zero-shot/few-shot prompts. Demonstrations come exclusively from training. Retrieval selects 12 or 24 demonstrations per query from the entire labeled training pool of 8,169 messages, using class quotas. The number shown in the prompt is not the total labeled-data budget. Primary macro-F1 includes every message and treats invalid outputs as errors.", "",
              "## Full comparison", "", "| Configuration | Accuracy | Macro-F1 | Invalid outputs | Observed seconds/message |", "|---|---:|---:|---:|---:|"]
    for r in comparison_data:
        report.append(f"| {r['configuration']} | {r['accuracy_percent']:.2f}% | {r['macro_f1_percent']:.2f}% | {r['invalid_outputs']} | {r['observed_seconds_per_message']:.6f} |")
    report += ["", "## Findings", "",
               f"The selected generation prompt includes intent definitions. Adding two similar training examples per class improves macro-F1 by **{results['generation_gain_over_zero_shot_pp']:.2f} percentage points**, from {zero['macro_f1']:.2%} to {few['macro_f1']:.2%}. Two examples per class means 24 demonstrations in the prompt. Similarity retrieval exceeds random selection at both tested shot counts.", "",
               f"Candidate scoring improves the selected few-shot result to **{scored['macro_f1']:.2%} macro-F1 and {scored['accuracy']:.2%} accuracy**. It changes {len(changed)} predictions and fixes {fixed} mistakes. Of these changed cases, {invalid_changed} were previously format-invalid. The other {len(pairs)-len(changed):,} predictions are unchanged. Its zero invalid-label rate follows from selecting among known labels and does not measure instruction following or probability calibration.", "",
               f"The supervised lexical baseline remains strongest at **{base['macro_f1']:.2%} macro-F1**, {results['baseline_gap_over_best_llm_pp']:.2f} points above the best LLM. It makes {base['errors']} validation errors versus {scored['errors']} for the best LLM. This synthetic benchmark is largely solvable from wording; the LLM results do not establish superiority over the lexical baseline or reliability on real customer traffic.", "",
               f"Refund requests and refund tracking contribute **{refund_errors}/{len(errors)} errors ({refund_errors/len(errors) if errors else 0:.1%})** in the best LLM. The largest confusions are {largest_pairs}. These distinguish new refund requests, refund status, and refund policy.", "",
               "Runtime measurements span multiple sessions and resume points. Generation excludes initial tokenization, while scoring includes candidate construction. They are observed local inference times, not a controlled hardware benchmark. No confidence calibration or statistically supported superiority claim is made for the small scoring gain.", "",
               "Fine-tuning has not started, so train/loss and training-step curves do not exist yet. Next work is the matched fine-tuning comparison, followed by locked configurations and final held-out test evaluation.", "",
               "## Figures", "",
               "Use figure 1 for the main preliminary-results slide. Figure 2 supports the choice of demonstrations. Figures 3 and 4 suit backup slides or the report. PNG files are 300 dpi; SVG and PDF versions preserve vector text and graphics.", ""]
    titles = [("01_method_comparison", "Method comparison including the lexical baseline"), ("02_few_shot_curve", "Few-shot performance by demonstration count"),
              ("03_remaining_errors", "Best LLM confusion matrix"), ("04_zero_shot_protocol", "Zero-shot prompt quality and invalid outputs")]
    for name,title in titles:
        report.append(f"- [{title}](../results/figures/preliminary_validation/{name}.png) ([SVG](../results/figures/preliminary_validation/{name}.svg), [PDF](../results/figures/preliminary_validation/{name}.pdf)).")
    report += ["", "## Provenance and reproduction", "", f"LLM source: `{suite.relative_to(ROOT)}`. Baseline source: `{items['baseline']['path']}`. The analysis checks completed artifact hashes, identical validation IDs, training-only demonstrations, exact prompt reconstruction, and independently recomputed accuracy/macro-F1. No inference is rerun.", "",
               "```sh", "python3 -m venv .venv-plots", ".venv-plots/bin/python -m pip install -r requirements-plots.txt", ".venv-plots/bin/python -m analysis.plot_preliminary", "```", ""]
    (ROOT / "reports/preliminary_results.md").write_text("\n".join(report))
    manifest = {"input_sha256": input_hashes, "split_manifest_sha256": checksum(ROOT / "data/splits/manifest.json"),
                "analysis_source_sha256": checksum(Path(__file__)), "packages": {p:version(p) for p in ["numpy", "matplotlib", "Pillow"]},
                "data_audit": "passed", "same_validation_ids": True, "predictions_recomputed": False,
                "metrics_recomputed": True, "training_only_demonstrations_verified": True, "exact_prompts_verified": True,
                "test_evaluated": False, "figures": {p.name:checksum(p) for p in OUT.glob('*') if p.suffix in {'.png','.svg','.pdf'}}}
    write_json(OUT / "manifest.json", manifest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    suite, summary, items, labels, data, hashes = load_and_validate()
    style()
    comparison(items)
    shot_curve(items)
    error_matrix(items, labels)
    zero_protocol(items)
    write_report(suite, summary, items, labels, data, hashes)
    (OUT / "README.txt").write_text("Use 01_method_comparison on the main results slide.\n02_few_shot_curve explains example selection.\n03_remaining_errors and 04_zero_shot_protocol are optional supporting figures.\nAll figures use the completed 1,019-message validation set. They are not final held-out test results.\nPNG: 300 dpi. SVG/PDF: vector exports. Slide wording is in slide_copy.txt.\n")
    archive = OUT.parent / "preliminary_results_figures.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                handle.write(path, arcname=path.name)
    print(json.dumps({"figures": str(OUT), "bundle": str(archive), "report": str(ROOT / "reports/preliminary_results.md")}, indent=2))


if __name__ == "__main__":
    main()
