"""Export timing observations and frozen choices as portable tables."""

import argparse
import csv
from pathlib import Path
from statistics import median

from mind_the_cache.records import digest, file_digest, read, write
from mind_the_cache.benchmarks.cpu.selection import predictions

STUDIES = (
    "development20", "composition20", "development32", "matched_schedules",
    "depth24", "selection24", "confirmation24",
)


def csv_table(path, fields, rows):
    with path.open("x", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def replay_rows(data, experiment, transfer=False):
    rows = data["timings"] if transfer else data["rows"]
    for row in rows:
        samples = row["observations_ms"] if transfer else row["samples_ms"]
        recorded = row["full_wall_ms"] if transfer else row["median_ms"]
        if median(samples) != recorded or len(samples) != 3:
            raise ValueError(f"Invalid timing summary for {experiment}, block {row['block']}")
        yield dict(
            experiment=experiment,
            schedule=str(data["steps"]) if transfer else row["scenario"],
            candidate=row["cell"], block=row["block"], order=row["order"],
            sample_1_ms=samples[0], sample_2_ms=samples[1], sample_3_ms=samples[2],
            setup_s=row["setup_s"],
            trial_s=row["trial_wall_s"] if transfer else row["resource_s"],
        )


TIMING_COLUMNS = (
    "experiment", "schedule", "candidate", "block", "order",
    "sample_1_ms", "sample_2_ms", "sample_3_ms", "setup_s", "trial_s",
)


def export_study(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    records = {}

    def record(name):
        path = folder / (name + ".json")
        records[name] = file_digest(path)
        return read(path)

    trials, runs, probe_rows, calibration_status = [], {}, [], {}
    for name in STUDIES:
        data = record(name)
        if not data["complete"]:
            raise ValueError(f"Incomplete measurement: {name}")
        trials.extend(replay_rows(data, name))
        identity = data["identity"]
        runs[name] = dict(
            environment={k: v for k, v in identity.items() if k != "code_sha256"},
            implementation_sha256=digest(identity["code_sha256"]),
            inputs_sha256=data["input_sha256"], candidates=data["candidates"],
            medians_ms=data["medians_ms"], failures=data["failures"],
            gates={scenario: {c: {k: v for k, v in gate.items() if k != "wall_s"}
                              for c, gate in checks.items()}
                   for scenario, checks in data["gates"].items()},
        )
    csv_table(out / "replays.csv", TIMING_COLUMNS, trials)
    frozen, decisions = record("frozen24"), record("decisions24")
    for name in ("original", "bracket", "paired", "additive"):
        data = record("calibration_" + name)
        calibration_status[name] = {k: data[k] for k in
                                    ("complete", "within_cap", "status", "cap_s", "total_wall_s")}
        for event in data["events"]:
            probe_rows.append({"calibration": name, **{k: event[k] for k in
                               ("slot", "cell", "reads", "block", "order", "us", "wall_s")}})
    csv_table(out / "probes.csv",
              ("calibration", "slot", "cell", "reads", "block", "order", "us", "wall_s"), probe_rows)
    paired = record("calibration_paired")
    same_data = {}
    if paired["complete"]:
        for mode, impute in (("measured", False), ("imputed", True)):
            prediction = predictions(paired, frozen["target_groups"], additive=impute)
            same_data[mode] = {k: prediction[k] for k in ("total_layer_us", "order")}
    request_checks = record("request_parity")
    settings = record("protocol")
    parameter_names = ("config", "blocks", "repetitions", "warmups", "probe_blocks",
                       "probe_repetitions", "read_counts", "tie", "source_steps",
                       "development_steps", "holdout_steps", "short_selection_blocks",
                       "selection_blocks", "confirmation_blocks", "seed",
                       "confirmation_seed_offset", "selection_seed_offset")
    supplemental = record("analysis_development")
    summary = dict(
        schema="lpd.cache.results.v1",
        protocol={name: settings[name] for name in parameter_names},
        runs=runs, composition=record("composition_freeze"),
        diagnostics={name: supplemental[name] for name in ("conversions", "working_set")},
        schedules={n: {k: v[k] for k in ("groups", "summary", "dense_rectangles")}
                   for n, v in record("schedule_accounting").items()},
        operation_counts={d: {s: {k: v for k, v in counts.items() if k != "per_step"}
                              for s, counts in by_steps.items()}
                          for d, by_steps in record("operation_counts").items()},
        affected_blocks={str(n): record(f"instrument_depth{n}") for n in (2, 24)},
        request_checks=[{k: case[k] for k in ("groups", "request_ids", "order_hashes", "gates")}
                        for case in request_checks["cases"]],
        heldout=dict(groups=frozen["target_groups"], source_winner=frozen["source_winner"],
                     decisions=decisions["choices"], one_switch=frozen["one_switch"],
                     calibration_status=calibration_status,
                     predictions={n: {k: v[k] for k in ("outside_steps", "order", "total_layer_us")}
                                  for n, v in frozen["predictions"].items()},
                     same_observations=same_data, receipt=record("confirmation_receipt")),
        source_record_sha256=records,
    )
    write(out / "study.json", summary, exclusive=True)


def export_transfer(args):
    args.out.mkdir(parents=True, exist_ok=True)
    source, target, ranking, scores = (read(p) for p in
                                       (args.source, args.target, args.ranking, args.summary))
    if not source["complete"] or not target["complete"]:
        raise ValueError("Both transfer timing records must be complete")
    if source["identity"] != target["identity"] or target["ranking_sha256"] != file_digest(args.ranking):
        raise ValueError("Transfer timing records and frozen ranking do not match")
    if ranking["source_sha256"] != file_digest(args.source):
        raise ValueError("Source timings differ from the ones used for selection")
    if scores["inputs_sha256"]["target"] != file_digest(args.target):
        raise ValueError("Transfer summary uses different target timings")
    rows = [*replay_rows(source, "source", transfer=True), *replay_rows(target, "target", transfer=True)]
    csv_table(args.out / "transfer_replays.csv", TIMING_COLUMNS, rows)
    write(args.out / "transfer.json", dict(
        environment=source["identity"], measured_ms={"source": source["median_full_ms"],
                                                     "target": target["median_full_ms"]},
        source_winner=ranking["source_measured_winner"], ranking=ranking["order"],
        selection=scores["selection"], predictor_cost_s=scores["cold_calibration_s"]["joint"],
        direct_search_cost_s=scores["target_direct_all_with_released_cost_s"],
        fastest_native_ms=scores["fastest_native_ms"], lookup=scores["lookup"],
        parity_maxima=scores["parity_maxima"], protocol=source["specification"],
        source_record_sha256=scores["inputs_sha256"],
        input_sha256={"source": source["input_sha256"], "target": target["input_sha256"]},
    ), exclusive=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    study = modes.add_parser("study")
    study.add_argument("--input", type=Path, required=True)
    transfer = modes.add_parser("transfer")
    for name in ("source", "target", "ranking", "summary"):
        transfer.add_argument("--" + name, type=Path, required=True)
    for mode in (study, transfer):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "study":
        export_study(args.input, args.out)
    else:
        export_transfer(args)
