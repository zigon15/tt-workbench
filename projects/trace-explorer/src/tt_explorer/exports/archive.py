"""Atomic, streaming ZIP writers for all Explorer exports."""

import csv
import json
from contextlib import contextmanager
from io import TextIOWrapper
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


@contextmanager
def archive_writer(destination):
    path = Path(destination)
    if path.suffix.lower() != ".zip":
        raise ValueError("Export filename must end in .zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            yield archive
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_csv(archive, name, rows, fields):
    with (
        archive.open(f"{name}.csv", "w", force_zip64=True) as raw,
        TextIOWrapper(raw, "utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            writer.writerow(
                encode(v) if isinstance(v, (tuple, list, dict)) else v
                for v in (row[k] for k in fields)
            )


def write_checks(archive, report, *, history=False):
    """Keep stable headers even for empty selections and missing gradients."""
    identity = "run model experiment variant run_id attempt " if history else ""
    metrics = "cosine_similarity norm_ratio sign_disagreement_pct"
    for name, columns in (
        (
            "checks",
            (
                "step phase tensor shape reference_shape dtype finite reference_finite max_abs "
                f"relative_l2 pass reason {metrics} gradient_quality gradient_reason "
                "probe module role local_reference elements mask_changes gate_errors mask_error_pct "
                "cpu_failure_reference cpu_new cpu_resolved cpu_persistent cpu_worsened cpu_unchanged"
            ),
        ),
        (
            "gradient_steps",
            f"step parameter_tensors {metrics} worst_tensor worst_cosine training_quality reason",
        ),
    ):
        fields = (identity + columns).split()
        rows = ({k: row.get(k) for k in fields} for row in report[name])
        write_csv(archive, name, rows, fields)
