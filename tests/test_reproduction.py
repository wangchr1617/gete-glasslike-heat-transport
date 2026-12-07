"""Exercise public commands and check the scientific archive."""

import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest

from gete_transport.io import sha256
from gete_transport.paths import ROOT, guard_output


def run_cli(*args):
    return subprocess.check_output(
        [sys.executable, "-m", "gete_transport", *map(str, args)],
        cwd=ROOT,
        text=True,
    )


def test_archive_integrity():
    entries = (ROOT / "data/checksums.sha256").read_text().splitlines()
    assert len(entries) == 704
    for entry in entries:
        expected, path = entry.split("  ", maxsplit=1)
        assert sha256(ROOT / path) == expected, path
    topics = {
        "hnemd",
        "pjt",
        "fixed_metric",
        "gkma",
        "vacf",
        "force_constants",
        "displacement_spectra",
        "directional_gk",
        "reprojection",
        "benchmark",
        "structures",
        "legacy",
    }
    assert topics <= {p.name for p in (ROOT / "data").iterdir() if p.is_dir()}
    assert len(list((ROOT / "data/hnemd/raw").glob("*K/*/kappa.out"))) == 34
    assert len(list((ROOT / "figures").glob("fig_*.png"))) == 15
    assert not any(p.name[:2].isdigit() for p in ROOT.iterdir() if p.is_dir())
    assert not (ROOT / ("minimal_" + "reproduction")).exists()


@pytest.mark.parametrize("directory", ["data", "simulations", "figures"])
def test_archive_is_not_an_output_directory(directory):
    with pytest.raises(ValueError, match="outputs/"):
        guard_output(ROOT / directory / "generated.csv")


def compare_rows(generated, expected, fields):
    assert len(generated) == len(expected)
    for actual, reference in zip(generated, expected, strict=True):
        for field in fields:
            value = reference[field]
            if field in {"temperature_K", "n_replicas", "basis_dimensions", "metric", "source"}:
                assert actual[field] == value
            else:
                np.testing.assert_allclose(
                    float(actual[field]),
                    float(value),
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=field,
                )


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_rebuild_tables(tmp_path):
    run_cli("tables", "--output-dir", tmp_path)
    output = tmp_path / "tables"
    for output_name, archive in [
        ("tensor_transport.csv", "data/hnemd/tensor_transport.csv"),
        (
            "fixed_metric_conductivity_sample_sem.csv",
            "data/fixed_metric/fixed_metric_conductivity_sample_sem.csv",
        ),
    ]:
        generated = rows(output / output_name)
        expected = rows(ROOT / archive)
        assert list(generated[0]) == list(expected[0])
        compare_rows(generated, expected, expected[0])
    generated = rows(output / "pjt_summary.csv")
    expected = rows(ROOT / "data/pjt/native_pjt_summary.csv")
    compare_rows([r for r in generated if r["metric"] == "native_metric"], expected, expected[0])
    generated = rows(output / "modal_summary.csv")
    expected = rows(ROOT / "data/gkma/modal_summary.csv")
    compare_rows(generated, expected, set(generated[0]) & set(expected[0]))
    assert rows(output / "table_s3_signed_frequency_counts.csv") == rows(
        ROOT / "data/gkma/signed_frequency_counts.csv"
    )
    assert len(list(output.iterdir())) == 12


def test_prepare_case_cli(tmp_path):
    cases = run_cli("prepare-case", "--list").splitlines()
    assert len(cases) == len(set(cases)) == 219
    assert {p.split("/")[0] for p in cases} == {"A", "B", "C", "D", "VACF"}
    for case in ("B/570K/traj_01", "D/585K/traj_01"):
        run_cli("prepare-case", "--case", case, "--output-dir", tmp_path)
        destination = tmp_path / case
        sources = json.loads((destination / "input_sources.json").read_text())
        expect = {"run.in", "model.xyz", "nep.txt"}
        if case.startswith("D/"):
            expect.add("eigenvector.in")
        assert sources.keys() == expect
        for name, source in sources.items():
            assert sha256(destination / name) == sha256(ROOT / source["source"]) == source["sha256"]
        potential = re.search(r"^potential\s+(\S+)", (destination / "run.in").read_text(), re.M)
        assert potential and (destination / potential[1]).is_file()


def test_benchmark_cell(tmp_path):
    measured = json.loads(run_cli("prepare-box", "--output-dir", tmp_path))
    expected = json.loads((ROOT / "data/benchmark/box.json").read_text())
    assert measured["source_sha256"] == expected["source_sha256"]
    assert measured["data_sha256"] == expected["data_sha256"]
    assert sha256(tmp_path / "computational_benchmark/model.data") == expected["data_sha256"]
    assert measured["species"] == expected["species"]


def test_plot_signed_frequencies(tmp_path):
    run_cli("figures", "--only", "S6", "--output-dir", tmp_path)
    figures = tmp_path / "figures"
    assert {path.name for path in figures.iterdir()} == {"fig_s06_signed_frequencies.png"}
    image = (figures / "fig_s06_signed_frequencies.png").read_bytes()
    assert image.startswith(b"\x89PNG\r\n\x1a\n") and len(image) > 64


def public_markdown():
    generated = {"outputs", "build", "dist", "__pycache__", "venv"}
    for directory, children, filenames in os.walk(ROOT):
        children[:] = [
            name for name in children if not name.startswith(".") and name not in generated
        ]
        for name in filenames:
            if name.endswith(".md"):
                yield Path(directory) / name


def test_public_documentation():
    stale = re.compile(
        r"(?:0[1-5]_(?:[A-D]_\w+|supplemental)|S[1-5]_(?:hnemd_convergence|vacf|"
        r"effective_modes|gkma_convergence|figures)|minimal_" + r"reproduction)/"
    )
    for path in public_markdown():
        text = path.read_text()
        assert not re.search(r"[\u3400-\u9fff]", text), path.relative_to(ROOT)
        assert not (match := stale.search(text)), (path.relative_to(ROOT), match[0])
        for link in re.findall(r"\]\(([^ )]+)\)", text):
            parsed = urlsplit(link)
            if not parsed.scheme and not parsed.netloc and parsed.path:
                assert (path.parent / unquote(parsed.path)).exists(), (path.name, link)
    for path in (ROOT / "src").rglob("*.py"):
        assert not re.search(r"[\u3400-\u9fff]" + "|/U" + "sers/", path.read_text()), path
