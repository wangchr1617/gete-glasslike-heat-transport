"""Exercise public commands and check the scientific archive."""

import csv
import json
import os
import re
import subprocess
import sys
from ast import literal_eval
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from PIL import Image

from gete_transport.io import sha256
from gete_transport.paths import ROOT, guard_output
from gete_transport.reproduce_figures import FIGURES

STATIC = ROOT / "data/static_pair_decomp"
PBE = ROOT / "data/pbe_dft_check"
VASP = ROOT / "simulations/vasp_pbe_check"


def run_cli(*args):
    return subprocess.check_output(
        [sys.executable, "-m", "gete_transport", *map(str, args)],
        cwd=ROOT,
        text=True,
    )


def test_archive_integrity():
    entries = (ROOT / "data/checksums.sha256").read_text().splitlines()
    assert len(entries) == 722
    indexed = {path for _, path in (entry.split("  ", 1) for entry in entries)}
    assert len(indexed) == len(entries)
    for directory in ("data", "figures"):
        archived = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / directory).rglob("*")
            if p.is_file() and p.name != "checksums.sha256" and not p.name.startswith(".")
        }
        assert archived == {p for p in indexed if p.startswith(directory + "/")}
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
        "static_pair_decomp",
        "pbe_dft_check",
    }
    assert topics == {p.name for p in (ROOT / "data").iterdir() if p.is_dir()}
    assert len(list((ROOT / "data/hnemd/raw").glob("*K/*/kappa.out"))) == 34
    expected = {f"fig_{i:02d}.png" for i in range(1, 5)} | {
        f"fig_s{i:02d}.png" for i in range(1, 14)
    }
    assert {p.name for p in (ROOT / "figures").glob("fig_*.png")} == expected
    for filename in expected:
        with Image.open(ROOT / "figures" / filename) as image:
            assert image.format == "PNG"
            np.testing.assert_allclose(image.info["dpi"], [600, 600], atol=0.01)
            image.verify()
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


@pytest.fixture(scope="module")
def rebuilt_tables(tmp_path_factory):
    destination = tmp_path_factory.mktemp("rebuild")
    run_cli("tables", "--output-dir", destination)
    return destination / "tables"


def test_rebuild_tables(rebuilt_tables):
    output = rebuilt_tables
    for output_name, archive in [
        ("table_s1_tensor_transport.csv", "data/hnemd/tensor_transport.csv"),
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
    generated = rows(output / "table_s3_modal_summary.csv")
    expected = rows(ROOT / "data/gkma/modal_summary.csv")
    compare_rows(generated, expected, set(generated[0]) & set(expected[0]))
    assert rows(output / "table_s5_signed_frequency_counts.csv") == rows(
        ROOT / "data/gkma/signed_frequency_counts.csv"
    )
    benchmark = json.loads((output / "table_s2_benchmark.json").read_text())
    gpu = benchmark["gpu_archive"]["runs"]
    assert sorted(round(r["production_wall_hours"], 1) for r in gpu) == [17.8, 25.9]
    assert [round(r["ns_day"], 2) for r in gpu] == [8.90, 13.58]
    assert round(benchmark["cpu_timing"]["ns_day"], 2) == 6.43
    directional = json.loads((output / "table_s4_directional_gk.json").read_text())
    assert (
        directional["686_atom_GKMA"]
        == json.loads((ROOT / "data/directional_gk/native_summary.json").read_text())[
            "by_cutoff_ps"
        ]["50"]
    )
    assert (
        directional["23040_atom_GK"]
        == json.loads((ROOT / "data/directional_gk/large_cell_rtc_summary.json").read_text())[
            "estimates"
        ]["hann_50ps"]
    )
    assert len(list(output.iterdir())) == 13
    assert sorted(p.name[:8] for p in output.glob("table_s*")) == [
        f"table_s{i}" for i in range(1, 7)
    ]


def test_table_s6(rebuilt_tables):
    table = json.loads((rebuilt_tables / "table_s6_nep_pbe_response.json").read_text())
    assert (table["metric_K"], table["step_A"], table["q"]) == (550, 0.01, "(0,0,1)/7")
    summary = json.loads((PBE / "summary.json").read_text())
    pairs = rows(PBE / "dft_vs_nep_pairs.csv")
    direct = [r for r in rows(PBE / "commensurate_q7_spectra.csv") if r["q"] == "0,0,1/7"]
    assert [r["branch"] for r in direct] == ["1", "2"]
    # Cross-check the static shells against the independent paired export.
    for name, model, prefix in [("NEP", "NEP_686", "NEP"), ("PBE", "DFT_54_periodic", "DFT")]:
        result = table["models"][name]
        for axis, component in [("L", "longitudinal"), ("T", "transverse")]:
            expected = {
                r["group"].split()[1]: float(r[f"delta_{component}_eV_A2"])
                for r in pairs
                if r["step_A"] == "0.01" and r["model"] == model and r["group"].startswith("1NN ")
            }
            assert result[f"delta_k{axis}_eV_A2"] == pytest.approx(expected, abs=1e-14, rel=0)
            ratio = abs(expected["short"] / expected["long"])
            assert result[f"loss_to_gain_{axis}"] == pytest.approx(ratio, abs=1e-14, rel=0)
            if name == "PBE":
                archived = summary["1NN_signed_changes_and_ratios"][f"h0.01_{component}"]
                assert result[f"loss_to_gain_{axis}"] == archived["short_to_long_ratio_abs"]
        for branch, reference in zip(result["branches"], direct, strict=True):
            assert branch == {
                "branch": int(reference["branch"]),
                "nu_550_THz": float(reference[f"{prefix}_550_THz"]),
                "nu_585_THz": float(reference[f"{prefix}_585_THz"]),
                "delta_lambda_meV_amu_A2": float(reference[f"{prefix}_delta_meV_amu_A2"]),
            }

    tensors = rows(PBE / "electronic_summary.csv")
    averages = summary["LOBSTER_fine_grid_endpoint_deltas"]["24"]["sp"]
    for index, t in enumerate(("550", "585")):
        site = table["sites"][t]
        assert site["min_cos2"] == float(direct[0][f"NEP_DFT_subspace_min_cos2_{t}"])
        (tensor,) = [
            r
            for r in tensors
            if r["endpoint"].endswith(t) and r["kind"] == "response" and r["k"] == "24"
        ]
        for key, field in (("Zstar_Ge_e", "Zstar_Ge"), ("epsilon_infinity", "epsilon")):
            assert site[key] == dict(
                axial=float(tensor[field + "_axis"]), basal=float(tensor[field + "_plane"])
            )
        for group in ("short", "long"):
            assert [site[key][group] for key in ("minus_ICOHP_eV", "ICOBI")] == averages[
                "1NN " + group
            ]["means_by_endpoint"][index]


def test_static_substitutions_and_cutoff():
    swaps = {
        (r["step_A"], r["cell"], r["group"], r["experiment"]): r
        for r in rows(STATIC / "forward_leaveoneout.csv")
        if r["group_kind"] == "aggregate"
    }
    ranks = {
        (r["step_A"], r["cell"], r["internal"], float(r["cutoff_A"])): int(r["rank_0.20THz"])
        for r in rows(STATIC / "rcut_scan.csv")
        if r["experiment"] == "cumulative"
    }
    for h in ("0.005", "0.01"):
        for metric in ("550", "585"):
            field = "second_(0, 0, 1)_THz"
            assert float(swaps[h, metric, "1NN short", "forward"][field]) < 0
            assert float(swaps[h, metric, "1NN short", "leave_one_out"][field]) > 0
            combined = swaps[h, metric, "1NN combined", "forward"]
            assert round(100 * float(combined["overlap_0.20THz"]), 1) == 99.4
            for site in ("550", "585"):
                assert ranks[h, metric, site, 7.5] == ranks[h, metric, site, 8.0]


def test_commensurate_modes():
    # Recompute the two signed PBE frequencies from the complex 6 x 6 matrices.
    direct = [r for r in rows(PBE / "commensurate_q7_spectra.csv") if r["q"] == "0,0,1/7"]
    factor = 1000 / (10.180505772308774 * 2 * np.pi)
    with np.load(PBE / "dft_dynamical_and_ifc_matrices.npz", allow_pickle=False) as matrices:
        assert len(matrices.files) == 16
        for key in matrices.files:
            assert np.isfinite(matrices[key]).all()
        for t in ("550", "585"):
            matrix = matrices[f"q7_D_n1_internal{t}"]
            np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
            eigenvalues = np.linalg.eigvalsh(matrix)[:2]
            frequency = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * factor
            np.testing.assert_allclose(
                1000 * eigenvalues,
                [float(r[f"DFT_{t}_meV_amu_A2"]) for r in direct],
                atol=1e-12,
                rtol=0,
            )
            np.testing.assert_allclose(
                frequency, [float(r[f"DFT_{t}_THz"]) for r in direct], atol=1e-12, rtol=0
            )
    (q,) = [
        r
        for r in rows(STATIC / "q_modes.csv")
        if r["q"] == "(0, 0, 1)" and r["cell"] == "550" and r["step_A"] == "0.01"
    ]
    for t in ("550", "585"):
        np.testing.assert_allclose(
            literal_eval(q[f"frequency{t}_THz"])[:2],
            [float(r[f"NEP_{t}_THz"]) for r in direct],
            atol=1e-12,
            rtol=0,
        )


def test_pbe_pair_projections():
    """Recover both stiffness components directly from the periodic 54-atom blocks."""
    manifest = json.loads((PBE / "manifest.json").read_text())
    pairs = rows(PBE / "dft_vs_nep_pairs.csv")
    axes = np.eye(3, dtype=int)
    # The three short Ge–Te translations are the primitive unit shifts.
    # Their opposing long bonds use the complementary pairs of shifts.
    translations = {"1NN short": axes, "1NN long": 1 - axes}
    with np.load(PBE / "dft_dynamical_and_ifc_matrices.npz", allow_pickle=False) as matrices:
        for t in ("550", "585"):
            ge, te = np.array(manifest["endpoints"][f"cell-550-internal-{t}"]["basis"])
            for row in pairs:
                if row["model"] != "DFT_54_periodic" or row["group"] not in translations:
                    continue
                blocks = matrices[f"fc3_h{row['step_A']}_internal{t}"]
                projections = []
                for shift in translations[row["group"]]:
                    bond = (te + shift - ge) @ manifest["cell"]
                    distance = np.linalg.norm(bond)
                    n = bond / distance
                    phi = blocks[tuple(shift)][:3, 3:]
                    longitudinal = -n @ phi @ n
                    transverse = (-np.trace(phi) - longitudinal) / 2
                    projections.append([distance, longitudinal, transverse])
                expected = [
                    float(row[field])
                    for field in (
                        f"distance_{t}_A",
                        f"longitudinal_{t}_eV_A2",
                        f"transverse_{t}_eV_A2",
                    )
                ]
                np.testing.assert_allclose(
                    np.mean(projections, axis=0), expected, atol=1e-12, rtol=0
                )


def test_primitive_tensor_projections():
    axis = np.array(json.loads((PBE / "manifest.json").read_text())["polar_axis"])
    tensors = [
        r
        for r in rows(PBE / "electronic_summary.csv")
        if r["kind"] == "response" and r["k"] in ("20", "24")
    ]
    assert len(tensors) == 4
    for row in tensors:
        ge = np.array(json.loads(row["born"]))[0]
        epsilon = np.array(json.loads(row["epsilon"]))
        for field, matrix in (("Zstar_Ge", ge), ("epsilon", epsilon)):
            axial = axis @ matrix @ axis
            basal = (np.trace(matrix) - axial) / 2
            np.testing.assert_allclose(
                [axial, basal],
                [float(row[field + "_axis"]), float(row[field + "_plane"])],
                atol=1e-12,
                rtol=0,
            )


def test_vasp_inputs():
    manifest = json.loads((PBE / "manifest.json").read_text())
    tasks = manifest["tasks"]
    assert {k: len(v) for k, v in tasks.items()} == {"fc3": 32, "q7": 32, "elec": 16}
    cases = {case for group in tasks.values() for case in group}
    assert len(cases) == 80
    expected = {"geometry/550.xyz", "geometry/585.xyz"}
    for case in cases:
        base = VASP / "cases" / case
        expected.update(
            f"cases/{case}/{name}" for name in ("INCAR", "KPOINTS", "POSCAR", "case.json")
        )
        config = json.loads((base / "case.json").read_text())
        poscar = (base / "POSCAR").read_text().splitlines()
        assert poscar[5].split() == ["Ge", "Te"]
        atoms = {"fc3": 54, "q7": 14, "response": 2, "bond": 2}[config["kind"]]
        assert sum(map(int, poscar[6].split())) == len(poscar) - 8 == atoms
        kpoints = (base / "KPOINTS").read_text().splitlines()
        assert kpoints[2] == "Gamma" and list(map(int, kpoints[3].split())) == config["mesh"]
        cell = np.array(manifest["cell"])
        endpoint = manifest["endpoints"][case.split("/")[0]]
        shape = config.get("shape", [1, 1, 1])
        np.testing.assert_allclose(
            np.loadtxt(poscar[2:5]), np.diag(shape) @ cell, atol=1e-13, rtol=0
        )
        shifts = np.indices(shape).reshape(3, -1).T
        coords = (np.array(endpoint["basis"])[:, None, :] + shifts).reshape(-1, 3) @ cell
        if "displacement_A" in config:
            delta = config["sign"] * config["h"] * np.array(config["direction"])
            np.testing.assert_allclose(delta, config["displacement_A"], atol=1e-15)
            coords[config["site"] * len(shifts)] += delta
        np.testing.assert_allclose(np.loadtxt(poscar[8:]), coords, atol=1e-13, rtol=0)
        if case.endswith("-sp"):
            for n in (2001, 4001):
                name = f"cases/{case}/grid-{n}/lobsterin"
                expected.add(name)
                assert f"COHPsteps {n}" in (VASP / name).read_text()
    # This allowlist also excludes potential datasets, wave functions and batch scripts.
    assert len(expected) == 330
    assert expected == set(manifest["input_sha256"])
    assert expected | {"README.md"} == {
        p.relative_to(VASP).as_posix() for p in VASP.rglob("*") if p.is_file()
    }
    for name, digest in manifest["input_sha256"].items():
        assert sha256(VASP / name) == digest
    for name, digest in json.loads((STATIC / "summary.json").read_text())[
        "geometry_sha256"
    ].items():
        assert sha256(ROOT / name) == digest


def test_response_archive_is_portable():
    private = re.compile(
        r"/(?:Users|home|private|tmp|scratch|work)/|\b(?:mu|cu|gpu|node)\d+\b|"
        r"\d{5,}\.[a-z]+\d+|[-_]ICME\b|\b(?:pbs|scheduler|job_id|lobster_job_id)\b|shc[-_]",
        re.I,
    )
    assert not list(STATIC.rglob("*.npz"))
    for directory in (VASP, PBE, STATIC):
        for path in directory.rglob("*"):
            assert not path.is_symlink()
            if path.is_file() and path.suffix != ".npz":
                assert not private.search(path.read_text()), path
    for r in rows(PBE / "electronic_summary.csv"):
        assert r["kind"] == "response" or (r["kind"] == "bond" and r["basis"] == "sp")


def test_revision_figures(tmp_path):
    assert list(FIGURES) == [
        "1",
        "2",
        "3",
        "4",
        "S1",
        "S3",
        "S4",
        "S6",
        "S7",
        "S8",
        "S10",
        "S11",
        "S12",
        "S13",
    ]
    run_cli("figures", "--only", "S10", "S11", "S12", "S13", "--output-dir", tmp_path)
    figures = tmp_path / "figures"
    names = [
        "fig_s10_static_pairs",
        "fig_s11_pbe_response",
        "fig_s12_modal_descriptors",
        "fig_s13_phonon_participation",
    ]
    assert {p.stem for p in figures.glob("*.png")} == set(names)
    for i, name in enumerate(names, 10):
        with (
            Image.open(figures / f"{name}.png") as image,
            Image.open(ROOT / f"figures/fig_s{i}.png") as ref,
        ):
            np.testing.assert_allclose(image.info["dpi"], [600, 600], atol=0.01)
            # Tight bounding boxes vary slightly with the available fonts.
            np.testing.assert_allclose(image.size, ref.size, rtol=0 if i < 12 else 0.03)
            image.verify()
    counts = json.loads((figures / "fig_s12_retention_counts.json").read_text())
    assert len(counts["group_velocity"]) == 9 and len(counts["linewidth"]) == 6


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


def test_manuscript_index(rebuilt_tables):
    readme = (ROOT / "README.md").read_text()
    figures = re.findall(r"^\| Fig\. (S?\d+) \| (.*) \|$", readme, re.M)
    assert [label for label, _ in figures] == [str(i) for i in range(1, 5)] + [
        f"S{i}" for i in range(1, 14)
    ]
    for label, workflow in figures:
        if label in FIGURES:
            assert f"`--only {label}`" in workflow
        else:
            assert "OVITO" in workflow
    for number in range(1, 7):
        (output,) = rebuilt_tables.glob(f"table_s{number}_*")
        (row,) = [line for line in readme.splitlines() if line.startswith(f"| Table S{number} |")]
        assert f"`{output.name}`" in row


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
            if parsed.scheme or parsed.netloc:
                continue
            target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            assert target.is_relative_to(ROOT) and target.exists(), (path.name, link)
            if parsed.fragment:
                headers = re.findall(r"^#{1,6} +(.+)$", target.read_text(), re.M)
                anchors = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headers}
                assert unquote(parsed.fragment) in anchors, (path.name, link)
    for path in (ROOT / "src").rglob("*.py"):
        assert not re.search(r"[\u3400-\u9fff]" + "|/U" + "sers/", path.read_text()), path
