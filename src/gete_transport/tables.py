"""Rebuild Tables S1–S6 and supporting data from archived numerical outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from gete_transport.estimators import hnemd, positive_integral, tensor_row
from gete_transport.io import (
    ALL_TEMPERATURES,
    IMPOSED,
    TEMPERATURES,
    native_kappa_path,
    read_csv,
    write_csv,
)
from gete_transport.paths import ROOT, output_dir


def native():
    return [
        tensor_row(
            t,
            hnemd(native_kappa_path(t, "para"), "para"),
            hnemd(native_kappa_path(t, "perp"), "perp"),
        )
        for t in ALL_TEMPERATURES
    ]


def fixed():
    rows = []
    for t, metric in sorted(list(IMPOSED) + [(t, "native_metric") for t in (550, 585, 650)]):
        paths = [
            native_kappa_path(t, d)
            if metric == "native_metric"
            else ROOT / f"data/fixed_metric/raw/{t}K/{metric}/{d}/kappa.out"
            for d in ("para", "perp")
        ]
        r = tensor_row(t, hnemd(paths[0], "para"), hnemd(paths[1], "perp"))
        rows.append(
            dict(
                temperature_K=t,
                metric=metric,
                source="native_HNEMD" if metric == "native_metric" else "imposed_metric_HNEMD",
                kappa_para=r["kappa_parallel_W_mK"],
                kappa_para_sem=r["kappa_parallel_sem"],
                kappa_perp=r["kappa_perpendicular_W_mK"],
                kappa_perp_sem=r["kappa_perpendicular_sem"],
                kappa_trace=r["kappa_trace_W_mK"],
                kappa_trace_sem=r["kappa_trace_sem"],
                anisotropy_ratio=r["anisotropy_ratio"],
                anisotropy_ratio_sem=r["anisotropy_ratio_sem"],
            )
        )
    return rows


def pjt_groups():
    for t, n in [(550, 3), (585, 6), (650, 3)]:
        yield (
            t,
            "native_metric",
            [ROOT / f"data/pjt/replicas/{t}K/traj_{i:02d}" for i in range(1, n + 1)],
        )
    for t, metric in IMPOSED:
        yield (
            t,
            metric,
            [
                ROOT / f"data/fixed_metric/pjt_replicas/{t}K/{metric}/traj_{i:02d}"
                for i in range(1, 4)
            ],
        )


def pjt():
    grouped, replicas = [], []
    keys = [
        "mean_local_pjt_A",
        "mean_collective_order_ratio",
        "connected_relaxation_time_ps",
        "collective_relaxation_time_ps",
        "low_frequency_weight_0_0p5_THz",
    ]
    for t, metric, paths in pjt_groups():
        summaries = []
        for path in paths:
            s = json.loads(
                (
                    path / "summary.json"
                    if metric == "native_metric"
                    else path.with_suffix(".json")
                ).read_text()
            )
            c = np.genfromtxt(path / "correlation.csv", delimiter=",", names=True)
            tau = positive_integral(c["time_ps"], c["C_collective_connected"])
            np.testing.assert_allclose(
                tau, s["collective_relaxation_time_ps"], rtol=1e-8, atol=1e-8
            )
            replicas.append(
                dict(
                    temperature_K=t,
                    metric=metric,
                    replica=s["replica"],
                    collective_tau_ps=tau,
                    collective_tau_capped_10ps_ps=positive_integral(
                        c["time_ps"], c["C_collective_connected"], cap=10
                    ),
                )
            )
            summaries.append(s)
        r = dict(temperature_K=t, metric=metric, n_replicas=len(summaries))
        for key in keys:
            x = np.array([s[key] for s in summaries])
            r[key] = float(x.mean())
            r[key + "_sem"] = float(x.std(ddof=1) / np.sqrt(len(x)))
        grouped.append(r)
    return grouped, replicas


def modal():
    rows, modes, bins = [], [], []
    edges = np.arange(-1.8, 5.6 + 0.10, 0.10)
    for t in TEMPERATURES:
        with np.load(ROOT / f"data/gkma/processed/{t}K/modal_results.npz", allow_pickle=False) as z:
            eig = np.fromfile(
                ROOT / f"simulations/gpumd/gkma/{t}K/eigenvector.in", dtype=np.float32, count=2058
            )
            f = np.sign(eig) * np.sqrt(np.abs(eig)) / (2 * np.pi)
            k = z["kappa_mode_total_xyz_mean"].mean(axis=1)
            values = z["kappa_total_scalar_values"]
            run = z["running_kappa_total_xyz_mean"].mean(axis=0)
            time = (
                np.arange(1, len(run) + 1)
                * json.loads(str(z["metadata_json"]))["sample_dt_fs"]
                / 1000
            )
            masks = [f < 0, (f >= 0) & (f < 2), f >= 2]
            sector = [float(k[m].sum()) for m in masks]
            rows.append(
                dict(
                    temperature_K=t,
                    kappa_negative_curvature_W_mK=sector[0],
                    kappa_0_to_2_THz_W_mK=sector[1],
                    kappa_2_THz_and_above_W_mK=sector[2],
                    kappa_gkma_total_W_mK=float(values.mean()),
                    kappa_gkma_sem=float(values.std(ddof=1) / np.sqrt(len(values))),
                    kappa_30_50ps_mean_W_mK=float(run[(time >= 30) & (time <= 50)].mean()),
                )
            )
            modes.extend(
                dict(
                    temperature_K=t,
                    mode_index_1based=i + 1,
                    signed_frequency_THz=float(f[i]),
                    kappa_mode_W_mK=float(k[i]),
                )
                for i in range(len(f))
            )
            density = np.histogram(f, bins=edges, weights=k)[0] / 0.10
            bins.extend(
                dict(
                    temperature_K=t,
                    signed_frequency_THz=float((edges[i] + edges[i + 1]) / 2),
                    kappa_density_W_mK_per_THz=float(v),
                )
                for i, v in enumerate(density)
            )
    return rows, modes, bins


def nep_pbe_response():
    """Table S6 at the 550 K metric, with the same 0.01 Å step for both models."""
    pbe = ROOT / "data/pbe_dft_check"
    shells = read_csv(ROOT / "data/static_pair_decomp/pair_shells.csv")
    pairs = read_csv(pbe / "dft_vs_nep_pairs.csv")
    first = {
        "NEP": {
            r["category"]: r
            for r in shells
            if r["cell"] == "550" and r["step_A"] == "0.01" and r["category"].startswith("1NN ")
        },
        "PBE": {
            r["group"]: r
            for r in pairs
            if r["model"] == "DFT_54_periodic"
            and r["step_A"] == "0.01"
            and r["group"].startswith("1NN ")
        },
    }
    # The two lowest ordered branches come from the commensurate cell. The
    # 54-atom interpolations and the one-axis half-step check are distinct rows.
    modes = sorted(
        (
            r
            for r in read_csv(pbe / "dft_vs_nep_q001_7.csv")
            if r["model"] == "DFT_14_commensurate" and r["q"] == "0,0,1/7"
        ),
        key=lambda r: int(r["branch"]),
    )
    if [r["branch"] for r in modes] != ["1", "2"]:
        raise ValueError("Expected two commensurate branches at (0,0,1)/7")

    models = {}
    for name, prefix in (("NEP", "NEP"), ("PBE", "DFT")):
        suffix = "_native_axis_mean" if name == "NEP" else ""
        model = {}
        for component, axis in (("longitudinal", "L"), ("transverse", "T")):
            key = f"delta_{component}{suffix}_eV_A2"
            values = {g: float(first[name]["1NN " + g][key]) for g in ("short", "long")}
            model[f"delta_k{axis}_eV_A2"] = values
            model[f"loss_to_gain_{axis}"] = abs(values["short"] / values["long"])
        model["branches"] = [
            dict(
                branch=int(r["branch"]),
                nu_550_THz=float(r[f"{prefix}_550_THz"]),
                nu_585_THz=float(r[f"{prefix}_585_THz"]),
                delta_lambda_meV_amu_A2=float(r[f"{prefix}_delta_meV_amu_A2"]),
            )
            for r in modes
        ]
        models[name] = model

    electronic = read_csv(pbe / "electronic_summary.csv")
    sites = {}
    for t in ("550", "585"):
        rows = [
            r for r in electronic if r["endpoint"] == f"cell-550-internal-{t}" and r["k"] == "24"
        ]
        (tensor,) = [r for r in rows if r["kind"] == "response"]
        site = {"min_cos2": float(modes[0][f"NEP_DFT_subspace_min_cos2_{t}"])}
        for key, field in (("Zstar_Ge_e", "Zstar_Ge"), ("epsilon_infinity", "epsilon")):
            site[key] = dict(
                axial=float(tensor[field + "_axis"]), basal=float(tensor[field + "_plane"])
            )
        bonds = [
            r
            for r in rows
            if r["kind"] == "bond" and r["basis"] == "sp" and r["grid"] == "grid-4001"
        ]
        for field in ("minus_ICOHP_eV", "ICOBI"):
            site[field] = {}
            for group in ("short", "long"):
                values = [float(r[field]) for r in bonds if r["group"] == "1NN " + group]
                if len(values) != 3:
                    raise ValueError(f"Expected three equivalent {group} bonds at {t} K sites")
                site[field][group] = float(np.mean(values))
        sites[t] = site
    return dict(metric_K=550, step_A=0.01, q="(0,0,1)/7", models=models, sites=sites)


def additional_tables(output):
    pjt_root = ROOT / "data/pjt"
    points = json.loads((pjt_root / "native_pjt_7temp_summary.json").read_text())["points"]
    result = []
    for point in points:
        t = point["temperature_K"]
        means = []
        for replica in sorted((pjt_root / "replicas" / f"{t}K").glob("traj_*")):
            series = replica / "order_timeseries.csv"
            if series.exists():
                array = np.genfromtxt(series, delimiter=",", names=True)
                means.append([array["mean_local_pjt_A"].mean(), array["order_ratio"].mean()])
            else:
                entry = json.loads((replica / "summary.json").read_text())
                means.append([entry["mean_local_pjt_A"], entry["mean_collective_order_ratio"]])
        mean = np.mean(means, axis=0)
        sem = np.std(means, axis=0, ddof=1) / np.sqrt(len(means))
        keys = ("mean_local_pjt_A", "mean_collective_order_ratio")
        np.testing.assert_allclose(mean, [point[k]["mean"] for k in keys], atol=1e-9, rtol=0)
        np.testing.assert_allclose(sem, [point[k]["sem"] for k in keys], atol=1e-9, rtol=0)
        result.append(
            dict(
                temperature_K=t,
                replicas=len(means),
                local_A=mean[0],
                local_sem_A=sem[0],
                order_ratio=mean[1],
                order_sem=sem[1],
            )
        )
    write_csv(output / "pjt_seven_temperatures.csv", result)

    modal_root = ROOT / "data/gkma"
    counts = read_csv(modal_root / "signed_frequency_counts.csv")
    for row in counts:
        t = row["temperature_K"]
        values = np.fromfile(
            ROOT / f"simulations/gpumd/gkma/{t}K/eigenvector.in", dtype="<f4", count=2058
        )
        nu = np.sign(values) * np.sqrt(np.abs(values)) / (2 * np.pi)
        assert len(nu) == int(row["basis_dimensions"])
        for threshold, field in [
            (0, "count_nu_lt_0"),
            (-0.01, "count_nu_lt_minus_0p01_THz"),
            (-0.2, "count_nu_lt_minus_0p2_THz"),
        ]:
            assert np.count_nonzero(nu < threshold) == int(row[field])
    write_csv(output / "table_s5_signed_frequency_counts.csv", counts)

    supplemental = ROOT / "data"
    direction = supplemental / "directional_gk"
    small = json.loads((direction / "native_summary.json").read_text())["by_cutoff_ps"]["50"]
    large = json.loads((direction / "large_cell_rtc_summary.json").read_text())["estimates"][
        "hann_50ps"
    ]
    (output / "table_s4_directional_gk.json").write_text(
        json.dumps({"686_atom_GKMA": small, "23040_atom_GK": large}, indent=2) + "\n"
    )
    bench = supplemental / "benchmark"
    gpu = json.loads((bench / "gpu_archive.json").read_text())
    cpu = json.loads((bench / "timing.json").read_text())
    for run in gpu["runs"]:
        run["production_wall_hours"] = run["production_wall_seconds"] / 3600
    (output / "table_s2_benchmark.json").write_text(
        json.dumps({"gpu_archive": gpu, "cpu_timing": cpu}, indent=2) + "\n"
    )


def rebuild(output):
    output = output_dir(output) / "tables"
    write_csv(output / "table_s1_tensor_transport.csv", native())
    write_csv(output / "fixed_metric_conductivity_sample_sem.csv", fixed())
    grouped, replicas = pjt()
    write_csv(output / "pjt_summary.csv", grouped)
    write_csv(output / "pjt_relaxation_sensitivity.csv", replicas)
    rows, modes, bins = modal()
    write_csv(output / "table_s3_modal_summary.csv", rows)
    write_csv(output / "modal_contributions.csv", modes)
    write_csv(output / "signed_frequency_density.csv", bins)
    from gete_transport.postprocess.vacf_centroids import rebuild as rebuild_centroids

    rebuild_centroids(output.parent)
    additional_tables(output)
    (output / "table_s6_nep_pbe_response.json").write_text(
        json.dumps(nep_pbe_response(), indent=2, allow_nan=False) + "\n"
    )
    print(f"Rebuilt tables: {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path)
    rebuild(p.parse_args().output_dir)


if __name__ == "__main__":
    main()
