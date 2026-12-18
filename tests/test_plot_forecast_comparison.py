import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from src.visualization.plot_results import ResultsPlotter  # noqa: E402


def _per_h(cutoffs, horizons, cols):
    rows = []
    for H in horizons:
        for c in cutoffs:
            ds = pd.date_range(c + pd.Timedelta(hours=1), periods=H, freq="h")
            frame = pd.DataFrame({"unique_id": "SYN", "H": H, "cutoff": c, "ds": ds})
            for name, value in cols.items():
                frame[name] = value + H / 1000
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _plotter(tmp_path):
    plotter = ResultsPlotter.__new__(ResultsPlotter)
    plotter.plots_dir = tmp_path / "plots"
    plotter.raw_dir, plotter.bronze_dir = tmp_path / "raw", tmp_path / "bronze"
    plotter.forecast_dirs = {k: tmp_path / k for k in ("arima", "deep_learning", "hybrid", "hybrid_blocks", "hybrid_hstep")}
    for d in [plotter.plots_dir, plotter.raw_dir, plotter.bronze_dir, *plotter.forecast_dirs.values()]:
        d.mkdir()
    return plotter


def test_comparison_uses_model_trained_for_each_h_and_pure_nhits(tmp_path, monkeypatch):
    plotter = _plotter(tmp_path)
    raw = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=24 * 20, freq="h")})
    raw["OT"] = 10 + np.sin(np.arange(len(raw)) / 4)
    raw.to_csv(plotter.bronze_dir / "SYN.csv", index=False)
    cutoffs = list(pd.date_range("2021-01-08", periods=4, freq="D"))

    _per_h(cutoffs, [48], {"ARIMA": 10.0}).drop(columns="H").to_csv(
        plotter.forecast_dirs["arima"] / "SYN_arima_rolling.csv", index=False
    )
    # No arquivo do híbrido, NHITS é a previsão do resíduo (0,5): não pode ir para o gráfico como N-HiTS
    _per_h(cutoffs, [24, 48], {"ARIMA": 10.0, "NHITS": 0.5, "Hybrid_ARIMA_NHITS": 10.5}).to_csv(
        plotter.forecast_dirs["hybrid"] / "SYN_hybrid_rolling.csv", index=False
    )
    _per_h(cutoffs, [24, 48], {"NHITS": 9.0}).to_csv(
        plotter.forecast_dirs["deep_learning"] / "SYN_deep_nhits_rolling.csv", index=False
    )
    _per_h(cutoffs, [24, 48], {"Hybrid_ARIMA_NHITS_hstep": 10.2}).to_csv(
        plotter.forecast_dirs["hybrid_hstep"] / "SYN_hybrid_hstep_rolling.csv", index=False
    )

    plotted = {}
    import matplotlib.axes

    original = matplotlib.axes.Axes.plot

    def spy(self, x, y, *args, **kwargs):
        if kwargs.get("label"):
            plotted.setdefault(kwargs["label"], []).append((len(x), float(np.asarray(y)[0])))
        return original(self, x, y, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", spy)
    written = plotter.plot_forecast_comparison("SYN", horizons=[24, 48], windows="auto")

    names = sorted(p.relative_to(plotter.plots_dir).as_posix() for p in written)
    assert names == sorted(
        f"comparacao_previsoes/SYN/SYN_H{h}_{hyb}.{e}"
        for h in (24, 48) for hyb in ("hibrido_aditivo", "hibrido_erro_h") for e in ("pdf", "png")
    )
    assert all(p.stat().st_size > 0 for p in written)
    # Uma figura por híbrido: Real, ARIMA e N-HiTS em todas (3 janelas x 2 H x 2 híbridos), cada híbrido só na sua
    assert set(plotted) == {"Real", "ARIMA", "N-HiTS", "Híbrido (ARIMA + N-HiTS)", "Híbrido erro de h passos"}
    assert all(len(plotted[k]) == 12 for k in ("Real", "ARIMA", "N-HiTS"))
    assert len(plotted["Híbrido (ARIMA + N-HiTS)"]) == len(plotted["Híbrido erro de h passos"]) == 6
    assert {round(y, 3) for _, y in plotted["N-HiTS"]} == {9.024, 9.048}  # rede pura, modelo do próprio H
    assert {n for n, _ in plotted["ARIMA"]} == {24, 48}  # ARIMA (um modelo só) cortado em h passos


def test_select_windows():
    assert ResultsPlotter._select_windows(list(range(10)), "auto") == [0, 5, 9]
    assert ResultsPlotter._select_windows(list(range(10)), [0, -1]) == [0, 9]
    assert ResultsPlotter._select_windows(list(range(1)), "auto") == [0]


def test_plot_experimental_flow_writes_pdf(tmp_path):
    import yaml

    plotter = ResultsPlotter.__new__(ResultsPlotter)
    with open(BASE_DIR / "config" / "main_config.yaml", "r", encoding="utf-8") as f:
        plotter.config = yaml.safe_load(f)
    saved = plotter.plot_experimental_flow(output_dir=tmp_path, formats=("pdf",))
    pdf = tmp_path / "fig_met_fluxo.pdf"
    assert saved == [pdf]
    assert pdf.exists() and pdf.stat().st_size > 0
    assert pdf.read_bytes().startswith(b"%PDF")
