import json
import logging
import warnings

import numpy as np
import optuna
import pandas as pd
import pytest

from src.metrics.check_outputs import missing_for_dataset
from src.models import hpo
from src.models.deep_profile import (
    HPO_MODEL_KEYS,
    build_models,
    hpo_best_path,
    load_deep_config,
    load_hpo_config,
    load_tuned,
    tuned_input_size,
)

warnings.filterwarnings("ignore")
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning").setLevel(logging.ERROR)
optuna.logging.set_verbosity(optuna.logging.ERROR)

H = 24
INFO = {
    "date_column": "date",
    "target_column": "OT",
    "freq": "h",
    "seasonal_period": 24,
    "forecast_horizon": [12, 24],
    "max_horizon": H,
    "train_size": 480,
    "rolling": {"val_size": 96, "test_size": 192, "step_size": 48},
}
QUIET = {"enable_progress_bar": False, "logger": False, "enable_model_summary": False, "enable_checkpointing": False}


def _config(tmp_path, **hpo_over):
    base = {
        "results_dir": str(tmp_path), "trial_max_steps": 5, "n_trials": 3, "n_trials_by_model": {},
        "horizon_mode": "per_horizon", "horizon_mode_by_model": {}, "reeval": {"top_k": 2, "seeds": [3]},
    }
    return {
        "random_seed": 7,
        "compute": {"accelerator": "cpu", "devices": 1},
        "hybrid_hstep": {"enabled": False},
        "hpo": {**base, **hpo_over},
    }


@pytest.fixture
def csv_info(tmp_path):
    n = 24 * 35
    t = np.arange(n)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24) + 0.005 * t
    path = tmp_path / "syn.csv"
    pd.DataFrame({"date": pd.date_range("2021-01-01", periods=n, freq="h"), "OT": y}).to_csv(path, index=False)
    return {**INFO, "path": str(path)}


def _frame(csv_info):
    df = pd.read_csv(csv_info["path"]).rename(columns={"date": "ds", "OT": "y"})
    return df.assign(unique_id="SYN", ds=lambda d: pd.to_datetime(d["ds"]))


# ----------------------------------------------------------------------------
# Configuração e espaço de busca
# ----------------------------------------------------------------------------
def test_hpo_config_padroes_e_validacao():
    cfg = load_hpo_config({})  # tudo vem do main_config.yaml
    assert cfg["enabled"] is True and cfg["use_tuned"] is True and cfg["n_trials"] == 40
    assert load_hpo_config({"hpo": {"enabled": False}})["enabled"] is False
    assert cfg["horizon_mode"] == "per_horizon" and cfg["horizon_mode_by_model"] == {"Informer": "mean"}
    assert cfg["sampler"]["multivariate"] is True and cfg["nhits_res_criterion"] == "additive"
    assert load_hpo_config({"hpo": {"n_trials_by_model": {"MLP": 5}}})["n_trials_by_model"] == {"Informer": 20, "HSTEP": 25, "MLP": 5}
    for bad in ({"n_trials": 0}, {"n_trials_by_model": {"Inexistente": 3}}, {"horizon_mode": "todos"},
                {"horizon_mode_by_model": {"MLP": "x"}}, {"nhits_res_criterion": "outro"}):
        with pytest.raises(ValueError):
            load_hpo_config({"hpo": bad})


@pytest.mark.parametrize("key", HPO_MODEL_KEYS)
def test_espaco_de_busca_gera_kwargs_validos(key):
    space = hpo.search_space(key, INFO)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(8):
        trial = study.ask()
        params = hpo.suggest_params(key, trial, space)
        assert params["input_size"] in space["input_size"]
        assert params["learning_rate"] > 0
        if hpo.BASE_MODEL[key] == "NHITS":
            assert len(params["n_pool_kernel_size"]) == 3 and len(params["n_freq_downsample"]) == 3
            assert ("max_steps" in params) == (key == "HSTEP")
        if key == "LSTM":
            assert params["inference_input_size"] == params["input_size"]
            if params["encoder_n_layers"] == 1:
                assert params["encoder_dropout"] == 0.0
        study.tell(trial, 0.0)


def test_espaco_por_frequencia_inclui_a_referencia():
    assert 168 in hpo.search_space("NHITS", {"freq": "h"})["input_size"]
    assert 672 in hpo.search_space("NHITS", {"freq": "15min"})["input_size"]
    assert max(hpo.search_space("Informer", {"freq": "10min"})["input_size"]) <= 432
    # um valor da referência fora da grade entra na lista (senão o enqueue_trial falharia)
    space = hpo.search_space("NHITS_RES", {"freq": "10min"}, {"input_size": 200, "mlp_width": 384})
    assert 200 in space["input_size"] and 384 in space["mlp_width"]


@pytest.mark.parametrize("key", HPO_MODEL_KEYS)
def test_tentativa_de_referencia_e_a_configuracao_atual(key):
    deep_cfg = load_deep_config({})
    residual = key in hpo.RESIDUAL_KEYS
    ref = hpo.reference_params(key, {}, deep_cfg, hybrid_input_size=96 if residual else None)
    space = hpo.search_space(key, INFO, ref)
    study = optuna.create_study()
    study.enqueue_trial(ref)
    params = hpo.suggest_params(key, study.ask(), space)
    assert params["input_size"] == (96 if residual else 336)
    base = hpo.BASE_MODEL[key]
    assert params["learning_rate"] == pytest.approx(deep_cfg["models"].get(base, {}).get("learning_rate", hpo.NF_DEFAULTS[base]["learning_rate"]))
    if base == "NHITS":  # padrões do NeuralForecast
        assert params["n_pool_kernel_size"] == [2, 2, 1] and params["n_freq_downsample"] == [4, 2, 1]
    if key == "HSTEP":
        assert params["max_steps"] == 1000


# ----------------------------------------------------------------------------
# Arquivos por horizonte e uso nos treinos finais
# ----------------------------------------------------------------------------
def test_load_tuned_e_input_size(tmp_path):
    cfg = _config(tmp_path)
    assert load_tuned(cfg, "SYN", "MLP") is None
    assert tuned_input_size(cfg, "SYN", "MLP", 336) == 336
    hpo_best_path(cfg, "SYN", "MLP").write_text(json.dumps({"params": {"input_size": 24, "learning_rate": 0.01}}))
    assert load_tuned(cfg, "SYN", "MLP")["params"]["input_size"] == 24
    assert tuned_input_size(cfg, "SYN", "MLP", 336) == 24
    assert load_tuned(cfg, None, "MLP") is None
    assert load_tuned({**cfg, "hpo": {**cfg["hpo"], "use_tuned": False}}, "SYN", "MLP") is None


def test_arquivo_do_horizonte_tem_prioridade(tmp_path):
    cfg = _config(tmp_path)
    hpo_best_path(cfg, "SYN", "MLP").write_text(json.dumps({"params": {"input_size": 24}}))
    hpo_best_path(cfg, "SYN", "MLP", 48).write_text(json.dumps({"params": {"input_size": 96}}))
    assert hpo_best_path(cfg, "SYN", "MLP", 48).name == "SYN_MLP_H48_best.json"
    assert tuned_input_size(cfg, "SYN", "MLP", 336, horizon=48) == 96
    assert tuned_input_size(cfg, "SYN", "MLP", 336, horizon=24) == 24  # sem arquivo do H: o geral
    assert tuned_input_size(cfg, "SYN", "MLP", 336) == 24


def test_build_models_aplica_hiperparametros_do_horizonte(tmp_path):
    cfg = _config(tmp_path)
    base = build_models(H, cfg, names=["MLP"], extra_kwargs=QUIET)["MLP"]
    assert base.input_size == 336
    hpo_best_path(cfg, "SYN", "MLP", H).write_text(
        json.dumps({"params": {"input_size": 48, "learning_rate": 0.005, "hidden_size": 128, "num_layers": 3}})
    )
    tuned = build_models(H, cfg, names=["MLP"], extra_kwargs=QUIET, dataset="SYN")["MLP"]
    assert tuned.input_size == 48 and tuned.hparams.learning_rate == 0.005 and tuned.hparams.hidden_size == 128
    # outro H, outro dataset e chamada sem dataset continuam com o perfil do YAML
    assert build_models(12, cfg, names=["MLP"], extra_kwargs=QUIET, dataset="SYN")["MLP"].input_size == 336
    assert build_models(H, cfg, names=["MLP"], extra_kwargs=QUIET, dataset="OUTRO")["MLP"].input_size == 336
    assert build_models(H, cfg, names=["MLP"], extra_kwargs=QUIET)["MLP"].input_size == 336


def test_rede_do_erro_h_usa_a_propria_busca_ou_a_dos_residuos(tmp_path):
    from src.models.hybrid_hstep_backtest import hstep_input_size, hstep_tuned_key

    cfg = _config(tmp_path)
    assert hstep_tuned_key(cfg, "SYN", H) == "NHITS_RES" and hstep_input_size(cfg, "SYN", H, 96) == 96
    hpo_best_path(cfg, "SYN", "NHITS_RES").write_text(json.dumps({"params": {"input_size": 336}}))
    assert hstep_input_size(cfg, "SYN", H, 96) == 336
    hpo_best_path(cfg, "SYN", "HSTEP", H).write_text(json.dumps({"params": {"input_size": 168, "max_steps": 500}}))
    assert hstep_tuned_key(cfg, "SYN", H) == "HSTEP" and hstep_input_size(cfg, "SYN", H, 96) == 168
    assert hstep_tuned_key(cfg, "SYN", 12) == "NHITS_RES"


# ----------------------------------------------------------------------------
# Plano de estudos e janelas de validação
# ----------------------------------------------------------------------------
def test_plano_de_estudos_por_modo():
    deep_cfg = load_deep_config({})
    cfg = load_hpo_config({})
    assert hpo.study_plan(INFO, deep_cfg, cfg, "MLP") == [("H12", [12], 12), ("H24", [24], 24)]
    assert hpo.study_plan(INFO, deep_cfg, cfg, "Informer") == [("Hmean-12-24", [12, 24], None)]  # padrão: mean
    single = {**cfg, "horizon_mode": "single"}
    assert hpo.study_plan(INFO, deep_cfg, single, "NHITS") == [("H24", [24], None)]
    custom = {**cfg, "horizon_mode": "mean", "mean_horizons": [24, 999]}
    assert hpo.study_plan(INFO, deep_cfg, custom, "MLP") == [("Hmean-24", [24], None)]


def test_tuning_horizon_cabe_na_validacao():
    deep_cfg = load_deep_config({})
    cfg = load_hpo_config({})
    assert hpo.tuning_horizon(INFO, deep_cfg, cfg) == 24  # meio de [12, 24]
    small = {**INFO, "rolling": {**INFO["rolling"], "val_size": 20}}
    assert hpo.tuning_horizon(small, deep_cfg, {**cfg, "tuning_horizon": 24}) == 12
    assert all(s + 24 <= INFO["train_size"] + INFO["rolling"]["val_size"] for s in hpo.validation_starts(INFO, 24))


def test_validacao_mais_densa_que_o_teste():
    cfg = load_hpo_config({})
    assert hpo.validation_step(INFO, cfg) == 24
    assert hpo.validation_step({**INFO, "freq": "D"}, cfg) == 48  # freq sem passo declarado: o do teste
    dense, test_like = hpo.validation_starts(INFO, 24, 24), hpo.validation_starts(INFO, 24)
    assert len(dense) > len(test_like) and set(test_like) <= set(dense)
    assert dense[-1] + 24 <= INFO["train_size"] + INFO["rolling"]["val_size"]


def test_previsao_em_lote_igual_a_uma_por_janela(csv_info):
    from neuralforecast import NeuralForecast
    from neuralforecast.models import MLP

    df = _frame(csv_info)
    nf = NeuralForecast(models=[MLP(h=H, input_size=48, max_steps=5, random_seed=1, **QUIET)], freq="h")
    nf.fit(df=df.iloc[:480])
    starts = hpo.validation_starts(INFO, H, 24)
    batch = hpo.predict_windows(nf, df, starts, 48, H, "MLP")
    for s in starts[:3]:
        one = nf.predict(df=df.iloc[s - 48 : s]).reset_index().sort_values("ds")["MLP"].to_numpy()
        np.testing.assert_allclose(batch[s], one, rtol=1e-5, atol=1e-6)


# ----------------------------------------------------------------------------
# Busca ponta a ponta
# ----------------------------------------------------------------------------
def test_tune_por_horizonte_grava_evidencia_e_retoma(tmp_path, csv_info):
    cfg = _config(tmp_path)
    hpo_best_path(cfg, "SYN", "MLP").write_text("{}")  # arquivo geral de uma execução antiga
    results = hpo.tune(cfg, "SYN", csv_info, "MLP", quiet=True)
    assert [r["file_horizon"] for r in results] == [12, 24]
    assert not hpo_best_path(cfg, "SYN", "MLP").exists()  # o antigo foi renomeado (não serve de recurso silencioso)
    assert (tmp_path / "SYN_MLP_best.superseded.json").exists()
    for h in (12, 24):
        saved = json.loads(hpo_best_path(cfg, "SYN", "MLP", h).read_text())
        assert (tmp_path / f"SYN_MLP_H{h}_v2_trials.csv").exists() and (tmp_path / f"SYN_MLP_H{h}_v2.db").exists()
        assert saved["n_trials_completed"] == 3 and saved["seed"] == 7 and saved["tuning_horizon"] == h
        assert saved["validation_windows"] == {str(h): len(hpo.validation_starts(INFO, h, 24))}
        assert "max_steps" not in saved["params"]  # o limite de passos da busca não vai para o treino final
        sel = saved["selection"]
        assert sel["chosen_trial"] == saved["best_trial"] and all(len(c["seed_values"]) == 1 for c in sel["candidates"])
        assert 0 in [c["trial"] for c in sel["candidates"]]  # a referência é sempre candidata
        trials = pd.read_csv(tmp_path / f"SYN_MLP_H{h}_v2_trials.csv")
        assert len(trials) == 3 and trials["state"].eq("COMPLETE").all() and f"user_attrs_mse_H{h}" in trials
    study = optuna.load_study(study_name="SYN_MLP_H24_v2", storage=f"sqlite:///{(tmp_path / 'SYN_MLP_H24_v2.db').as_posix()}")
    n_reeval = len(study.user_attrs["reeval"])
    again = hpo.tune(cfg, "SYN", csv_info, "MLP", quiet=True)  # retomada: nada a rodar nem a reavaliar
    assert again[1]["n_trials_completed"] == 3 and again[1]["best_value"] == results[1]["best_value"]
    study = optuna.load_study(study_name="SYN_MLP_H24_v2", storage=f"sqlite:///{(tmp_path / 'SYN_MLP_H24_v2.db').as_posix()}")
    assert len(study.user_attrs["reeval"]) == n_reeval


def test_tune_modo_media_e_relativo_a_referencia(tmp_path, csv_info):
    cfg = _config(tmp_path, horizon_mode="mean", reeval={"top_k": 1, "seeds": []})
    hpo_best_path(cfg, "SYN", "MLP", 12).write_text("{}")  # de uma busca por horizonte anterior
    (result,) = hpo.tune(cfg, "SYN", csv_info, "MLP", quiet=True)
    assert result["tuning_horizons"] == [12, 24] and result["file_horizon"] is None
    assert result["reference_value"] == pytest.approx(1.0)  # a referência vale 1 por construção
    assert hpo_best_path(cfg, "SYN", "MLP").exists() and not hpo_best_path(cfg, "SYN", "MLP", 12).exists()
    assert "média sobre H=[12, 24]" in result["criterion"]


def test_busca_nao_depende_do_bloco_de_teste(tmp_path, csv_info):
    """Trocar os dados do teste por lixo não altera o MSE de validação de uma configuração fixa."""
    cfg = _config(tmp_path)
    df = _frame(csv_info)
    params = {"input_size": 48, "learning_rate": 1e-3, "hidden_size": 64, "num_layers": 2}
    test_start = INFO["train_size"] + INFO["rolling"]["val_size"]
    suja = df.copy()
    suja.loc[test_start:, "y"] = 1e6
    a = hpo.Objective("MLP", "SYN", csv_info, df, cfg, 24, trial_max_steps=5, val_step=24).score(params)
    b = hpo.Objective("MLP", "SYN", csv_info, suja, cfg, 24, trial_max_steps=5, val_step=24).score(params)
    assert a == pytest.approx(b)


# ----------------------------------------------------------------------------
# Seleção: reavaliação com sementes e margem sobre a referência
# ----------------------------------------------------------------------------
class _FakeObjective:
    """Score determinístico por hidden_size; conta as chamadas para conferir o cache das reavaliações."""

    def __init__(self, values):
        self.space = _space()
        self.values, self.calls = values, 0

    def score(self, params, seed=None):
        self.calls += 1
        return self.values[params["hidden_size"]]


def _space():
    return hpo.search_space("MLP", INFO, hpo.reference_params("MLP", {}, load_deep_config({})))


def _study_with(values):
    ref = hpo.reference_params("MLP", {}, load_deep_config({}))
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.enqueue_trial(ref)
    for hs in (128, 256):
        study.enqueue_trial({**ref, "hidden_size": hs})
    study.optimize(lambda t: values[hpo.suggest_params("MLP", t, _space())["hidden_size"]], n_trials=3)
    return study


def test_margem_mantem_a_referencia_quando_o_ganho_e_pequeno():
    values = {512: 1.0, 128: 0.995, 256: 1.2}  # 512 = referência
    cfg = {"reeval": {"top_k": 2, "seeds": [1, 2]}, "min_improvement_pct": 1.0}
    trial, sel = hpo.select_trial(_study_with(values), _FakeObjective(values), "MLP", cfg, quiet=True)
    assert trial.number == 0 and "referência mantida" in sel["reason"]
    values2 = {512: 1.0, 128: 0.9, 256: 1.2}
    trial, sel = hpo.select_trial(_study_with(values2), _FakeObjective(values2), "MLP", cfg, quiet=True)
    assert trial.number == 1 and sel["mean_improvement_vs_reference_pct"] == pytest.approx(10.0)


def test_reavaliacao_fica_no_estudo_e_nao_se_repete():
    values = {512: 1.0, 128: 0.8, 256: 0.9}
    study, fake = _study_with(values), _FakeObjective(values)
    cfg = {"reeval": {"top_k": 2, "seeds": [1, 2]}, "min_improvement_pct": 0.0}
    hpo.select_trial(study, fake, "MLP", cfg, quiet=True)
    assert fake.calls == 3 * 2  # top-2 + referência, 2 sementes cada
    hpo.select_trial(study, fake, "MLP", cfg, quiet=True)
    assert fake.calls == 6


# ----------------------------------------------------------------------------
# Redes dos híbridos (NHITS_RES e HSTEP)
# ----------------------------------------------------------------------------
HINFO = {"freq": "h", "max_horizon": 24, "seasonal_period": 24, "forecast_horizon": [24], "train_size": 384,
         "rolling": {"val_size": 96, "test_size": 96, "step_size": 24}}


@pytest.fixture
def hdf():
    rng = np.random.default_rng(5)
    n = 24 * 25
    t = np.arange(n)
    y = 20 + 0.02 * t + 4 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, n)
    return pd.DataFrame({"unique_id": "SYN", "ds": pd.date_range("2021-01-01", periods=n, freq="h"), "y": y})


def test_criterio_aditivo_da_rede_dos_residuos(tmp_path, hdf):
    from src.models.arima_baseline import arima_validation

    cfg = _config(tmp_path)
    val = arima_validation(hdf, HINFO, n_jobs=1)
    rng = np.random.default_rng(1)
    df_res = hdf.assign(y=rng.normal(0, 0.3, len(hdf)))
    params = {"input_size": 48, "learning_rate": 1e-3, "mlp_units": [[32, 32]] * 3}
    kw = dict(key="NHITS_RES", name="SYN", info=HINFO, df=hdf, config=cfg, horizons=24, trial_max_steps=5, df_res=df_res, df_arima_val=val)
    additive = hpo.Objective(**kw, criterion="additive").score(params)
    best_alpha = hpo.Objective(**kw, criterion="best_alpha").score(params)
    assert np.isfinite(additive) and additive >= best_alpha - 1e-12  # alpha = 1 está na grade do melhor alpha


def test_objetivo_da_rede_do_erro_h(tmp_path, hdf):
    from src.models.arima_baseline import arima_validation
    from src.models.hybrid_hstep_backtest import arima_backtest

    cfg = _config(tmp_path)
    val = arima_validation(hdf, HINFO, n_jobs=1)
    bt = arima_backtest(hdf, HINFO, 0.5, 24, n_jobs=1)
    obj = hpo.Objective("HSTEP", "SYN", HINFO, hdf, cfg, 24, df_arima_val=val, backtest=bt)
    params = {"input_size": 48, "learning_rate": 1e-3, "mlp_units": [[32, 32]] * 3, "max_steps": 5}
    value = obj.score(params)
    assert np.isfinite(value) and value > 0
    assert obj.score(params) == pytest.approx(value)  # mesma semente, mesmo resultado


def test_backtest_reaproveitado_so_quando_confere(tmp_path, hdf, monkeypatch):
    from src.models import hybrid_hstep_backtest as hb

    cfg = {"fit_frac": 0.5, "stride": 24}
    path = tmp_path / "SYN_hybrid_hstep_backtest.csv"
    first = hb.load_or_run_backtest(hdf, HINFO, cfg, path, n_jobs=1)
    assert path.exists()
    monkeypatch.setattr(hb, "arima_backtest", lambda *a, **k: (_ for _ in ()).throw(AssertionError("não devia refazer")))
    again = hb.load_or_run_backtest(hdf, HINFO, cfg, path, n_jobs=1)
    pd.testing.assert_frame_equal(first.reset_index(drop=True), again.reset_index(drop=True), check_dtype=False)
    calls = []
    monkeypatch.setattr(hb, "arima_backtest", lambda *a, **k: calls.append(1) or first)
    hb.load_or_run_backtest(hdf.assign(y=hdf["y"] + 1), HINFO, cfg, path, n_jobs=1)  # série mudou: refaz
    hb.load_or_run_backtest(hdf, HINFO, {"fit_frac": 0.5, "stride": 48}, path, n_jobs=1)  # origens mudaram: refaz
    assert len(calls) == 2


# ----------------------------------------------------------------------------
# Conferência final e relatório
# ----------------------------------------------------------------------------
def test_conferencia_final_exige_arquivos_do_hpo(tmp_path):
    cfg = _config(tmp_path, enabled=True)
    keys = [k for k in HPO_MODEL_KEYS if k != "HSTEP"]  # hybrid_hstep desligado no _config
    faltas = missing_for_dataset("SYN", INFO, tmp_path / "metrics", n_rows=800, config=cfg)
    for key in keys:
        assert any(f"SYN_{key}_best.json" in f for f in faltas)
    assert not any("HSTEP" in f for f in faltas)
    for key in keys:  # um arquivo por H (busca por horizonte)...
        for h in (12, 24):
            hpo_best_path(cfg, "SYN", key, h).write_text("{}")
    assert not any("best.json" in f for f in missing_for_dataset("SYN", INFO, tmp_path / "metrics", n_rows=800, config=cfg))
    hpo_best_path(cfg, "SYN", "MLP", 12).unlink()
    assert any("SYN_MLP" in f and "H=[12]" in f for f in missing_for_dataset("SYN", INFO, tmp_path / "metrics", n_rows=800, config=cfg))
    hpo_best_path(cfg, "SYN", "MLP").write_text("{}")  # ...ou o geral (modo mean/single)
    assert not any("best.json" in f for f in missing_for_dataset("SYN", INFO, tmp_path / "metrics", n_rows=800, config=cfg))
    off = _config(tmp_path, enabled=False)
    assert not any("best.json" in f for f in missing_for_dataset("SYN", INFO, tmp_path / "metrics", n_rows=800, config=off))


def test_relatorio_le_os_estudos_gravados(tmp_path, csv_info):
    cfg = _config(tmp_path, n_trials=4, reeval={"top_k": 1, "seeds": []})
    hpo.tune(cfg, "SYN", {**csv_info, "forecast_horizon": [24]}, "MLP", quiet=True)
    resumo, importancia = hpo.report(cfg)
    assert list(resumo["estudo"]) == ["SYN_MLP_H24_v2"] and resumo["tentativas_concluidas"].iloc[0] == 4
    assert set(importancia["parametro"]) <= {"input_size", "learning_rate", "hidden_size", "num_layers"}
    assert (tmp_path / "report" / "SYN_MLP_H24_v2_historico.png").exists()
