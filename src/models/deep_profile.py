"""
Perfil de hiperparâmetros das redes neurais (MLP, LSTM, N-HiTS, Informer e o N-HiTS dos híbridos).

Tudo que é configurável fica em `deep_learning` e `hpo` (config/main_config.yaml, fonte única); este módulo lê,
valida a configuração e monta os modelos do NeuralForecast, escolhendo GPU ou CPU (src/utils/compute.py).

Estratégia de horizonte (`deep_learning.strategy`):
- per_horizon (padrão): um modelo MIMO por comprimento de previsão H (24, 48, 168, 336, 720), como em
  Informer (Zhou et al., 2021), PatchTST (Nie et al., 2023) e DLinear (Zeng et al., 2023). Cada modelo
  prevê H passos de uma vez; NÃO é a estratégia Direct de Ben Taieb et al. (2012), que treina um modelo por passo.
- single_truncated: um único modelo com H = max_horizon, cujos primeiros h passos são usados nos horizontes menores.
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.utils.compute import get_trainer_kwargs
from src.utils.config import config_section, config_value, deep_merge, require

STRATEGY_OPTIONS = ("per_horizon", "single_truncated")
LOSS_OPTIONS = ("mse", "mae")
MODEL_NAMES = ("MLP", "LSTM", "NHITS", "Informer")

# Os valores (perfil das redes em `deep_learning`, busca em `hpo`) ficam SÓ em config/main_config.yaml, com a origem
# de cada um comentada lá. Este módulo apenas os lê (src/utils/config.py) e valida.
DEEP_KEYS = ("strategy", "input_size", "common", "models")
HPO_KEYS = (
    "enabled", "use_tuned", "n_trials", "n_trials_by_model", "timeout_minutes", "horizon_mode", "horizon_mode_by_model",
    "mean_horizons", "tuning_horizon", "val_step_by_freq", "sampler", "reeval", "min_improvement_pct", "max_valid_value",
    "nhits_res_criterion", "space_version", "trial_max_steps", "results_dir",
)
# NHITS_RES = N-HiTS dos resíduos (híbridos aditivos e Prophet); HSTEP = rede do híbrido com correção do erro de h passos
HPO_MODEL_KEYS = ("MLP", "LSTM", "NHITS", "Informer", "NHITS_RES", "HSTEP")
HORIZON_MODES = ("per_horizon", "mean", "single")
NHITS_RES_CRITERIA = ("additive", "best_alpha")


def load_hpo_config(config=None):
    """Seção `hpo` do main_config.yaml (sobrescrita por `config["hpo"]`), já validada."""
    cfg = require(config_section(config, "hpo"), HPO_KEYS, "hpo")
    require(cfg["sampler"] or {}, ("multivariate", "group", "n_startup_trials"), "hpo.sampler")
    require(cfg["reeval"] or {}, ("top_k", "seeds"), "hpo.reeval")
    if int(cfg["n_trials"]) <= 0:
        raise ValueError("hpo.n_trials deve ser positivo.")
    for field in ("n_trials_by_model", "horizon_mode_by_model"):
        unknown = set(cfg[field] or {}) - set(HPO_MODEL_KEYS)
        if unknown:
            raise ValueError(f"hpo.{field} tem modelos desconhecidos: {sorted(unknown)}. Use {HPO_MODEL_KEYS}.")
    modes = [cfg["horizon_mode"], *(cfg["horizon_mode_by_model"] or {}).values()]
    if any(m not in HORIZON_MODES for m in modes):
        raise ValueError(f"hpo.horizon_mode inválido em {modes}. Use um de {HORIZON_MODES}.")
    if cfg["nhits_res_criterion"] not in NHITS_RES_CRITERIA:
        raise ValueError(f"hpo.nhits_res_criterion inválido: {cfg['nhits_res_criterion']}. Use um de {NHITS_RES_CRITERIA}.")
    return cfg


def hpo_horizon_mode(hpo_cfg, key):
    """Modo de horizonte da busca de um modelo (horizon_mode_by_model tem prioridade)."""
    return (hpo_cfg["horizon_mode_by_model"] or {}).get(key, hpo_cfg["horizon_mode"])


def hpo_dir(config=None):
    return BASE_DIR / load_hpo_config(config)["results_dir"]


def hpo_best_path(config, dataset, key, horizon=None):
    """{dataset}_{key}_best.json (modos mean/single) ou {dataset}_{key}_H{H}_best.json (modo per_horizon)."""
    suffix = f"_H{int(horizon)}" if horizon is not None else ""
    return hpo_dir(config) / f"{dataset}_{key}{suffix}_best.json"


def tuned_file(config, dataset, key, horizon=None):
    """Arquivo de hiperparâmetros otimizados que vale para (dataset, modelo, H): o do H, se existir; senão o geral."""
    candidates = ([hpo_best_path(config, dataset, key, horizon)] if horizon is not None else []) + [hpo_best_path(config, dataset, key)]
    return next((p for p in candidates if p.exists()), None)


def load_tuned(config, dataset, key, horizon=None):
    """
    Hiperparâmetros otimizados de (dataset, modelo[, H]) lidos do *_best.json, ou None se `hpo.use_tuned`
    estiver desligado, não houver dataset ou o arquivo não existir. Com `horizon`, o arquivo do H (busca por
    horizonte) tem prioridade sobre o geral. Retorna o dict gravado pelo hpo.py (`params` = kwargs do modelo,
    incluindo `input_size`).
    """
    if not dataset or not load_hpo_config(config)["use_tuned"]:
        return None
    path = tuned_file(config, dataset, key, horizon)
    if path is None:
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tuned_input_size(config, dataset, key, default, horizon=None):
    """input_size otimizado de (dataset, modelo[, H]) se houver; senão `default`."""
    tuned = load_tuned(config, dataset, key, horizon)
    return int(tuned["params"]["input_size"]) if tuned and "input_size" in tuned["params"] else default


_merge = deep_merge


def load_deep_config(config=None):
    """Seção `deep_learning` do main_config.yaml (sobrescrita por `config["deep_learning"]`), já validada."""
    cfg = require(config_section(config, "deep_learning"), DEEP_KEYS, "deep_learning")
    cfg["models"] = cfg["models"] or {}

    if cfg["strategy"] not in STRATEGY_OPTIONS:
        raise ValueError(f"deep_learning.strategy inválida: '{cfg['strategy']}'. Use um de {STRATEGY_OPTIONS}.")
    if str(cfg["common"]["loss"]).lower() not in LOSS_OPTIONS:
        raise ValueError(f"deep_learning.common.loss inválida: '{cfg['common']['loss']}'. Use um de {LOSS_OPTIONS}.")
    if int(cfg["input_size"]) <= 0:
        raise ValueError("deep_learning.input_size deve ser positivo.")
    unknown = set(cfg["models"]) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"deep_learning.models tem modelos desconhecidos: {sorted(unknown)}. Use {MODEL_NAMES}.")
    return cfg


def model_horizons(info, deep_cfg):
    """
    Comprimentos H dos modelos a treinar. per_horizon: todos os horizontes avaliados do dataset;
    single_truncated: só o max_horizon.
    """
    if deep_cfg["strategy"] == "single_truncated":
        return [info["max_horizon"]]
    horizons = sorted(set(info["forecast_horizon"]) | {info["max_horizon"]})
    return [h for h in horizons if h <= info["max_horizon"]]


def pick_model_horizon(available, h):
    """Menor H treinado que cobre o horizonte avaliado `h` (H = h em per_horizon; max_horizon em single_truncated)."""
    candidates = sorted(x for x in available if x >= h)
    if not candidates:
        raise ValueError(f"Nenhum modelo com H >= {h} (H disponíveis: {sorted(available)}).")
    return candidates[0]


def _loss(name):
    from neuralforecast.losses.pytorch import MAE, MSE

    return {"mse": MSE, "mae": MAE}[str(name).lower()]()


def build_models(horizon, config=None, input_size=None, names=None, extra_kwargs=None, dataset=None, tuned_keys=None, overrides=None):
    """
    Modelos do NeuralForecast para um comprimento de previsão `horizon` (H).
    - `config`: dict do main_config.yaml (seções `deep_learning`, `compute` e `random_seed`).
    - `input_size`: sobrescreve `deep_learning.input_size` (usado nos testes).
    - `names`: subconjunto de MODEL_NAMES (padrão: todos).
    - `extra_kwargs`: kwargs adicionais do Trainer/modelo (ex.: silenciar logs nos testes); têm prioridade.
    - `dataset`: se informado e houver hiperparâmetros otimizados para ele (hpo.py), eles substituem o perfil do YAML
      (inclusive o `input_size` do modelo). `tuned_keys` mapeia nome do modelo -> chave do arquivo (ex.: NHITS -> NHITS_RES).
    - `overrides`: {modelo: {kwargs}} aplicados por cima do perfil e dos otimizados (usado pela própria busca).
    """
    from neuralforecast.models import LSTM, MLP, NHITS, Informer

    classes = {"MLP": MLP, "LSTM": LSTM, "NHITS": NHITS, "Informer": Informer}
    cfg = load_deep_config(config)
    input_size = int(input_size or cfg["input_size"])
    names = list(names or MODEL_NAMES)

    runtime = {
        "num_sanity_val_steps": 0,
        "enable_progress_bar": True,
        "num_workers_loader": 0,
        "random_seed": int(config_value(config, "random_seed")),
        **get_trainer_kwargs(config),
    }
    runtime.update(extra_kwargs or {})

    models = {}
    for name in names:
        params = _merge(cfg["common"], cfg["models"].get(name, {}))
        model_input_size = input_size
        tuned = load_tuned(config, dataset, (tuned_keys or {}).get(name, name), horizon)
        if tuned:
            tuned_params = dict(tuned["params"])
            model_input_size = int(tuned_params.pop("input_size", model_input_size))
            params.update(tuned_params)
            print(f"   > Hiperparâmetros otimizados ({dataset}/{(tuned_keys or {}).get(name, name)}): {tuned['params']}")
        override = dict((overrides or {}).get(name, {}))
        model_input_size = int(override.pop("input_size", model_input_size))
        params.update(override)
        params["loss"] = _loss(params["loss"])
        models[name] = classes[name](h=horizon, input_size=model_input_size, **params, **runtime)
    return models


def build_nhits(horizon, config=None, input_size=None, extra_kwargs=None, dataset=None, tuned_key="NHITS_RES", overrides=None):
    """
    N-HiTS com o mesmo perfil da baseline pura (também usado nos resíduos dos híbridos ARIMA e Prophet).
    Com `dataset`, usa os hiperparâmetros otimizados da chave `tuned_key` (padrão NHITS_RES = rede dos resíduos).
    """
    return build_models(
        horizon, config, input_size=input_size, names=["NHITS"], extra_kwargs=extra_kwargs,
        dataset=dataset, tuned_keys={"NHITS": tuned_key}, overrides={"NHITS": overrides or {}},
    )["NHITS"]
