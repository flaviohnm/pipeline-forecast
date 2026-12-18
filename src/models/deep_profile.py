"""
Perfil de hiperparâmetros das redes neurais (MLP, LSTM, N-HiTS, Informer e o N-HiTS dos híbridos).

Tudo que é configurável fica em `deep_learning` (config/main_config.yaml); este módulo aplica os padrões,
valida a configuração e monta os modelos do NeuralForecast, escolhendo GPU ou CPU (src/utils/compute.py).

Estratégia de horizonte (`deep_learning.strategy`):
- per_horizon (padrão): um modelo MIMO por comprimento de previsão H (24, 48, 168, 336, 720), como em
  Informer (Zhou et al., 2021), PatchTST (Nie et al., 2023) e DLinear (Zeng et al., 2023). Cada modelo
  prevê H passos de uma vez; NÃO é a estratégia Direct de Ben Taieb et al. (2012), que treina um modelo por passo.
- single_truncated: um único modelo com H = max_horizon, cujos primeiros h passos são usados nos horizontes menores.
"""

import json
import sys
from copy import deepcopy
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.utils.compute import get_trainer_kwargs

STRATEGY_OPTIONS = ("per_horizon", "single_truncated")
LOSS_OPTIONS = ("mse", "mae")
MODEL_NAMES = ("MLP", "LSTM", "NHITS", "Informer")

# Padrões usados quando a seção `deep_learning` não existe (ou está incompleta) no main_config.yaml.
# Origem de cada valor:
#   input_size 336 ........ lookback do PatchTST/DLinear no ETTh1 (Informer escolhe entre 24 e 720)
#   loss mse .............. Informer, PatchTST e DLinear treinam com MSE (e a métrica principal é o MSE)
#   max_steps 1000, lr 1e-3  padrão do NeuralForecast para MLP e N-HiTS (também o do tutorial N-HiTS)
#   Informer .............. Zhou et al. (2021): d_model 512, 8 cabeças, 3 camadas no encoder e 2 no decoder,
#                           fator de amostragem 5, dropout 0.1, Adam com lr 1e-4 e lotes de 32 janelas
#   early stopping ........ escolha deste projeto (paciência de 5 validações = 500 passos sem melhora)
DEFAULT_DEEP_CONFIG = {
    "strategy": "per_horizon",
    "input_size": 336,
    "common": {
        "loss": "mse",
        "scaler_type": "standard",
        "max_steps": 1000,
        "val_check_steps": 100,
        "early_stop_patience_steps": 5,
    },
    "models": {
        "MLP": {},
        "LSTM": {
            "encoder_hidden_size": 64,
            "inference_input_size": 336,  # padrão -1 usa a série inteira na validação e estoura a GPU nos ETTm
        },
        "NHITS": {"learning_rate": 0.001},
        "Informer": {
            "learning_rate": 0.0001,
            "hidden_size": 512,
            "n_head": 8,
            "encoder_layers": 3,
            "decoder_layers": 2,
            "factor": 5,
            "dropout": 0.1,
            "windows_batch_size": 32,
            "inference_windows_batch_size": 32,  # padrão 1024 estoura a memória na validação com H=720 (CPU)
            "max_steps": 2000,
        },
    },
}


# Otimização de hiperparâmetros (src/models/hpo.py). A seção `hpo` do main_config.yaml sobrescreve estes padrões.
#   enabled ............... roda a etapa de busca no pipeline completo e a conferência final exige os arquivos *_best.json
#   use_tuned ............. os treinos finais usam os hiperparâmetros encontrados, se o arquivo do dataset existir
#   n_trials .............. tentativas por estudo; n_trials_by_model sobrescreve por modelo
#   horizon_mode .......... per_horizon (um estudo por H, arquivo *_H{H}_best.json), mean (um estudo cujo critério é a
#                           média, sobre `mean_horizons`, do MSE de cada H relativo ao da referência) ou single (um H só,
#                           `tuning_horizon`, comportamento antigo); horizon_mode_by_model sobrescreve por modelo
#   mean_horizons ......... H do modo mean (null -> o menor, o do meio e o maior da lista do dataset)
#   tuning_horizon ........ H do modo single (null -> o do meio da lista)
#   val_step_by_freq ...... passo entre as origens das janelas de VALIDAÇÃO por frequência (null ou freq ausente ->
#                           rolling.step_size do teste). Avaliar uma janela a mais custa uma previsão, não um treino.
#   sampler ............... TPE: multivariate, group e n_startup_trials (null -> max(5, n_trials // 4))
#   reeval ................ reavalia as top_k tentativas e a referência com as sementes extras; vence a menor média
#   min_improvement_pct ... a configuração otimizada só substitui a referência se a superar por esta margem (média)
#   max_valid_value ....... tentativa com MSE normalizado acima disso é marcada como falha (explosão numérica)
#   nhits_res_criterion ... additive (MSE do híbrido com alpha = 1: mede a própria rede) ou best_alpha (antigo)
#   space_version ......... entra no nome do estudo: mudar o espaço de busca nunca reaproveita tentativas antigas
#   trial_max_steps ....... limite de max_steps só durante a busca (null -> o mesmo do treino final)
DEFAULT_HPO_CONFIG = {
    "enabled": False,
    "use_tuned": True,
    "n_trials": 40,
    "n_trials_by_model": {"Informer": 20, "HSTEP": 25},
    "timeout_minutes": None,
    "horizon_mode": "per_horizon",
    "horizon_mode_by_model": {"Informer": "mean"},
    "mean_horizons": None,
    "tuning_horizon": None,
    "val_step_by_freq": {"h": 24, "15min": 96, "10min": 144},
    "sampler": {"multivariate": True, "group": True, "n_startup_trials": None},
    "reeval": {"top_k": 3, "seeds": [1, 2]},
    "min_improvement_pct": 1.0,
    "max_valid_value": 100.0,
    "nhits_res_criterion": "additive",
    "space_version": "v2",
    "trial_max_steps": None,
    "results_dir": "results/hpo/",
}
# NHITS_RES = N-HiTS dos resíduos (híbridos aditivos e Prophet); HSTEP = rede do híbrido com correção do erro de h passos
HPO_MODEL_KEYS = ("MLP", "LSTM", "NHITS", "Informer", "NHITS_RES", "HSTEP")
HORIZON_MODES = ("per_horizon", "mean", "single")
NHITS_RES_CRITERIA = ("additive", "best_alpha")


def load_hpo_config(config=None):
    cfg = deepcopy(DEFAULT_HPO_CONFIG)
    user = (config or {}).get("hpo") or {}
    for key, value in user.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = {**cfg[key], **value}
        else:
            cfg[key] = value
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
    return (hpo_cfg.get("horizon_mode_by_model") or {}).get(key, hpo_cfg["horizon_mode"])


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


def _merge(base, override):
    out = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_deep_config(config=None):
    """Seção `deep_learning` do main_config.yaml sobre os padrões, já validada."""
    cfg = _merge(DEFAULT_DEEP_CONFIG, (config or {}).get("deep_learning"))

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
        "random_seed": (config or {}).get("random_seed", 42),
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
