"""
Otimização de hiperparâmetros (Optuna) das redes neurais: MLP, LSTM, N-HiTS, Informer, o N-HiTS dos resíduos dos
híbridos aditivos e Prophet (chave NHITS_RES) e a rede do híbrido com correção do erro de h passos (chave HSTEP).

Protocolo (sem tocar no teste):
- Horizonte (`hpo.horizon_mode`, sobrescrito por modelo em `horizon_mode_by_model`):
    per_horizon -> um estudo por H, como os treinos finais (um modelo por H); grava {dataset}_{modelo}_H{H}_best.json;
    mean        -> um estudo cujo critério é a média, sobre `mean_horizons`, do MSE de cada H dividido pelo MSE da
                   configuração de referência nesse H (sem a divisão, o H mais longo dominaria); grava o arquivo geral;
    single      -> um H só (`tuning_horizon`, padrão: o do meio da lista), comportamento da primeira versão.
- Cada tentativa treina SÓ no bloco de treino (early stopping numa parte final desse bloco) e é avaliada em janelas
  rolantes do bloco de VALIDAÇÃO, com origens a cada `val_step_by_freq` passos (mais janelas = critério menos ruidoso;
  avaliar uma janela custa uma previsão, não um treino). Os blocos de teste nunca são lidos.
- Critério: MSE de validação normalizado pela variância do treino. NHITS_RES e HSTEP: MSE de validação do híbrido
  ARIMA + correção nas origens do ARIMA de validação; com `nhits_res_criterion: additive` (padrão) usa alpha = 1,
  o que mede a própria rede (com o melhor alpha, configurações inúteis empatam no MSE do ARIMA e a busca vira sorteio).
- HSTEP: rede A do híbrido erro h (treinada nas origens do backtest do ARIMA que terminam antes da validação, sem early
  stopping) prevendo as origens de validação; max_steps entra no espaço de busca porque não há early stopping.
- Sampler TPE multivariado (com `group`, porque o dropout do LSTM só existe com 2 camadas) e semente global; a primeira
  tentativa é a configuração atual do projeto (referência) e, na busca por horizonte, a segunda é a melhor do H anterior.
- Seleção: as `reeval.top_k` melhores tentativas e a referência são reavaliadas com as sementes de `reeval.seeds`;
  vence a menor média, e a otimizada só substitui a referência se a superar por `min_improvement_pct` (na média).
- Tentativa com MSE normalizado acima de `max_valid_value` (explosão numérica) é marcada como falha.
- Estudos persistidos em SQLite (retomáveis). O nome do estudo leva o H e `space_version`: mudar o espaço ou o H nunca
  reaproveita tentativas antigas.

Evidência gravada em results/hpo/:
  {dataset}_{modelo}_{rótulo}_{versão}.db           estudo Optuna (todas as tentativas, retomável)
  {dataset}_{modelo}_{rótulo}_{versão}_trials.csv   uma linha por tentativa: parâmetros, MSE por H, duração, estado
  {dataset}_{modelo}[_H{H}]_best.json               configuração congelada (usada pelos treinos finais) + metadados
  report/                                           importância dos parâmetros e gráficos (--report)

Uso: PF_DATASETS=ETTh1 python src/models/hpo.py --models MLP LSTM NHITS Informer NHITS_RES HSTEP [--trials 20]
     python src/models/hpo.py --report     (importância e gráficos de todos os estudos em results/hpo/*.db)
"""

import argparse
import json
import sys
import time
import warnings
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.models.deep_profile import (
    HPO_MODEL_KEYS,
    build_models,
    hpo_best_path,
    hpo_dir,
    hpo_horizon_mode,
    load_deep_config,
    load_hpo_config,
    model_horizons,
)
from src.utils.general import get_datasets, get_protocol, prepare_data

warnings.filterwarnings("ignore")

# Valores do projeto que não estão no YAML (padrões do NeuralForecast 1.7.7), para a tentativa de referência.
NF_DEFAULTS = {
    "MLP": {"hidden_size": 512, "num_layers": 2, "learning_rate": 1e-3},
    "LSTM": {"encoder_hidden_size": 64, "encoder_n_layers": 2, "encoder_dropout": 0.0, "learning_rate": 1e-3},
    "NHITS": {"mlp_width": 512, "dropout_prob_theta": 0.0, "learning_rate": 1e-3, "pool_preset": "2-2-1", "downsample_preset": "4-2-1"},
    "Informer": {"hidden_size": 512, "dropout": 0.1, "learning_rate": 1e-4},
}
BASE_MODEL = {"MLP": "MLP", "LSTM": "LSTM", "NHITS": "NHITS", "Informer": "Informer", "NHITS_RES": "NHITS", "HSTEP": "NHITS"}
RESIDUAL_KEYS = ("NHITS_RES", "HSTEP")  # avaliadas nas origens do ARIMA de validação, como o alpha dos híbridos

# Janelas de contexto candidatas por frequência: múltiplos do período sazonal (dia e semana), incluindo 96 e 336
# (valores de referência do projeto). O Informer fica nas menores por memória (atenção sobre a janela inteira).
INPUT_SIZES_BY_FREQ = {"h": [24, 96, 168, 336, 720], "15min": [96, 192, 336, 672], "10min": [96, 144, 336, 432, 1008]}
INFORMER_INPUT_SIZES_BY_FREQ = {"h": [96, 168, 336], "15min": [96, 192, 336], "10min": [96, 144, 336, 432]}
DEFAULT_INPUT_SIZES = [24, 96, 336]

# N-HiTS: pooling e reamostragem por pilha (3 pilhas), presets usuais do modelo; "2-2-1" e "4-2-1" são os padrões
# do NeuralForecast (a configuração de referência).
NHITS_POOL_PRESETS = {"2-2-1": [2, 2, 1], "4-4-1": [4, 4, 1], "8-4-1": [8, 4, 1], "8-8-1": [8, 8, 1], "16-8-1": [16, 8, 1]}
NHITS_DOWNSAMPLE_PRESETS = {
    "1-1-1": [1, 1, 1], "4-2-1": [4, 2, 1], "24-12-1": [24, 12, 1], "40-20-1": [40, 20, 1], "60-8-1": [60, 8, 1], "168-24-1": [168, 24, 1],
}


def _logf(low, high):
    return {"type": "float", "low": low, "high": high, "log": True}


# Espaço de busca declarado (documenta o que foi otimizado; vai para o best.json). Listas = categóricos.
# input_size é preenchido por frequência em search_space(); os valores da referência sempre entram nas listas.
_NHITS_SPACE = {
    "learning_rate": _logf(3e-5, 3e-3),
    "mlp_width": [256, 512],
    "dropout_prob_theta": [0.0, 0.1, 0.2],
    "pool_preset": list(NHITS_POOL_PRESETS),
    "downsample_preset": list(NHITS_DOWNSAMPLE_PRESETS),
}
BASE_SPACE = {
    "MLP": {"learning_rate": _logf(3e-5, 1e-2), "hidden_size": [128, 256, 512], "num_layers": {"type": "int", "low": 2, "high": 4}},
    "LSTM": {
        "learning_rate": _logf(3e-5, 1e-2),
        "encoder_hidden_size": [32, 64, 128, 256],
        "encoder_n_layers": {"type": "int", "low": 1, "high": 2},
        "encoder_dropout": [0.0, 0.1, 0.3],
    },
    "NHITS": _NHITS_SPACE,
    "Informer": {"learning_rate": [5e-5, 1e-4, 3e-4, 1e-3], "hidden_size": [128, 256, 512], "dropout": [0.05, 0.1, 0.2]},
    "NHITS_RES": _NHITS_SPACE,
    "HSTEP": {**_NHITS_SPACE, "max_steps": [300, 500, 1000, 2000]},  # sem early stopping: o nº de passos é decisivo
}


def search_space(key, info=None, reference=None):
    """Espaço de busca de (modelo, frequência do dataset), com os valores categóricos da referência incluídos."""
    if key not in BASE_SPACE:
        raise ValueError(f"Modelo desconhecido para HPO: {key}. Use {HPO_MODEL_KEYS}.")
    freq = (info or {}).get("freq")
    table = INFORMER_INPUT_SIZES_BY_FREQ if BASE_MODEL[key] == "Informer" else INPUT_SIZES_BY_FREQ
    sizes = list(table.get(freq, DEFAULT_INPUT_SIZES))
    if info and info.get("train_size") and info.get("max_horizon"):
        # janela + maior H precisam caber com folga no treino (metade dele; o resto é early stopping e variedade)
        sizes = [s for s in sizes if s + info["max_horizon"] <= info["train_size"] // 2] or sizes[:1]
    space = {"input_size": sizes, **deepcopy(BASE_SPACE[key])}
    for name, value in (reference or {}).items():
        if isinstance(space.get(name), list) and value not in space[name]:
            space[name] = sorted(space[name] + [value], key=lambda v: (isinstance(v, str), v))
    return space


def _suggest(trial, name, spec):
    if isinstance(spec, list):
        return trial.suggest_categorical(name, spec)
    if spec["type"] == "int":
        return trial.suggest_int(name, spec["low"], spec["high"])
    return trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))


def suggest_params(key, trial, space=None):
    """Sorteia os parâmetros da tentativa e devolve os kwargs prontos para o modelo do NeuralForecast."""
    space = space or search_space(key)
    p = {name: _suggest(trial, name, spec) for name, spec in space.items()}
    base = BASE_MODEL[key]
    kw = {"input_size": int(p["input_size"]), "learning_rate": float(p["learning_rate"])}
    if base == "MLP":
        kw.update(hidden_size=p["hidden_size"], num_layers=p["num_layers"])
    elif base == "LSTM":
        kw.update(
            encoder_hidden_size=p["encoder_hidden_size"],
            encoder_n_layers=p["encoder_n_layers"],
            encoder_dropout=p["encoder_dropout"] if p["encoder_n_layers"] > 1 else 0.0,  # só existe com 2+ camadas
            inference_input_size=int(p["input_size"]),  # a inferência usa a mesma janela do treino
        )
    elif base == "NHITS":
        width = p["mlp_width"]
        kw.update(
            mlp_units=[[width, width]] * 3,
            dropout_prob_theta=p["dropout_prob_theta"],
            n_pool_kernel_size=NHITS_POOL_PRESETS[p["pool_preset"]],
            n_freq_downsample=NHITS_DOWNSAMPLE_PRESETS[p["downsample_preset"]],
        )
        if "max_steps" in p:
            kw["max_steps"] = int(p["max_steps"])
    elif base == "Informer":
        kw.update(hidden_size=p["hidden_size"], dropout=p["dropout"])
    return kw


def reference_params(key, config, deep_cfg, hybrid_input_size=None, hstep_max_steps=None):
    """Tentativa de referência: a configuração atual do projeto, na forma dos parâmetros sorteados (enqueue_trial)."""
    base = BASE_MODEL[key]
    merged = {**NF_DEFAULTS[base], **{k: v for k, v in deep_cfg["models"].get(base, {}).items() if k in NF_DEFAULTS[base]}}
    ref = {"input_size": int(hybrid_input_size or deep_cfg["input_size"]), **merged}
    if key == "HSTEP":
        steps = hstep_max_steps or deep_cfg["models"].get("NHITS", {}).get("max_steps") or deep_cfg["common"]["max_steps"]
        ref["max_steps"] = int(steps)
    return ref


def tuning_horizon(info, deep_cfg, hpo_cfg):
    """Horizonte H do modo single: o configurado ou o do meio da lista. Precisa caber no bloco de validação."""
    horizons = model_horizons(info, deep_cfg)
    h = int(hpo_cfg["tuning_horizon"]) if hpo_cfg.get("tuning_horizon") else horizons[len(horizons) // 2]
    val_size = info["rolling"]["val_size"]
    if h > val_size:
        fitting = [x for x in horizons if x <= val_size]
        if not fitting:
            raise ValueError(f"Nenhum horizonte cabe no bloco de validação ({val_size}).")
        h = max(fitting)
    return h


def study_plan(info, deep_cfg, hpo_cfg, key):
    """
    Estudos de (dataset, modelo): lista de (rótulo, [H avaliados], H do arquivo best.json ou None para o geral).
    Só entram H que cabem no bloco de validação (para NHITS_RES/HSTEP, o maior H já cabe nas origens do ARIMA).
    """
    horizons = model_horizons(info, deep_cfg)
    fit = horizons if key in RESIDUAL_KEYS else [h for h in horizons if h <= info["rolling"]["val_size"]]
    if not fit:
        raise ValueError(f"Nenhum horizonte de {horizons} cabe no bloco de validação ({info['rolling']['val_size']}).")
    mode = hpo_horizon_mode(hpo_cfg, key)
    if mode == "per_horizon":
        return [(f"H{h}", [h], h) for h in fit]
    if mode == "single":
        h = tuning_horizon(info, deep_cfg, hpo_cfg)
        return [(f"H{h}", [h], None)]
    chosen = sorted({int(h) for h in (hpo_cfg.get("mean_horizons") or []) if int(h) in fit})
    if not chosen:
        chosen = sorted({fit[0], fit[len(fit) // 2], fit[-1]})
    return [("Hmean-" + "-".join(str(h) for h in chosen), chosen, None)]


def validation_step(info, hpo_cfg):
    """Passo entre origens de validação: o de `val_step_by_freq` para a frequência do dataset ou o do teste."""
    step = (hpo_cfg.get("val_step_by_freq") or {}).get(info["freq"])
    return int(step) if step else int(info["rolling"]["step_size"])


def inner_val_size(info, h):
    """Tamanho do early stopping dentro do bloco de treino (nunca menor que H)."""
    train_end = info["train_size"]
    return max(h, min(info["rolling"]["val_size"], train_end // 4))


def validation_starts(info, h, step=None):
    """Origens das janelas de H passos que cabem inteiras no bloco de validação (passo `step`, padrão o do teste)."""
    train_end = info["train_size"]
    val_end = train_end + info["rolling"]["val_size"]
    return list(range(train_end, val_end - h + 1, int(step or info["rolling"]["step_size"])))


def predict_windows(nf, series, starts, input_size, h, column):
    """Previsões de H passos em várias origens com UMA chamada ao NeuralForecast (uma série curta por janela)."""
    parts = []
    for start in starts:
        ctx = series.iloc[start - input_size : start][["ds", "y"]].copy()
        ctx.insert(0, "unique_id", f"w{start}")
        parts.append(ctx)
    pred = nf.predict(df=pd.concat(parts, ignore_index=True)).reset_index()
    by_uid = {uid: g.sort_values("ds")[column].to_numpy() for uid, g in pred.groupby("unique_id")}
    return {start: by_uid.get(f"w{start}", np.array([]))[:h] for start in starts}


class Objective:
    """Treina no bloco de treino e devolve o MSE no bloco de validação (menor é melhor)."""

    def __init__(self, key, name, info, df, config, horizons, trial_max_steps=None, df_res=None, df_arima_val=None,
                 alpha_step=0.05, val_step=None, criterion="additive", backtest=None, max_valid_value=None, space=None):
        self.key, self.name, self.info, self.df, self.config = key, name, info, df, config
        self.horizons = [int(horizons)] if np.isscalar(horizons) else [int(h) for h in horizons]
        self.h = self.horizons[0]
        self.trial_max_steps = trial_max_steps
        self.df_res, self.df_arima_val, self.alpha_step = df_res, df_arima_val, alpha_step
        self.criterion, self.max_valid_value = criterion, max_valid_value
        self.space = space or search_space(key, info)
        self.ref_scores = None  # MSE da referência por H (modo mean): o critério é a média de MSE(H) / MSE_ref(H)
        if key in RESIDUAL_KEYS:
            from src.models.arima_baseline import validation_origins

            # As previsões do ARIMA na validação cobrem janelas de max_horizon passos: as mesmas origens do alpha
            origins = validation_origins(info, len(df))
            self.starts = {h: origins for h in self.horizons}
        else:
            self.starts = {h: validation_starts(info, h, val_step) for h in self.horizons}
        empty = [h for h, s in self.starts.items() if not s]
        if empty:
            raise ValueError(f"{name}: nenhuma janela de validação para H = {empty}.")
        train = df["y"].iloc[: info["train_size"]]
        self.var_train = float(train.var()) or 1.0
        if key == "HSTEP":
            from src.models.hybrid_hstep_backtest import train_scale

            if backtest is None or df_arima_val is None:
                raise ValueError("HPO de HSTEP exige o backtest e o ARIMA de validação.")
            self.backtest = backtest
            ds = df["ds"].to_numpy()
            self.bt_pos = [int(np.flatnonzero(ds == c)[0]) + 1 for c in sorted(pd.to_datetime(backtest["cutoff"]).unique())]
            self.scale = train_scale(df, info["train_size"])

    @property
    def n_windows(self):
        return {h: len(s) for h, s in self.starts.items()}

    def kwargs(self, params):
        kw = dict(params)
        if self.trial_max_steps and "max_steps" not in kw:  # HSTEP busca o próprio max_steps
            kw["max_steps"] = int(self.trial_max_steps)
        return kw

    def _runtime(self, seed=None):
        runtime = {"enable_progress_bar": False, "enable_model_summary": False, "logger": False, "enable_checkpointing": False}
        if seed is not None:
            runtime["random_seed"] = int(seed)
        return runtime

    def _criterion(self, df_corr_val):
        from src.models.hybrid_variants import alpha_by_horizon

        row = alpha_by_horizon(self.df_arima_val, df_corr_val, self.alpha_step).iloc[0]
        return float(row["mse_val_aditivo"] if self.criterion == "additive" else row["mse_val"])

    def _score_hstep(self, h, kw, seed):
        from neuralforecast import NeuralForecast

        from src.models.arima_baseline import validation_origins
        from src.models.hybrid_hstep_backtest import positions_for_horizon, predict_corrections, hstep_overrides, training_frame
        from src.models.deep_profile import build_nhits

        input_size = int(kw["input_size"])
        pos_a = positions_for_horizon(self.bt_pos, self.info["train_size"], h)
        pos_a = [p for p in pos_a if p >= input_size]
        if len(pos_a) < 2:
            raise ValueError(f"Poucas origens de backtest para H={h} com input_size={input_size}.")
        model = build_nhits(h, self.config, input_size, extra_kwargs=self._runtime(seed), overrides={**kw, **hstep_overrides(input_size)})
        nf = NeuralForecast(models=[model], freq=self.info["freq"])
        nf.fit(df=training_frame(self.df, self.backtest, pos_a, input_size, h, self.scale), val_size=0)
        val = predict_corrections(nf, self.df, self.df_arima_val, validation_origins(self.info, len(self.df)), input_size, h, self.scale)
        val.insert(0, "H", h)
        return self._criterion(val) / self.var_train

    def score_h(self, h, params, seed=None):
        """MSE de validação normalizado de UM horizonte."""
        from neuralforecast import NeuralForecast

        kw = self.kwargs(params)
        if self.key == "HSTEP":
            return self._score_hstep(h, kw, seed)

        base = BASE_MODEL[self.key]
        input_size = int(kw["input_size"])
        model = build_models(h, self.config, names=[base], extra_kwargs=self._runtime(seed), overrides={base: kw})[base]
        series = self.df_res if self.key == "NHITS_RES" else self.df
        series = series.sort_values("ds").reset_index(drop=True)
        train_end = self.info["train_size"]
        if train_end < input_size + h:
            raise ValueError(f"Treino ({train_end}) curto para input_size={input_size} e H={h}.")
        df_fit = series.iloc[:train_end]
        if df_fit["y"].isna().any():
            raise ValueError("Valores ausentes no bloco de treino usado na busca.")

        nf = NeuralForecast(models=[model], freq=self.info["freq"])
        nf.fit(df=df_fit, val_size=inner_val_size(self.info, h))

        if self.key == "NHITS_RES":
            from src.models.nhits_residual import nhits_validation_predictions

            preds = nhits_validation_predictions(nf, series, input_size, h, self.starts[h])
            if preds.empty:
                raise ValueError("Sem previsões de validação para a rede dos resíduos.")
            return self._criterion(preds) / self.var_train

        starts = [s for s in self.starts[h] if s >= input_size]
        preds = predict_windows(nf, series, starts, input_size, h, base)
        errors = []
        for start in starts:
            true = series["y"].iloc[start : start + h].to_numpy()
            pred = preds[start]
            if len(pred) != h or len(true) != h or np.isnan(true).any():
                continue
            errors.append(np.mean((pred - true) ** 2))
        if not errors:
            raise ValueError("Sem janelas de validação válidas.")
        return float(np.mean(errors)) / self.var_train

    def score_by_h(self, params, seed=None):
        from src.models.deep_baselines import free_memory

        out = {}
        for h in self.horizons:
            try:
                out[h] = self.score_h(h, params, seed)
            finally:
                free_memory()
        return out

    def aggregate(self, scores):
        """Um H: o próprio MSE normalizado. Vários: média de MSE(H) / MSE_ref(H) (a referência vale 1)."""
        if len(scores) == 1:
            return float(next(iter(scores.values())))
        if self.ref_scores is None:
            raise RuntimeError("Modo mean sem os MSE da referência (a 1ª tentativa precisa concluir).")
        return float(np.mean([scores[h] / self.ref_scores[h] for h in self.horizons]))

    def score(self, params, seed=None):
        return self.aggregate(self.score_by_h(params, seed))

    def __call__(self, trial):
        params = suggest_params(self.key, trial, self.space)
        scores = self.score_by_h(params)
        for h, v in scores.items():
            trial.set_user_attr(f"mse_H{h}", float(v))
        if len(scores) > 1 and self.ref_scores is None:
            if not all(np.isfinite(v) for v in scores.values()):
                raise ValueError("A tentativa de referência não produziu MSE finito em todos os H.")
            self.ref_scores = {h: float(v) for h, v in scores.items()}
            trial.study.set_user_attr("ref_scores", {str(h): v for h, v in self.ref_scores.items()})
            trial.study.set_user_attr("ref_trial", trial.number)
        value = self.aggregate(scores)
        if not np.isfinite(value):
            raise ValueError("MSE de validação não finito.")
        if self.max_valid_value and value > float(self.max_valid_value):
            raise ValueError(f"MSE de validação normalizado {value:.3g} acima de max_valid_value (explosão numérica).")
        return value


def _git_commit():
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def make_sampler(hpo_cfg, n_trials, seed):
    import optuna

    cfg = hpo_cfg.get("sampler") or {}
    multivariate = bool(cfg.get("multivariate", True))
    n_startup = cfg.get("n_startup_trials")
    n_startup = int(n_startup) if n_startup else max(5, int(n_trials) // 4)
    return optuna.samplers.TPESampler(
        seed=seed, multivariate=multivariate, group=bool(cfg.get("group", False)) and multivariate, n_startup_trials=n_startup
    )


def select_trial(study, objective, key, hpo_cfg, quiet=False):
    """
    Escolhe a configuração final: reavalia as top_k tentativas e a referência com as sementes extras e fica com a
    menor média; a otimizada só substitui a referência se a superar por `min_improvement_pct` (na média).
    As reavaliações ficam no próprio estudo (user_attrs), então uma retomada não as repete.
    """
    import optuna

    complete = sorted([t for t in study.trials if t.state.name == "COMPLETE"], key=lambda t: t.value)
    ref = study.trials[0] if study.trials and study.trials[0].state.name == "COMPLETE" else None
    reeval = hpo_cfg.get("reeval") or {}
    top_k, seeds = int(reeval.get("top_k") or 1), [int(s) for s in (reeval.get("seeds") or [])]
    candidates = complete[:top_k] + ([ref] if ref is not None and ref not in complete[:top_k] else [])
    cache = dict(study.user_attrs.get("reeval", {}))
    rows = []
    for t in candidates:
        values = [float(t.value)]
        params = suggest_params(key, optuna.trial.FixedTrial(t.params), objective.space)
        for seed in seeds:
            tag = f"{t.number}:{seed}"
            if tag not in cache:
                try:
                    cache[tag] = float(objective.score(params, seed=seed))
                except Exception as exc:  # uma semente que falha desclassifica a tentativa, não a busca
                    print(f"   ⚠️ Reavaliação da tentativa {t.number} com semente {seed} falhou: {exc}")
                    cache[tag] = float("inf")
                study.set_user_attr("reeval", cache)
            values.append(cache[tag])
        rows.append({"trial": t.number, "value": float(t.value), "seed_values": values[1:], "mean": float(np.mean(values))})

    chosen = min(rows, key=lambda r: r["mean"])
    reason = f"menor média em {1 + len(seeds)} semente(s) entre as {len(rows)} candidatas"
    ref_row = next((r for r in rows if ref is not None and r["trial"] == ref.number), None)
    gain = None
    if ref_row is not None and np.isfinite(ref_row["mean"]) and ref_row["mean"] > 0:
        gain = 100.0 * (ref_row["mean"] - chosen["mean"]) / ref_row["mean"]
        margin = float(hpo_cfg.get("min_improvement_pct") or 0.0)
        if chosen is not ref_row and gain < margin:
            reason = f"referência mantida: a melhor só a superava em {gain:.2f}% na média (margem {margin}%)"
            chosen, gain = ref_row, 0.0
    if not quiet:
        for r in rows:
            mark = "->" if r is chosen else "  "
            print(f"   {mark} tentativa {r['trial']:>3}: valor {r['value']:.5f} | média com sementes {r['mean']:.5f}")
    trial = next(t for t in study.trials if t.number == chosen["trial"])
    return trial, {"candidates": rows, "chosen_trial": chosen["trial"], "reason": reason, "mean_improvement_vs_reference_pct": gain}


def _supersede(paths):
    """Renomeia arquivos best.json de outro modo de horizonte (o load_tuned daria prioridade a eles)."""
    for p in paths:
        if p.exists():
            target = p.with_name(p.stem + ".superseded.json")
            p.replace(target)
            print(f"   ♻️ {p.name} era de outro modo de horizonte: renomeado para {target.name}")


def _prepare(config, name, info, key, deep_cfg):
    """Dados e argumentos extras do Objective por modelo (resíduos, ARIMA de validação, backtest)."""
    df = prepare_data(pd.read_csv(BASE_DIR / info["path"]), info, name).sort_values("ds").reset_index(drop=True)
    extra = {"df_res": None, "df_arima_val": None, "alpha_step": 0.05, "backtest": None}
    ref_kw = {}
    if key in RESIDUAL_KEYS:
        from src.models.hybrid_variants import load_hybrid_config, residual_input_sizes

        hybrid_cfg = load_hybrid_config(config)
        extra["alpha_step"] = hybrid_cfg["alpha"]["grid_step"]
        ref_kw["hybrid_input_size"] = residual_input_sizes(hybrid_cfg, deep_cfg)[0]
        arima_val = BASE_DIR / config["results_paths"]["arima"] / f"{name}_arima_val_rolling.csv"
        if not arima_val.exists():
            raise FileNotFoundError(f"HPO de {key} exige o ARIMA rolling de {name}: falta {arima_val.name}.")
        extra["df_arima_val"] = pd.read_csv(arima_val, parse_dates=["cutoff", "ds"])
    if key == "NHITS_RES":
        from src.models.nhits_residual import residuals_on_full_dates

        resid_path = BASE_DIR / config["results_paths"]["residuals"] / f"{name}_arima_residuals_rolling.csv"
        if not resid_path.exists():
            raise FileNotFoundError(f"HPO de NHITS_RES exige os resíduos do ARIMA de {name}: falta {resid_path.name}.")
        extra["df_res"] = residuals_on_full_dates(pd.read_csv(resid_path, parse_dates=["ds"]), df)
    if key == "HSTEP":
        from src.models.hybrid_hstep_backtest import hstep_backtest_path, load_hstep_config, load_or_run_backtest

        hstep_cfg = load_hstep_config(config)
        ref_kw["hstep_max_steps"] = hstep_cfg["max_steps"]
        extra["backtest"] = load_or_run_backtest(df, info, hstep_cfg, hstep_backtest_path(config, name))
    return df, extra, ref_kw


def tune(config, name, info, key, n_trials=None, quiet=False):
    """
    Roda (ou retoma) as buscas de (dataset, modelo), uma por estudo do plano de horizontes, e grava trials.csv e
    best.json de cada uma. Devolve a lista dos dicts gravados nos best.json.
    """
    import optuna

    hpo_cfg = load_hpo_config(config)
    deep_cfg = load_deep_config(config)
    seed = int(config.get("random_seed", 42))
    n_trials = int(n_trials or hpo_cfg["n_trials_by_model"].get(key, hpo_cfg["n_trials"]))
    out_dir = hpo_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = study_plan(info, deep_cfg, hpo_cfg, key)
    mode = hpo_horizon_mode(hpo_cfg, key)
    # Arquivos de outro modo teriam prioridade (H) ou serviriam de recurso silencioso (geral) no load_tuned
    stale = [hpo_best_path(config, name, key)] if mode == "per_horizon" else [
        hpo_best_path(config, name, key, h) for h in model_horizons(info, deep_cfg)
    ]
    _supersede(stale)

    df, extra, ref_kw = _prepare(config, name, info, key, deep_cfg)
    reference = reference_params(key, config, deep_cfg, **ref_kw)
    space = search_space(key, info, reference)
    val_step = validation_step(info, hpo_cfg)
    version = hpo_cfg.get("space_version") or "v2"
    optuna.logging.set_verbosity(optuna.logging.WARNING if quiet else optuna.logging.INFO)

    results, warm = [], None
    for label, horizons, file_h in plan:
        objective = Objective(
            key, name, info, df, config, horizons, hpo_cfg["trial_max_steps"], extra["df_res"], extra["df_arima_val"],
            extra["alpha_step"], val_step=val_step, criterion=hpo_cfg["nhits_res_criterion"], backtest=extra["backtest"],
            max_valid_value=hpo_cfg.get("max_valid_value"), space=space,
        )
        study_name = f"{name}_{key}_{label}_{version}"
        storage = f"sqlite:///{(out_dir / (study_name + '.db')).as_posix()}"
        study = optuna.create_study(
            study_name=study_name, storage=storage, load_if_exists=True, direction="minimize",
            sampler=make_sampler(hpo_cfg, n_trials, seed),
        )
        if not study.trials:
            study.enqueue_trial(reference)
            if warm and warm != reference:
                study.enqueue_trial(warm, skip_if_exists=True)  # melhor do H anterior: ponto de partida para este H
            for attr, value in {
                "dataset": name, "model": key, "horizon_mode": mode, "horizons": horizons, "file_horizon": file_h,
                "validation_windows": {str(h): n for h, n in objective.n_windows.items()}, "val_step": val_step,
                "space_version": version, "search_space": space, "commit": _git_commit(),
            }.items():
                study.set_user_attr(attr, value)
        if "ref_scores" in study.user_attrs:
            objective.ref_scores = {int(h): float(v) for h, v in study.user_attrs["ref_scores"].items()}

        done = len([t for t in study.trials if t.state.name in ("COMPLETE", "FAIL")])
        remaining = max(0, n_trials - done)
        timeout = hpo_cfg["timeout_minutes"] * 60 if hpo_cfg["timeout_minutes"] else None
        print(
            f"\n🔎 HPO {name}/{key} [{label}]: H={horizons}, janelas de validação {objective.n_windows}, "
            f"{remaining} tentativas a rodar (alvo {n_trials})."
        )
        start = time.time()
        if remaining:
            study.optimize(objective, n_trials=remaining, timeout=timeout, catch=(Exception,), gc_after_trial=True)
        elapsed = time.time() - start

        complete = [t for t in study.trials if t.state.name == "COMPLETE"]
        if not complete:
            raise RuntimeError(f"HPO {name}/{key} [{label}]: nenhuma tentativa concluída (veja {study_name}_trials.csv).")
        if len(horizons) > 1 and objective.ref_scores is None:
            raise RuntimeError(f"HPO {name}/{key} [{label}]: a tentativa de referência falhou; o critério relativo não existe.")

        chosen, selection = select_trial(study, objective, key, hpo_cfg, quiet=quiet)
        study.trials_dataframe().to_csv(out_dir / f"{study_name}_trials.csv", index=False)

        ref_value = study.trials[0].value if study.trials[0].state.name == "COMPLETE" else None
        best_params = suggest_params(key, optuna.trial.FixedTrial(chosen.params), space)  # sem o max_steps reduzido
        criterion = "MSE de validação / var(treino)"
        if key in RESIDUAL_KEYS:
            criterion += " do híbrido ARIMA + " + ("N-HiTS (alpha = 1)" if hpo_cfg["nhits_res_criterion"] == "additive" else "alpha*N-HiTS (melhor alpha)")
        if len(horizons) > 1:
            criterion = f"média sobre H={horizons} de [{criterion}](H) / referência(H)"
        result = {
            "dataset": name,
            "model": key,
            "horizon_mode": mode,
            "tuning_horizons": horizons,
            "file_horizon": file_h,
            "tuning_horizon": horizons[0] if len(horizons) == 1 else None,
            "validation_windows": {str(h): n for h, n in objective.n_windows.items()},
            "val_step": val_step,
            "criterion": criterion,
            "best_trial": chosen.number,
            "best_value": chosen.value,
            "reference_value": ref_value,
            "improvement_vs_reference_pct": (100.0 * (ref_value - chosen.value) / ref_value) if ref_value else None,
            "selection": selection,
            "n_trials_completed": len(complete),
            "n_trials_failed": len([t for t in study.trials if t.state.name == "FAIL"]),
            "params": best_params,
            "search_space": space,
            "sampler": {"type": "TPESampler", **{k: v for k, v in study.sampler.__dict__.items() if k in ("_multivariate", "_group", "_n_startup_trials")}},
            "seed": seed,
            "trial_max_steps": hpo_cfg["trial_max_steps"],
            "study_name": study_name,
            "optuna_version": optuna.__version__,
            "commit": _git_commit(),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "last_run_seconds": round(elapsed, 1),
        }
        best_file = hpo_best_path(config, name, key, file_h)
        with open(best_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False, default=str)
        print(
            f"✅ HPO {name}/{key} [{label}]: tentativa {chosen.number}, valor {chosen.value:.5f} "
            f"(referência {ref_value if ref_value is None else round(ref_value, 5)}; {selection['reason']}) -> {best_file.name}"
        )
        print(f"   Parâmetros: {best_params}")
        results.append(result)
        warm = dict(chosen.params)
    return results


# ----------------------------------------------------------------------------
# Relatório: importância dos parâmetros e gráficos dos estudos gravados
# ----------------------------------------------------------------------------
def _importances(study):
    """Importância dos parâmetros: fANOVA (padrão do Optuna) e, se não der (ex.: sem scikit-learn), PED-ANOVA."""
    import optuna

    try:
        return "fanova", optuna.importance.get_param_importances(study)
    except Exception:
        evaluator = optuna.importance.PedAnovaImportanceEvaluator()
        return "ped_anova", optuna.importance.get_param_importances(study, evaluator=evaluator)


def report(config, out_dir=None):
    """
    Lê todos os estudos de results/hpo/*.db (inclusive os da primeira versão) e grava em results/hpo/report/:
    hpo_resumo.csv (melhor x referência, em que tentativa saiu a melhor), hpo_importancia.csv e, por estudo,
    o histórico da busca e a importância dos parâmetros (PNG). Não treina nada.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import optuna
    from optuna.visualization import matplotlib as ovm

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    src = hpo_dir(config)
    out_dir = Path(out_dir or src / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, importance = [], []
    for db in sorted(src.glob("*.db")):
        storage = f"sqlite:///{db.as_posix()}"
        for study_name in optuna.get_all_study_names(storage):
            study = optuna.load_study(study_name=study_name, storage=storage)
            complete = [t for t in study.trials if t.state.name == "COMPLETE"]
            if not complete:
                continue
            best = min(complete, key=lambda t: t.value)
            ref = study.trials[0].value if study.trials[0].state.name == "COMPLETE" else None
            values = sorted(t.value for t in complete)
            summary.append({
                "estudo": study_name,
                "tentativas_concluidas": len(complete),
                "tentativas_falhas": sum(t.state.name == "FAIL" for t in study.trials),
                "melhor_valor": best.value,
                "melhor_tentativa": best.number,
                "valor_referencia": ref,
                "ganho_validacao_pct": 100.0 * (ref - best.value) / ref if ref else None,
                "distancia_1a_2a_pct": 100.0 * (values[1] - values[0]) / values[0] if len(values) > 1 and values[0] else None,
                "tentativas_ate_2pct_da_melhor": sum(v <= values[0] * 1.02 for v in values),
            })
            try:
                method, imp = _importances(study)
                importance += [{"estudo": study_name, "metodo": method, "parametro": k, "importancia": v} for k, v in imp.items()]
            except Exception as exc:
                print(f"   ⚠️ {study_name}: importância não calculada ({exc}).")
            for kind, plot in (("historico", ovm.plot_optimization_history), ("importancia", ovm.plot_param_importances)):
                try:
                    ax = plot(study)
                    fig = (ax.flat[0] if hasattr(ax, "flat") else ax).figure
                    fig.savefig(out_dir / f"{study_name}_{kind}.png", dpi=150, bbox_inches="tight")
                    plt.close(fig)
                except Exception as exc:
                    print(f"   ⚠️ {study_name}: gráfico {kind} não gerado ({exc}).")
    pd.DataFrame(summary).to_csv(out_dir / "hpo_resumo.csv", index=False)
    pd.DataFrame(importance).to_csv(out_dir / "hpo_importancia.csv", index=False)
    print(f"✅ Relatório da HPO ({len(summary)} estudos) em {out_dir}")
    return pd.DataFrame(summary), pd.DataFrame(importance)


def active_keys(config, keys=None):
    """Chaves de HPO a rodar: HSTEP só com o híbrido erro h ligado (hybrid_hstep.enabled)."""
    keys = list(keys or HPO_MODEL_KEYS)
    if "HSTEP" in keys:
        from src.models.hybrid_hstep_backtest import load_hstep_config

        if not load_hstep_config(config)["enabled"]:
            keys.remove("HSTEP")
    return keys


def main():
    parser = argparse.ArgumentParser(description="Otimização de hiperparâmetros (Optuna) das redes neurais.")
    parser.add_argument("--models", nargs="+", default=None, help=f"Subconjunto de {HPO_MODEL_KEYS}.")
    parser.add_argument("--trials", type=int, default=None, help="Sobrescreve hpo.n_trials / n_trials_by_model.")
    parser.add_argument("--enabled", action="store_true", help="Imprime 1 se hpo.enabled estiver ligado no YAML, senão 0.")
    parser.add_argument("--report", action="store_true", help="Importância dos parâmetros e gráficos de results/hpo/*.db.")
    args = parser.parse_args()

    with open(BASE_DIR / "config" / "main_config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.enabled:
        print(1 if load_hpo_config(config)["enabled"] else 0)
        return
    if args.report:
        report(config)
        return

    unknown = set(args.models or []) - set(HPO_MODEL_KEYS)
    if unknown:
        raise SystemExit(f"Modelos desconhecidos: {sorted(unknown)}. Use {HPO_MODEL_KEYS}.")
    models = active_keys(config, args.models)
    if not models:
        print("ℹ️ Nada a otimizar (HSTEP exige hybrid_hstep.enabled).")
        return
    protocol = get_protocol(config)
    if protocol != "rolling":
        raise SystemExit("A otimização de hiperparâmetros exige evaluation.protocol: rolling.")

    failed = []
    for name, info in get_datasets(protocol).items():
        for key in models:
            try:
                tune(config, name, info, key, n_trials=args.trials)
            except Exception as exc:  # um modelo que falha não impede os demais; o código de saída acusa
                failed.append(f"{name}/{key}")
                print(f"❌ HPO {name}/{key} falhou: {exc}")
    if failed:
        raise SystemExit(f"HPO incompleto: {', '.join(failed)}")


if __name__ == "__main__":
    main()
