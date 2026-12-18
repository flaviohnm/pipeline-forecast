import argparse
import os
import sys
import warnings
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as plt_sns
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.models.deep_profile import pick_model_horizon
from src.utils.general import DATASETS_INFO, get_datasets, get_protocol

# ==============================================================================
# MODELOS DO GRÁFICO REAL x PREVISÕES (plot_forecast_comparison)
# ==============================================================================
# Cada figura mostra Real + BASE_MODELS + um híbrido de HYBRID_MODELS. Para tirar ou pôr um modelo, comente/descomente a linha.
# "coluna": nome da coluna no CSV de previsões rolling.
# "fontes": (chave de results_paths no main_config.yaml, sufixo do arquivo {dataset}_{sufixo}_rolling.csv),
#           na ordem de busca. O N-HiTS vem do arquivo da rede pura: a coluna NHITS do arquivo do híbrido
#           é a previsão dos RESÍDUOS, não da série.
# Cores: paleta Okabe-Ito (legível para daltonismo e em impressão em tons de cinza com os tracejados).
REAL_STYLE = {"rotulo": "Real", "cor": "black", "lw": 1.6}
# Modelos de referência: aparecem em TODAS as figuras
BASE_MODELS = [
    {
        "coluna": "ARIMA",
        "rotulo": "ARIMA",
        "fontes": [("arima", "arima"), ("hybrid", "hybrid")],
        "cor": "#E69F00",
        "estilo": "--",
    },
    {
        "coluna": "NHITS",
        "rotulo": "N-HiTS",
        "fontes": [("deep_learning", "deep_nhits"), ("deep_learning", "deep")],
        "cor": "#009E73",
        "estilo": "-.",
    },
]
# Híbridos: UM por figura, sempre com a mesma cor (HYBRID_STYLE), para as figuras serem comparáveis entre si.
# "arquivo": trecho do nome do arquivo de saída.
HYBRID_STYLE = {"cor": "#0072B2", "estilo": "-", "lw": 1.3}
HYBRID_MODELS = [
    {
        "coluna": "Hybrid_ARIMA_NHITS",
        "rotulo": "Híbrido (ARIMA + N-HiTS)",
        "arquivo": "hibrido_aditivo",
        "fontes": [("hybrid", "hybrid")],
    },
    {
        "coluna": "Hybrid_ARIMA_NHITS_alpha",
        "rotulo": "Híbrido α(H) (ARIMA + N-HiTS)",
        "arquivo": "hibrido_alpha",
        "fontes": [("hybrid", "hybrid")],
    },
    {
        "coluna": "Hybrid_ARIMA_NHITS_blocks",
        "rotulo": "Híbrido blocos (ARIMA + N-HiTS)",
        "arquivo": "hibrido_blocos",
        "fontes": [("hybrid_blocks", "hybrid_blocks")],
    },
    {
        "coluna": "Hybrid_ARIMA_NHITS_blocks_alpha",
        "rotulo": "Híbrido blocos α (ARIMA + N-HiTS)",
        "arquivo": "hibrido_blocos_alpha",
        "fontes": [("hybrid_blocks", "hybrid_blocks")],
    },
    {
        "coluna": "Hybrid_ARIMA_NHITS_hstep",
        "rotulo": "Híbrido erro de h passos",
        "arquivo": "hibrido_erro_h",
        "fontes": [("hybrid_hstep", "hybrid_hstep")],
    },
    {
        "coluna": "Hybrid_ARIMA_NHITS_hstep_alpha",
        "rotulo": "Híbrido erro de h passos (α)",
        "arquivo": "hibrido_erro_h_alpha",
        "fontes": [("hybrid_hstep", "hybrid_hstep")],
    },
]
COMPARISON_MODELS = BASE_MODELS + [{**HYBRID_STYLE, **m} for m in HYBRID_MODELS]


# ==============================================================================
# FIGURA 1 DA DISSERTAÇÃO: FLUXO DO PROTOCOLO EXPERIMENTAL (plot_experimental_flow)
# ==============================================================================
# Capítulo 3, \label{fig:met-fluxo}. A figura é montada a partir da configuração do experimento, para não
# divergir do que o código faz:
# - conjuntos de dados, divisão treino/validação/teste, passo entre origens e número de janelas K:
#   DATASETS_INFO (src/utils/general.py);
# - normalização das métricas, orçamento do HPO e variantes dos híbridos: config/main_config.yaml.
# Não lê resultados nem dados: pode ser gerada antes ou depois da execução, em qualquer máquina.
# Saída: fig_met_fluxo.pdf (vetorial, para o LaTeX) e fig_met_fluxo.png (conferência rápida), por padrão em
# results/figures/. No LaTeX: \includegraphics[width=\textwidth]{imagens/fig_met_fluxo.pdf}
FLOW_FIGURE_NAME = "fig_met_fluxo"
FLOW_OUTPUT_DIR = BASE_DIR / "results" / "figures"

# Tons de cinza com um acento discreto: a figura precisa ler bem impressa em preto e branco.
_FLUXO_COR_TEXTO = "#1a1a1a"
_FLUXO_COR_BORDA = "#4d4d4d"
_FLUXO_COR_ETAPA = "#e8e8e8"
_FLUXO_COR_CAIXA = "#ffffff"
_FLUXO_COR_DESTAQUE = "#dbe6f1"  # híbridos: foco da dissertação
_FLUXO_COR_TREINO = "#bfbfbf"
_FLUXO_COR_VALIDACAO = "#8c8c8c"
_FLUXO_COR_TESTE = "#404040"
_FLUXO_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,  # fontes TrueType embutidas (texto selecionável no PDF)
}


def _fluxo_familia(nome):
    """Agrupa os conjuntos com o mesmo protocolo (ETTh1/ETTh2 -> ETTh; ETTm1/ETTm2 -> ETTm)."""
    return nome[:4] if nome.startswith("ETT") else nome


def _fluxo_janelas_por_familia(datasets):
    """K = floor((n_teste - H_max) / s) + 1 por família, como em get_rolling_origins."""
    out = OrderedDict()
    for nome, info in datasets.items():
        r = info["rolling"]
        k = (r["test_size"] - info["max_horizon"]) // r["step_size"] + 1
        out.setdefault(_fluxo_familia(nome), k)
    return out


def _fluxo_horizontes_por_familia(datasets):
    out = OrderedDict()
    for nome, info in datasets.items():
        out.setdefault(_fluxo_familia(nome), info["forecast_horizon"])
    return out


def _fluxo_proporcoes_divisao(info):
    tr, va, te = info["train_size"], info["rolling"]["val_size"], info["rolling"]["test_size"]
    total = tr + va + te
    return tr / total, va / total, te / total


def _fluxo_caixa(
    ax, x, y, w, h, texto=None, cor=_FLUXO_COR_CAIXA, titulo=None, fs=7.6, lw=0.8, ls="-", alinhar="center"
):
    """Caixa de cantos arredondados com título opcional em negrito. (x, y) = canto inferior esquerdo."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=cor,
            edgecolor=_FLUXO_COR_BORDA,
            linewidth=lw,
            linestyle=ls,
        )
    )
    tx = x + w / 2 if alinhar == "center" else x + 1.4
    if titulo and texto:
        ax.text(
            tx, y + h - 1.7, titulo, ha=alinhar, va="top", fontsize=fs + 0.4, fontweight="bold", color=_FLUXO_COR_TEXTO
        )
        ax.text(tx, y + h - 4.6, texto, ha=alinhar, va="top", fontsize=fs, color=_FLUXO_COR_TEXTO, linespacing=1.3)
    elif titulo:
        ax.text(
            tx, y + h / 2, titulo, ha=alinhar, va="center", fontsize=fs + 0.4, fontweight="bold", color=_FLUXO_COR_TEXTO
        )
    elif texto:
        ax.text(tx, y + h / 2, texto, ha=alinhar, va="center", fontsize=fs, color=_FLUXO_COR_TEXTO, linespacing=1.3)


def _fluxo_seta(ax, x0, y0, x1, y1, lw=1.0, estilo="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle=estilo,
            mutation_scale=9,
            linewidth=lw,
            color=_FLUXO_COR_BORDA,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _fluxo_rotulo_etapa(ax, x, y, w, h, numero, nome):
    _fluxo_caixa(ax, x, y, w, h, cor=_FLUXO_COR_ETAPA)
    ax.text(
        x + w / 2,
        y + h / 2 + 1.6,
        str(numero),
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=_FLUXO_COR_TEXTO,
    )
    ax.text(
        x + w / 2,
        y + h / 2 - 2.2,
        nome,
        ha="center",
        va="center",
        fontsize=7.4,
        color=_FLUXO_COR_TEXTO,
        linespacing=1.15,
    )


def _fluxo_chave(ax, x0, x1, y, texto, fs=6.9):
    """Colchete horizontal sob a barra de divisão, com texto centralizado abaixo."""
    ax.plot([x0, x0, x1, x1], [y + 1.0, y, y, y + 1.0], color=_FLUXO_COR_BORDA, linewidth=0.7)
    ax.text((x0 + x1) / 2, y - 0.8, texto, ha="center", va="top", fontsize=fs, color=_FLUXO_COR_TEXTO, linespacing=1.2)


def _fluxo_montar_figura(config, datasets):
    """Desenha a Figura 1 e devolve o objeto Figure (sem salvar)."""
    hpo = config.get("hpo", {})
    n_trials = hpo.get("n_trials", 20)
    n_trials_inf = (hpo.get("n_trials_by_model") or {}).get("Informer", n_trials)
    norm = config.get("evaluation", {}).get("norm_stats", "train")
    k_fam = _fluxo_janelas_por_familia(datasets)
    h_fam = _fluxo_horizontes_por_familia(datasets)
    nomes = list(datasets)
    caixa, seta, chave = _fluxo_caixa, _fluxo_seta, _fluxo_chave

    xl, wl = 1.0, 13.0  # coluna das etapas
    xc, wc = 17.0, 82.0  # coluna do conteúdo
    gap = 3.0

    linhas = [  # (nome da etapa, altura da linha)
        ("Dados", 10.0),
        ("Limpeza", 9.0),
        ("Divisão\ncronológica", 20.0),
        ("Otimização de\nhiperparâmetros", 11.0),
        ("Ajuste final\ndos modelos", 19.0),
        ("Previsão por\norigem móvel", 11.0),
        ("Métricas", 9.5),
        ("Testes\nestatísticos", 13.0),
    ]
    W = 100
    H = sum(alt for _, alt in linhas) + gap * (len(linhas) - 1) + 2.0
    fig = plt.figure(figsize=(6.3, 6.3 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    topo = H - 1.0
    ys = []
    for _, alt in linhas:
        y = topo - alt
        ys.append((y, alt))
        topo = y - gap

    for i, ((nome, _), (y, alt)) in enumerate(zip(linhas, ys), start=1):
        _fluxo_rotulo_etapa(ax, xl, y, wl, alt, i, nome)
        if i < len(linhas):
            seta(ax, xl + wl / 2, y, xl + wl / 2, ys[i][0] + ys[i][1])
        seta(ax, xl + wl, y + alt / 2, xc, y + alt / 2, lw=0.6, estilo="-")

    # 1. Dados -----------------------------------------------------------------------------------
    y, alt = ys[0]
    caixa(
        ax,
        xc,
        y,
        wc,
        alt,
        titulo=f"{len(nomes)} conjuntos públicos de referência",
        texto=(f"{', '.join(nomes)}\nprevisão univariada da coluna alvo OT, sem covariáveis"),
    )

    # 2. Limpeza ---------------------------------------------------------------------------------
    y, alt = ys[1]
    caixa(
        ax,
        xc,
        y,
        wc,
        alt,
        texto=(
            "ordenação no tempo, remoção de datas repetidas, sentinelas (−9999) como ausentes,\n"
            "grade regular da frequência e interpolação temporal; conferência de regularidade"
        ),
    )

    # 3. Divisão ---------------------------------------------------------------------------------
    y, alt = ys[2]
    caixa(ax, xc, y, wc, alt)
    ref = datasets.get("ETTh1") or next(iter(datasets.values()))
    p_tr, p_va, p_te = _fluxo_proporcoes_divisao(ref)
    bx, bw, bh = xc + 3.0, wc - 6.0, 3.6
    by = y + alt - 9.5
    x_va = bx + bw * p_tr
    x_te = x_va + bw * p_va
    x_fim = bx + bw
    for x0, x1, cor, txt, cor_txt in (
        (bx, x_va, _FLUXO_COR_TREINO, "treino", _FLUXO_COR_TEXTO),
        (x_va, x_te, _FLUXO_COR_VALIDACAO, "validação", "white"),
        (x_te, x_fim, _FLUXO_COR_TESTE, "teste", "white"),
    ):
        ax.add_patch(Rectangle((x0, by), x1 - x0, bh, facecolor=cor, edgecolor="white", linewidth=0.8))
        ax.text(
            (x0 + x1) / 2, by + bh / 2, txt, ha="center", va="center", fontsize=7.4, color=cor_txt, fontweight="bold"
        )
    # origens do teste (exemplo do conjunto de referência)
    r = ref["rolling"]
    k_ref = (r["test_size"] - ref["max_horizon"]) // r["step_size"] + 1
    escala = (x_fim - x_te) / r["test_size"]
    for k in range(k_ref):
        xo = x_te + k * r["step_size"] * escala
        ax.plot([xo, xo], [by + bh, by + bh + 1.1], color=_FLUXO_COR_TESTE, linewidth=0.6)
    ax.text(
        x_fim,
        by + bh + 1.4,
        f"origens $\\tau_k$ a cada $s$ = 1 semana",
        ha="right",
        va="bottom",
        fontsize=6.6,
        color=_FLUXO_COR_TEXTO,
    )
    ax.text(
        bx,
        by + bh + 1.4,
        "ETT: 12/4/4 meses; ECL e Weather: 70/10/20%",
        ha="left",
        va="bottom",
        fontsize=6.6,
        color=_FLUXO_COR_TEXTO,
    )
    chave(ax, bx, x_te, by - 1.3, "HPO: treina no treino e avalia\nem janelas da validação")
    chave(ax, x_te, x_fim, by - 1.3, "reservado à\navaliação final")
    ax.text(
        xc + wc / 2,
        y + 1.6,
        "ajuste final em treino + validação: parada antecipada das redes e escolha de α na validação",
        ha="center",
        va="bottom",
        fontsize=6.9,
        color=_FLUXO_COR_TEXTO,
        style="italic",
    )

    # 4. HPO -------------------------------------------------------------------------------------
    y, alt = ys[3]
    caixa(
        ax,
        xc,
        y,
        wc,
        alt,
        titulo="Optuna com amostrador TPE e semente fixa, uma busca por conjunto e modelo",
        texto=(
            f"MLP, LSTM, N-HiTS, Informer e a rede dos resíduos (NHITS_RES); {n_trials} tentativas "
            f"({n_trials_inf} no Informer)\n"
            "1ª tentativa = configuração de referência; horizonte do meio da lista; critério: MSE de validação"
        ),
    )

    # 5. Ajuste final ----------------------------------------------------------------------------
    y, alt = ys[4]
    col_gap = 1.6
    larguras = [15.0, 20.0, 20.0, wc - 15.0 - 20.0 - 20.0 - 3 * col_gap]
    xs = [xc]
    for w_ in larguras[:-1]:
        xs.append(xs[-1] + w_ + col_gap)
    familias = [
        ("Ingênuos", "Naive\nNaive sazonal\n\nsem ajuste", _FLUXO_COR_CAIXA),
        (
            "Estatísticos",
            "ARIMA e ETS: ajuste\núnico, estado atualizado\na cada origem\nProphet: reajuste\nem cada origem",
            _FLUXO_COR_CAIXA,
        ),
        ("Redes neurais", "MLP, LSTM, N-HiTS,\nInformer\n\nMIMO, um modelo por H,\ntreino único", _FLUXO_COR_CAIXA),
        (
            "Híbridos (rede N-HiTS)",
            "ARIMA + N-HiTS nos resíduos:\naditivo, α(H), blocos, blocos + α\n"
            "Prophet + N-HiTS\n"
            "ARIMA–N-HiTS com correção do\nerro de h passos (redes A e B; α)",
            _FLUXO_COR_DESTAQUE,
        ),
    ]
    for (tit, txt, cor), x_, w_ in zip(familias, xs, larguras):
        caixa(ax, x_, y, w_, alt, titulo=tit, texto=txt, cor=cor, fs=6.9)

    # 6. Previsão rolling ------------------------------------------------------------------------
    y, alt = ys[5]
    ks = ", ".join(f"{k} ({f})" for f, k in k_fam.items())
    hs = "; ".join(f"{f}: {', '.join(map(str, h))}" for f, h in h_fam.items())
    caixa(
        ax,
        xc,
        y,
        wc,
        alt,
        titulo="Mesmas origens para todos os modelos e horizontes",
        texto=f"K = {ks} janelas\nH = {hs}",
        fs=6.9,
    )

    # 7. Métricas --------------------------------------------------------------------------------
    y, alt = ys[6]
    base = "do bloco de treino" if norm == "train" else "da série inteira"
    caixa(
        ax,
        xc,
        y,
        wc,
        alt,
        titulo="MSE e MAE por janela, nos H primeiros passos",
        texto=f"escore z com média e desvio-padrão {base}; resumo: média ± desvio-padrão sobre as K janelas",
    )

    # 8. Testes ----------------------------------------------------------------------------------
    y, alt = ys[7]
    w2 = (wc - col_gap) / 2
    caixa(
        ax,
        xc,
        y,
        w2,
        alt,
        titulo="Par a par",
        texto=(
            "Diebold–Mariano com correção HLN\n"
            "(variância com $\\lceil H/s \\rceil - 1$ defasagens)\n"
            "Holm por conjunto, horizonte e métrica"
        ),
        fs=6.9,
    )
    caixa(
        ax,
        xc + w2 + col_gap,
        y,
        w2,
        alt,
        titulo="Comparação múltipla",
        texto=(
            "Friedman + Iman–Davenport por horizonte\n"
            "(blocos = conjuntos de dados, MSE)\n"
            "pós-teste com Holm; diferença crítica de Nemenyi"
        ),
        fs=6.9,
    )
    return fig


class ResultsPlotter:
    def __init__(self, config_path="config/main_config.yaml"):
        with open(BASE_DIR / config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.raw_dir = BASE_DIR / self.config["data_paths"]["raw"]
        self.metrics_dir = BASE_DIR / self.config["results_paths"]["metrics"]
        self.plots_dir = BASE_DIR / self.config["results_paths"]["plots"]
        self.forecast_hybrid = BASE_DIR / self.config["results_paths"]["forecasts"] / "hybrid"
        self.bronze_dir = BASE_DIR / self.config["data_paths"]["bronze"]
        self.forecast_dirs = {k: BASE_DIR / v for k, v in self.config["results_paths"].items()}
        self.protocol = get_protocol(self.config)

        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # Configuração visual padrão (Estilo Artigo Científico)
        plt.style.use("seaborn-v0_8-whitegrid")
        self.colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

    def plot_mse_benchmark(self, dataset_name):
        """Gera um gráfico de barras comparando o MSE por horizonte"""
        print(f"   📊 Gerando gráfico de barras de Benchmarking para {dataset_name}...")

        metrics_file = self.metrics_dir / f"{dataset_name}_evaluation_complete.csv"
        if not metrics_file.exists():
            print(f"   ⚠️ Arquivo de métricas não encontrado: {metrics_file}")
            return

        df = pd.read_csv(metrics_file)

        plt.figure(figsize=(12, 6))
        ax = plt_sns.barplot(data=df, x="Horizonte", y="MSE", hue="Modelo", palette="viridis")

        plt.title(f"Comparação de MSE por Horizonte de Previsão ({dataset_name})", fontsize=14, fontweight="bold")
        plt.xlabel("Horizonte de Previsão (Horas)", fontsize=12)
        plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
        plt.legend(title="Modelos", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()

        out_path = self.plots_dir / f"{dataset_name}_mse_benchmark.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"   ✅ Gráfico de barras salvo em: {out_path.name}")

    def plot_time_series_forecast(self, dataset_name):
        """Gera um gráfico de linhas mostrando a previsão final vs dados reais"""
        print(f"   📈 Gerando gráfico de linhas da previsão para {dataset_name}...")

        preds_file = self.forecast_hybrid / f"{dataset_name}_hybrid_predictions.csv"
        # Convenção dos datasets ETT (ETTh1, ETTh2, ETTm1, ETTm2): coluna de data
        # sempre "date" e alvo sempre "OT". Caminho montado a partir de data_paths.raw.
        raw_file = self.raw_dir / f"{dataset_name}.csv"
        date_column = "date"
        target_column = "OT"

        if not preds_file.exists() or not raw_file.exists():
            print("   ⚠️ Arquivos de previsão ou dados reais não encontrados.")
            return

        # Carrega dados reais e previsões do Híbrido e ARIMA
        df_preds = pd.read_csv(preds_file)
        df_preds["ds"] = pd.to_datetime(df_preds["ds"])

        df_raw = pd.read_csv(raw_file)
        df_raw = df_raw[[date_column, target_column]].copy()
        df_raw.columns = ["ds", "Real"]
        df_raw["ds"] = pd.to_datetime(df_raw["ds"])

        # Junta os dados
        df_plot = pd.merge(df_preds, df_raw, on="ds", how="inner")

        # Vamos focar apenas nos primeiros 192 pontos do período de teste para o gráfico não ficar confuso
        zoom_horizon = 192
        df_plot = df_plot.head(zoom_horizon)

        plt.figure(figsize=(14, 6))

        # Plota os dados reais
        plt.plot(df_plot["ds"], df_plot["Real"], label="Real (Gabarito)", color="black", linewidth=2)

        # Plota o ARIMA (Baseline)
        plt.plot(df_plot["ds"], df_plot["ARIMA"], label="ARIMA (Linear)", color="orange", linestyle="--", alpha=0.8)

        # Plota o Híbrido (Proposto)
        plt.plot(
            df_plot["ds"],
            df_plot["Hybrid_ARIMA_NHITS"],
            label="Híbrido (Proposto)",
            color="blue",
            linewidth=2,
            alpha=0.9,
        )

        plt.title(
            f"Previsão de Curto/Médio Prazo: Real vs Modelos ({dataset_name} - Primeiras {zoom_horizon}h do teste)",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Data/Hora", fontsize=12)
        plt.ylabel("Valor da Série", fontsize=12)
        plt.legend(loc="best", fontsize=11)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()

        out_path = self.plots_dir / f"{dataset_name}_forecast_lines.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"   ✅ Gráfico de linhas salvo em: {out_path.name}")

    # ==========================================================================
    # PROTOCOLO ROLLING
    # ==========================================================================
    def plot_mse_benchmark_rolling(self, dataset_name):
        """Barras com o MSE médio entre janelas por horizonte e barras de erro de ±1 desvio-padrão."""
        print(f"   📊 Gerando gráfico de barras (rolling) para {dataset_name}...")

        metrics_file = self.metrics_dir / f"{dataset_name}_evaluation_rolling.csv"
        if not metrics_file.exists():
            print(f"   ⚠️ Arquivo de métricas rolling não encontrado: {metrics_file}")
            return

        df = pd.read_csv(metrics_file)
        horizons = list(dict.fromkeys(df["Horizonte"]))
        models = list(dict.fromkeys(df["Modelo"]))
        n_windows = int(df["n_janelas"].max())

        x = np.arange(len(horizons))
        width = 0.8 / len(models)
        palette = plt_sns.color_palette("viridis", len(models))

        plt.figure(figsize=(14, 6))
        for i, model in enumerate(models):
            sub = df[df["Modelo"] == model].set_index("Horizonte").reindex(horizons)
            plt.bar(
                x + (i - (len(models) - 1) / 2) * width,
                sub["MSE_mean"],
                width,
                yerr=sub["MSE_std"],
                capsize=2,
                label=model,
                color=palette[i],
                error_kw={"elinewidth": 0.8},
            )

        norm = df["Normalizacao"].iloc[0] if "Normalizacao" in df.columns else "?"
        plt.title(
            f"MSE médio ± desvio-padrão entre {n_windows} janelas ({dataset_name}, normalização: {norm})",
            fontsize=14,
            fontweight="bold",
        )
        plt.xticks(x, horizons)
        plt.xlabel("Horizonte de Previsão (passos)", fontsize=12)
        plt.ylabel("MSE (z-score)", fontsize=12)
        plt.legend(title="Modelos", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()

        out_path = self.plots_dir / f"{dataset_name}_mse_benchmark_rolling.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"   ✅ Gráfico de barras salvo em: {out_path.name}")

    def plot_time_series_forecast_rolling(self, dataset_name, window=0, zoom_horizon=192):
        """Real vs ARIMA vs Híbrido nos primeiros `zoom_horizon` passos de uma janela do protocolo rolling."""
        print(f"   📈 Gerando gráfico de linhas (rolling) para {dataset_name}...")

        preds_file = self.forecast_hybrid / f"{dataset_name}_hybrid_rolling.csv"
        raw_file = self.raw_dir / f"{dataset_name}.csv"
        if not preds_file.exists() or not raw_file.exists():
            print("   ⚠️ Arquivos de previsão rolling ou dados reais não encontrados.")
            return

        df_preds = pd.read_csv(preds_file, parse_dates=["cutoff", "ds"])
        if "H" in df_preds.columns:
            # Híbrido por comprimento de previsão: usa o modelo treinado para o zoom (ou o menor H que o cobre)
            available = sorted(df_preds["H"].unique())
            used_h = next((h for h in available if h >= zoom_horizon), available[-1])
            df_preds = df_preds[df_preds["H"] == used_h]
        cutoffs = sorted(df_preds["cutoff"].unique())
        cutoff = cutoffs[window]
        df_win = df_preds[df_preds["cutoff"] == cutoff].sort_values("ds")

        # Mesma convenção ETT do gráfico single_split: coluna "date" e alvo "OT"
        df_raw = pd.read_csv(raw_file)[["date", "OT"]]
        df_raw.columns = ["ds", "Real"]
        df_raw["ds"] = pd.to_datetime(df_raw["ds"])
        df_plot = df_win.merge(df_raw, on="ds", how="inner").head(zoom_horizon)

        plt.figure(figsize=(14, 6))
        plt.plot(df_plot["ds"], df_plot["Real"], label="Real (Gabarito)", color="black", linewidth=2)
        plt.plot(df_plot["ds"], df_plot["ARIMA"], label="ARIMA (Linear)", color="orange", linestyle="--", alpha=0.8)
        plt.plot(
            df_plot["ds"],
            df_plot["Hybrid_ARIMA_NHITS"],
            label="Híbrido (Proposto)",
            color="blue",
            linewidth=2,
            alpha=0.9,
        )
        plt.title(
            f"Real vs Modelos ({dataset_name} - janela {window + 1} de {len(cutoffs)}, "
            f"origem após {pd.Timestamp(cutoff):%Y-%m-%d %H:%M}, primeiras {zoom_horizon}h)",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Data/Hora", fontsize=12)
        plt.ylabel("Valor da Série", fontsize=12)
        plt.legend(loc="best", fontsize=11)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()

        out_path = self.plots_dir / f"{dataset_name}_forecast_lines_rolling.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"   ✅ Gráfico de linhas salvo em: {out_path.name}")

    # ==========================================================================
    # REAL x PREVISÕES (ARIMA, N-HiTS e híbridos) NO PROTOCOLO ROLLING
    # ==========================================================================
    def _load_actuals(self, dataset_name):
        """Série real (ds, Real) da camada bronze, a mesma usada na avaliação; cai para raw se não houver."""
        info = DATASETS_INFO.get(dataset_name, {})
        date_col, target_col = info.get("date_column", "date"), info.get("target_column", "OT")
        for folder in (getattr(self, "bronze_dir", None), self.raw_dir):
            if folder is not None and (folder / f"{dataset_name}.csv").exists():
                df = pd.read_csv(folder / f"{dataset_name}.csv", usecols=[date_col, target_col])
                df.columns = ["ds", "Real"]
                df["ds"] = pd.to_datetime(df["ds"])
                return df.sort_values("ds").reset_index(drop=True), target_col
        return None, target_col

    def _load_comparison_forecasts(self, dataset_name):
        """
        Lê, para cada modelo de COMPARISON_MODELS, o arquivo rolling de origem.
        Devolve {coluna: DataFrame(cutoff, ds, [H], coluna)}; modelos sem arquivo ficam de fora com aviso.
        """
        loaded, cache = {}, {}
        for model in COMPARISON_MODELS:
            col = model["coluna"]
            for dir_key, suffix in model["fontes"]:
                path = self.forecast_dirs.get(dir_key)
                path = path / f"{dataset_name}_{suffix}_rolling.csv" if path is not None else None
                if path is None or not path.exists():
                    continue
                if path not in cache:
                    cache[path] = pd.read_csv(path, parse_dates=["cutoff", "ds"])
                df = cache[path]
                if col in df.columns:
                    keep = ["cutoff", "ds"] + (["H"] if "H" in df.columns else []) + [col]
                    loaded[col] = df[keep]
                    break
            else:
                print(f"   ⚠️ {model['rotulo']}: coluna {col} não encontrada nas previsões rolling de {dataset_name}.")
        return loaded

    @staticmethod
    def _select_windows(cutoffs, windows):
        """'auto' = primeira, do meio e última janela; ou uma lista de índices (negativos contam do fim)."""
        n = len(cutoffs)
        if windows == "auto":
            idx = [0, n // 2, n - 1]
        elif windows == "all":
            idx = list(range(n))
        else:
            idx = [i % n for i in windows]
        return list(dict.fromkeys(i for i in idx if 0 <= i < n))

    @staticmethod
    def _draw_comparison(per_model, models, real_by_ds, cutoffs, win_idx, h, ctx, target_col):
        """Uma figura com um painel por janela: histórico (cinza), Real e as previsões de `models`."""
        fig, axes = plt.subplots(len(win_idx), 1, figsize=(7.0, 2.3 * len(win_idx)), squeeze=False)
        for ax, w in zip(axes[:, 0], win_idx):
            cutoff = pd.Timestamp(cutoffs[w])
            pos = real_by_ds.index.searchsorted(cutoff, side="right")
            hist = real_by_ds.iloc[max(0, pos - ctx) : pos]
            fut = real_by_ds.iloc[pos : pos + h]
            ax.plot(hist.index, hist.values, color=REAL_STYLE["cor"], lw=0.9, alpha=0.45)
            ax.plot(fut.index, fut.values, color=REAL_STYLE["cor"], lw=REAL_STYLE["lw"], label=REAL_STYLE["rotulo"])
            for model in models:
                df = per_model.get(model["coluna"])
                if df is None:
                    continue
                sub = df[df["cutoff"] == cutoff].sort_values("ds").head(h)
                if sub.empty or sub[model["coluna"]].isna().all():
                    continue
                ax.plot(
                    sub["ds"],
                    sub[model["coluna"]],
                    color=model["cor"],
                    ls=model["estilo"],
                    lw=model.get("lw", 1.1),
                    label=model["rotulo"],
                )
            ax.axvline(cutoff, color="0.5", ls=":", lw=0.8)
            ax.text(
                0.01,
                0.97,
                f"H = {h} passos · janela {w + 1} de {len(cutoffs)} · origem após {cutoff:%d/%m/%Y %H:%M}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
            )
            ax.set_ylabel(target_col, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.tick_params(axis="x", labelrotation=20)  # cada janela tem as próprias datas: rótulos em todos os painéis
            ax.grid(True, ls=":", alpha=0.6)
        axes[-1, 0].set_xlabel("Data", fontsize=9)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        for ax in axes[1:, 0]:
            for hd, lb in zip(*ax.get_legend_handles_labels()):
                if lb not in labels:
                    handles.append(hd)
                    labels.append(lb)
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.06 / len(win_idx) - 0.02))
        return fig

    def plot_forecast_comparison(
        self, dataset_name, horizons=None, windows="auto", context=None, formats=("pdf", "png")
    ):
        """
        Real x ARIMA x N-HiTS x UM híbrido, em janelas do protocolo rolling.
        Uma figura por horizonte H e por híbrido de HYBRID_MODELS, com um painel por janela. Em cada H, as redes e os híbridos usam o modelo
        treinado para ele (mesma regra da avaliação: menor H treinado que cobre o horizonte).

        - horizons: lista de H (padrão: os H presentes nas previsões; sem eles, forecast_horizon do DATASETS_INFO).
        - windows: "auto" (primeira, do meio e última), "all" ou lista de índices de janela.
        - context: quantos passos reais antes da origem mostrar (padrão: min(H, 2 x período sazonal)).
        - Sem título na figura: a legenda da dissertação vai no \\caption do LaTeX.
        Saída: results/plots/comparacao_previsoes/{dataset}/{dataset}_H{H}_{híbrido}.{pdf,png}
        """
        print(f"   📈 Gerando gráficos Real x ARIMA x N-HiTS x híbridos para {dataset_name}...")
        df_real, target_col = self._load_actuals(dataset_name)
        if df_real is None:
            print(f"   ⚠️ Série real de {dataset_name} não encontrada.")
            return []
        forecasts = self._load_comparison_forecasts(dataset_name)
        if not forecasts:
            print("   ⚠️ Nenhuma previsão rolling encontrada para os modelos da comparação.")
            return []

        info = DATASETS_INFO.get(dataset_name, {})
        if horizons is None:
            # H efetivamente treinados nas previsões (a execução pode vir de outra branch/config);
            # sem coluna H em nenhum arquivo, usa forecast_horizon do DATASETS_INFO
            horizons = sorted(
                {int(h) for df in forecasts.values() if "H" in df.columns for h in df["H"].unique()}
            ) or info.get("forecast_horizon", [])
        season = int(info.get("seasonal_period", 24))
        cutoffs = sorted(set().union(*(set(df["cutoff"].unique()) for df in forecasts.values())))
        win_idx = self._select_windows(cutoffs, windows)
        out_dir = self.plots_dir / "comparacao_previsoes" / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        real_by_ds = df_real.set_index("ds")["Real"]
        written = []

        for h in horizons:
            # Coluna de cada modelo no horizonte h (modelo treinado para h, ou o menor H que o cobre)
            per_model = {}
            for model in COMPARISON_MODELS:
                df = forecasts.get(model["coluna"])
                if df is None:
                    continue
                if "H" in df.columns:
                    try:
                        used = pick_model_horizon(df["H"].unique(), h)
                    except ValueError:
                        print(f"   ⚠️ H={h}: sem modelo treinado para {model['rotulo']}.")
                        continue
                    df = df[df["H"] == used]
                per_model[model["coluna"]] = df
            if not per_model:
                continue

            ctx = context if context is not None else min(h, 2 * season)
            for hybrid in HYBRID_MODELS:
                if hybrid["coluna"] not in per_model:
                    continue
                models = BASE_MODELS + [{**HYBRID_STYLE, **hybrid}]
                fig = self._draw_comparison(per_model, models, real_by_ds, cutoffs, win_idx, h, ctx, target_col)
                stem = f"{dataset_name}_H{h}_{hybrid['arquivo']}"
                for ext in formats:
                    out_path = out_dir / f"{stem}.{ext}"
                    fig.savefig(out_path, dpi=300, bbox_inches="tight")
                    written.append(out_path)
                plt.close(fig)
                print(f"   ✅ H={h}: {dataset_name}/{stem}.{{{','.join(formats)}}}")
        return written

    def plot_experimental_flow(self, output_dir=None, datasets=None, formats=("pdf", "png")):
        """Figura 1 da dissertação: fluxo do protocolo experimental (fig_met_fluxo.pdf/.png).

        Lê só DATASETS_INFO e o main_config.yaml (self.config); não depende de resultados. Desenha com o
        estilo padrão do matplotlib e fonte serifada, isolado do estilo seaborn usado nos demais gráficos.
        Devolve a lista de arquivos salvos.
        """
        out_dir = Path(output_dir) if output_dir else FLOW_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        with plt.style.context("default"), plt.rc_context(_FLUXO_RC):
            fig = _fluxo_montar_figura(self.config, datasets or DATASETS_INFO)
            for ext in formats:
                path = out_dir / f"{FLOW_FIGURE_NAME}.{ext}"
                fig.savefig(path, dpi=300 if ext == "png" else None)
                print(f"✅ Figura salva em: {path}")
                saved.append(path)
            plt.close(fig)
        return saved

    def run(self):
        print("\n🎨 [PASSO 5] Gerando Visualizações para o Artigo Científico")
        print(f"   Protocolo: {self.protocol}")
        rolling = self.protocol == "rolling"
        metrics_name = "evaluation_rolling" if rolling else "evaluation_complete"
        hybrid_name = "hybrid_rolling" if rolling else "hybrid_predictions"

        # DATASET=<nome> ou DATASET=ALL; sem a variável, usa os datasets do experimento (PF_DATASETS/EXECUTION_LIST)
        target_dataset = os.getenv("DATASET", "").strip()

        if target_dataset.upper() == "ALL":
            print("🚀 Modo BATCH detectado: Filtrando datasets com dados PRONTOS para plotagem...")
            datasets_to_run = []

            # Só adiciona na fila se os arquivos já existirem nas pastas
            for raw_csv in self.raw_dir.glob("*.csv"):
                ds = raw_csv.stem
                metrics_ok = (self.metrics_dir / f"{ds}_{metrics_name}.csv").exists()
                hybrid_ok = (self.forecast_hybrid / f"{ds}_{hybrid_name}.csv").exists()

                if metrics_ok and hybrid_ok:
                    datasets_to_run.append(ds)

            if not datasets_to_run:
                print("   ⚠️ Nenhum dataset possui arquivos de métricas e previsões gerados ainda.")
                return
            else:
                print(f"   ✅ Datasets validados e prontos: {', '.join(datasets_to_run)}")
        elif target_dataset:
            datasets_to_run = [target_dataset]
        else:
            datasets_to_run = list(get_datasets(self.protocol if rolling else None))

        for ds_name in datasets_to_run:
            print(f"\n🖼️  Processando imagens para: {ds_name}")
            try:
                if rolling:
                    self.plot_mse_benchmark_rolling(ds_name)
                    self.plot_time_series_forecast_rolling(ds_name)
                    self.plot_forecast_comparison(ds_name)
                else:
                    self.plot_mse_benchmark(ds_name)
                    self.plot_time_series_forecast(ds_name)
            except Exception as e:
                print(f"   ❌ Erro ao gerar gráficos para {ds_name}: {e}")

        print("-" * 60 + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Gera os gráficos de resultados (padrão) ou a Figura 1 da dissertação (--fluxo)."
    )
    parser.add_argument(
        "--fluxo",
        action="store_true",
        help="Gera só a Figura 1 (fluxo do protocolo experimental), sem os gráficos de resultados.",
    )
    parser.add_argument(
        "--saida",
        default=None,
        help="Com --fluxo: pasta de saída da Figura 1 (padrão: results/figures). Ex.: a pasta imagens/ da dissertação.",
    )
    args = parser.parse_args(argv)

    plotter = ResultsPlotter()
    if args.fluxo:
        plotter.plot_experimental_flow(output_dir=args.saida)
    else:
        plotter.run()


if __name__ == "__main__":
    main()
