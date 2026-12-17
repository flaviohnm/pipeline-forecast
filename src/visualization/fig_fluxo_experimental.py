"""
Figura 1 da dissertação (Capítulo 3, \\label{fig:met-fluxo}): fluxo do protocolo experimental.

A figura é montada a partir da configuração do experimento, para não divergir do que o código faz:
- conjuntos de dados, divisão treino/validação/teste, passo entre origens e número de janelas K:
  DATASETS_INFO (src/utils/general.py);
- normalização das métricas, orçamento do HPO e variantes dos híbridos: config/main_config.yaml.

Não lê resultados nem dados: pode ser gerada antes ou depois da execução, em qualquer máquina.

Uso:
    poetry run python src/visualization/fig_fluxo_experimental.py
    poetry run python src/visualization/fig_fluxo_experimental.py --saida C:/Projetos/Mestrado/dissertacao/imagens

Saída: fig_met_fluxo.pdf (vetorial, para o LaTeX) e fig_met_fluxo.png (conferência rápida),
por padrão em results/figures/. No LaTeX: \\includegraphics[width=\\textwidth]{imagens/fig_met_fluxo.pdf}
"""
import argparse
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.utils.general import DATASETS_INFO  # noqa: E402

NOME_ARQUIVO = "fig_met_fluxo"

# Tons de cinza com um acento discreto: a figura precisa ler bem impressa em preto e branco.
COR_TEXTO = "#1a1a1a"
COR_BORDA = "#4d4d4d"
COR_ETAPA = "#e8e8e8"
COR_CAIXA = "#ffffff"
COR_DESTAQUE = "#dbe6f1"  # híbridos: foco da dissertação
COR_TREINO = "#bfbfbf"
COR_VALIDACAO = "#8c8c8c"
COR_TESTE = "#404040"


# ----------------------------------------------------------------------------------------------
# Informações tiradas da configuração
# ----------------------------------------------------------------------------------------------
def familia(nome):
    """Agrupa os conjuntos com o mesmo protocolo (ETTh1/ETTh2 -> ETTh; ETTm1/ETTm2 -> ETTm)."""
    return nome[:4] if nome.startswith("ETT") else nome


def janelas_por_familia(datasets):
    """K = floor((n_teste - H_max) / s) + 1 por família, como em get_rolling_origins."""
    out = OrderedDict()
    for nome, info in datasets.items():
        r = info["rolling"]
        k = (r["test_size"] - info["max_horizon"]) // r["step_size"] + 1
        out.setdefault(familia(nome), k)
    return out


def horizontes_por_familia(datasets):
    out = OrderedDict()
    for nome, info in datasets.items():
        out.setdefault(familia(nome), info["forecast_horizon"])
    return out


def proporcoes_divisao(info):
    tr, va, te = info["train_size"], info["rolling"]["val_size"], info["rolling"]["test_size"]
    total = tr + va + te
    return tr / total, va / total, te / total


def carregar_config():
    with open(BASE_DIR / "config" / "main_config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------------------------------------------------------------------------
# Primitivas de desenho
# ----------------------------------------------------------------------------------------------
def caixa(ax, x, y, w, h, texto=None, cor=COR_CAIXA, titulo=None, fs=7.6, lw=0.8, ls="-", alinhar="center"):
    """Caixa de cantos arredondados com título opcional em negrito. (x, y) = canto inferior esquerdo."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=cor, edgecolor=COR_BORDA,
            linewidth=lw, linestyle=ls,
        )
    )
    tx = x + w / 2 if alinhar == "center" else x + 1.4
    if titulo and texto:
        ax.text(tx, y + h - 1.7, titulo, ha=alinhar, va="top", fontsize=fs + 0.4, fontweight="bold", color=COR_TEXTO)
        ax.text(tx, y + h - 4.6, texto, ha=alinhar, va="top", fontsize=fs, color=COR_TEXTO, linespacing=1.3)
    elif titulo:
        ax.text(tx, y + h / 2, titulo, ha=alinhar, va="center", fontsize=fs + 0.4, fontweight="bold", color=COR_TEXTO)
    elif texto:
        ax.text(tx, y + h / 2, texto, ha=alinhar, va="center", fontsize=fs, color=COR_TEXTO, linespacing=1.3)


def seta(ax, x0, y0, x1, y1, lw=1.0, estilo="-|>"):
    ax.add_patch(
        FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=estilo, mutation_scale=9, linewidth=lw, color=COR_BORDA,
                        shrinkA=0, shrinkB=0)
    )


def rotulo_etapa(ax, x, y, w, h, numero, nome):
    caixa(ax, x, y, w, h, cor=COR_ETAPA)
    ax.text(x + w / 2, y + h / 2 + 1.6, str(numero), ha="center", va="center", fontsize=11, fontweight="bold",
            color=COR_TEXTO)
    ax.text(x + w / 2, y + h / 2 - 2.2, nome, ha="center", va="center", fontsize=7.4, color=COR_TEXTO,
            linespacing=1.15)


def chave(ax, x0, x1, y, texto, fs=6.9):
    """Colchete horizontal sob a barra de divisão, com texto centralizado abaixo."""
    ax.plot([x0, x0, x1, x1], [y + 1.0, y, y, y + 1.0], color=COR_BORDA, linewidth=0.7)
    ax.text((x0 + x1) / 2, y - 0.8, texto, ha="center", va="top", fontsize=fs, color=COR_TEXTO, linespacing=1.2)


# ----------------------------------------------------------------------------------------------
# Figura
# ----------------------------------------------------------------------------------------------
def montar_figura(config=None, datasets=None):
    config = config or carregar_config()
    datasets = datasets or DATASETS_INFO
    hpo = config.get("hpo", {})
    n_trials = hpo.get("n_trials", 20)
    n_trials_inf = (hpo.get("n_trials_by_model") or {}).get("Informer", n_trials)
    norm = config.get("evaluation", {}).get("norm_stats", "train")
    k_fam = janelas_por_familia(datasets)
    h_fam = horizontes_por_familia(datasets)
    nomes = list(datasets)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,  # fontes TrueType embutidas (texto selecionável no PDF)
    })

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
        rotulo_etapa(ax, xl, y, wl, alt, i, nome)
        if i < len(linhas):
            seta(ax, xl + wl / 2, y, xl + wl / 2, ys[i][0] + ys[i][1])
        seta(ax, xl + wl, y + alt / 2, xc, y + alt / 2, lw=0.6, estilo="-")

    # 1. Dados -----------------------------------------------------------------------------------
    y, alt = ys[0]
    caixa(
        ax, xc, y, wc, alt,
        titulo=f"{len(nomes)} conjuntos públicos de referência",
        texto=(f"{', '.join(nomes)}\n"
               "previsão univariada da coluna alvo OT, sem covariáveis"),
    )

    # 2. Limpeza ---------------------------------------------------------------------------------
    y, alt = ys[1]
    caixa(
        ax, xc, y, wc, alt,
        texto=("ordenação no tempo, remoção de datas repetidas, sentinelas (−9999) como ausentes,\n"
               "grade regular da frequência e interpolação temporal; conferência de regularidade"),
    )

    # 3. Divisão ---------------------------------------------------------------------------------
    y, alt = ys[2]
    caixa(ax, xc, y, wc, alt)
    ref = datasets.get("ETTh1") or next(iter(datasets.values()))
    p_tr, p_va, p_te = proporcoes_divisao(ref)
    bx, bw, bh = xc + 3.0, wc - 6.0, 3.6
    by = y + alt - 9.5
    x_va = bx + bw * p_tr
    x_te = x_va + bw * p_va
    x_fim = bx + bw
    for x0, x1, cor, txt, cor_txt in (
        (bx, x_va, COR_TREINO, "treino", COR_TEXTO),
        (x_va, x_te, COR_VALIDACAO, "validação", "white"),
        (x_te, x_fim, COR_TESTE, "teste", "white"),
    ):
        ax.add_patch(Rectangle((x0, by), x1 - x0, bh, facecolor=cor, edgecolor="white", linewidth=0.8))
        ax.text((x0 + x1) / 2, by + bh / 2, txt, ha="center", va="center", fontsize=7.4, color=cor_txt,
                fontweight="bold")
    # origens do teste (exemplo do conjunto de referência)
    r = ref["rolling"]
    k_ref = (r["test_size"] - ref["max_horizon"]) // r["step_size"] + 1
    escala = (x_fim - x_te) / r["test_size"]
    for k in range(k_ref):
        xo = x_te + k * r["step_size"] * escala
        ax.plot([xo, xo], [by + bh, by + bh + 1.1], color=COR_TESTE, linewidth=0.6)
    ax.text(x_fim, by + bh + 1.4, f"origens $\\tau_k$ a cada $s$ = 1 semana", ha="right", va="bottom",
            fontsize=6.6, color=COR_TEXTO)
    ax.text(bx, by + bh + 1.4, "ETT: 12/4/4 meses; ECL e Weather: 70/10/20%", ha="left", va="bottom",
            fontsize=6.6, color=COR_TEXTO)
    chave(ax, bx, x_te, by - 1.3, "HPO: treina no treino e avalia\nem janelas da validação")
    chave(ax, x_te, x_fim, by - 1.3, "reservado à\navaliação final")
    ax.text(xc + wc / 2, y + 1.6,
            "ajuste final em treino + validação: parada antecipada das redes e escolha de α na validação",
            ha="center", va="bottom", fontsize=6.9, color=COR_TEXTO, style="italic")

    # 4. HPO -------------------------------------------------------------------------------------
    y, alt = ys[3]
    caixa(
        ax, xc, y, wc, alt,
        titulo="Optuna com amostrador TPE e semente fixa, uma busca por conjunto e modelo",
        texto=(f"MLP, LSTM, N-HiTS, Informer e a rede dos resíduos (NHITS_RES); {n_trials} tentativas "
               f"({n_trials_inf} no Informer)\n"
               "1ª tentativa = configuração de referência; horizonte do meio da lista; critério: MSE de validação"),
    )

    # 5. Ajuste final ----------------------------------------------------------------------------
    y, alt = ys[4]
    col_gap = 1.6
    larguras = [15.0, 20.0, 20.0, wc - 15.0 - 20.0 - 20.0 - 3 * col_gap]
    xs = [xc]
    for w_ in larguras[:-1]:
        xs.append(xs[-1] + w_ + col_gap)
    familias = [
        ("Ingênuos", "Naive\nNaive sazonal\n\nsem ajuste", COR_CAIXA),
        ("Estatísticos", "ARIMA e ETS: ajuste\núnico, estado atualizado\na cada origem\n"
                         "Prophet: reajuste\nem cada origem", COR_CAIXA),
        ("Redes neurais", "MLP, LSTM, N-HiTS,\nInformer\n\nMIMO, um modelo por H,\ntreino único", COR_CAIXA),
        ("Híbridos (rede N-HiTS)", "ARIMA + N-HiTS nos resíduos:\naditivo, α(H), blocos, blocos + α\n"
                                   "Prophet + N-HiTS\n"
                                   "ARIMA–N-HiTS com correção do\nerro de h passos (redes A e B; α)",
         COR_DESTAQUE),
    ]
    for (tit, txt, cor), x_, w_ in zip(familias, xs, larguras):
        caixa(ax, x_, y, w_, alt, titulo=tit, texto=txt, cor=cor, fs=6.9)

    # 6. Previsão rolling ------------------------------------------------------------------------
    y, alt = ys[5]
    ks = ", ".join(f"{k} ({f})" for f, k in k_fam.items())
    hs = "; ".join(f"{f}: {', '.join(map(str, h))}" for f, h in h_fam.items())
    caixa(
        ax, xc, y, wc, alt,
        titulo="Mesmas origens para todos os modelos e horizontes",
        texto=f"K = {ks} janelas\nH = {hs}",
        fs=6.9,
    )

    # 7. Métricas --------------------------------------------------------------------------------
    y, alt = ys[6]
    base = "do bloco de treino" if norm == "train" else "da série inteira"
    caixa(
        ax, xc, y, wc, alt,
        titulo="MSE e MAE por janela, nos H primeiros passos",
        texto=f"escore z com média e desvio-padrão {base}; resumo: média ± desvio-padrão sobre as K janelas",
    )

    # 8. Testes ----------------------------------------------------------------------------------
    y, alt = ys[7]
    w2 = (wc - col_gap) / 2
    caixa(
        ax, xc, y, w2, alt,
        titulo="Par a par",
        texto=("Diebold–Mariano com correção HLN\n"
               "(variância com $\\lceil H/s \\rceil - 1$ defasagens)\n"
               "Holm por conjunto, horizonte e métrica"),
        fs=6.9,
    )
    caixa(
        ax, xc + w2 + col_gap, y, w2, alt,
        titulo="Comparação múltipla",
        texto=("Friedman + Iman–Davenport por horizonte\n"
               "(blocos = conjuntos de dados, MSE)\n"
               "pós-teste com Holm; diferença crítica de Nemenyi"),
        fs=6.9,
    )
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gera a Figura 1 (fluxo do protocolo experimental).")
    parser.add_argument("--saida", default=str(BASE_DIR / "results" / "figures"),
                        help="Pasta de saída (padrão: results/figures). Ex.: a pasta imagens/ da dissertação.")
    args = parser.parse_args(argv)
    out_dir = Path(args.saida)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = montar_figura()
    for ext in ("pdf", "png"):
        path = out_dir / f"{NOME_ARQUIVO}.{ext}"
        fig.savefig(path, dpi=300 if ext == "png" else None)
        print(f"✅ Figura salva em: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
