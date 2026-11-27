import csv
import io
import json
import math
import statistics
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st


# ==============================================================================
# 1. MODELO DE DADOS E MOTOR DE CÁLCULO (7d, 14d, 30d + IL CONCENTRADO)
# ==============================================================================

@dataclass
class DailyPoolSnapshot:
    date: str          # YYYY-MM-DD
    chain: str         # "bnb" | "robinhood"
    version: str       # "v2" | "v3" | "v4"
    pool_id: str
    pair: str          # ex: "BNB/USDT" ou "ETH/USDG"
    fee_tier: float    # ex: 0.0005 para 0.05%
    tvl_usd: float
    volume_24h_usd: float
    rel_price: float   # preço de token0 em termos de token1
    active_liq_share: float = 0.25


def il_standard(price_ratio: float) -> float:
    """IL teórico em AMM full-range (valor negativo, ex: -0.057 para 2x)."""
    if price_ratio <= 0:
        return -1.0
    return (2.0 * math.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0


def il_concentrated_approx(price_ratio: float, half_width_pct: float = 0.15) -> float:
    """
    Aproximação para posição concentrada simétrica [1 - w, 1 + w].
    Quando o preço cruza o limite, trava a divergência no limite com amplificação
    proporcional à concentração.
    """
    w = max(0.005, min(half_width_pct, 0.90))
    low = 1.0 - w
    high = 1.0 + w
    clamped_ratio = max(low, min(high, price_ratio))

    base_il = il_standard(clamped_ratio)
    concentration_mult = 1.0 / math.sqrt(2.0 * w)
    return max(-0.95, base_il * concentration_mult)


def realized_volatility(prices: List[float]) -> float:
    """Desvio padrão dos retornos logarítmicos diários."""
    if len(prices) < 2:
        return 0.0
    log_returns = []
    for i in range(1, len(prices)):
        if prices[i - 1] > 0 and prices[i] > 0:
            log_returns.append(math.log(prices[i] / prices[i - 1]))
    if len(log_returns) < 2:
        return 0.0
    return statistics.stdev(log_returns)


def analyze_pool_window(
    window_snaps: List[DailyPoolSnapshot],
    days: int,
    range_width_pct: float = 0.15,
) -> Optional[Dict]:
    """Calcula métricas de rendimento de taxas e IL para uma janela (7, 14 ou 30d)."""
    if len(window_snaps) < 2:
        return None

    ordered = sorted(window_snaps, key=lambda s: s.date)
    start_snap = ordered[0]
    end_snap = ordered[-1]

    avg_tvl = statistics.mean(max(s.tvl_usd, 1.0) for s in ordered)
    avg_vol = statistics.mean(max(s.volume_24h_usd, 0.0) for s in ordered)
    avg_fee = ordered[-1].fee_tier
    avg_share = statistics.mean(max(0.02, min(s.active_liq_share, 1.0)) for s in ordered)

    # Ganho proporcional de concentração ajustado pela largura da faixa escolhida
    width_factor = max(0.35, min(2.5, 0.15 / max(range_width_pct, 0.01)))
    concentration_boost = min(10.0, (1.0 / avg_share) * width_factor)
    est_daily_fee_rate = ((avg_vol * avg_fee) / avg_tvl) * concentration_boost

    p_start = max(start_snap.rel_price, 1e-12)
    p_end = max(end_snap.rel_price, 1e-12)
    price_ratio = p_end / p_start

    in_range = (1.0 - range_width_pct) <= price_ratio <= (1.0 + range_width_pct)
    in_range_factor = 1.0 if in_range else 0.35

    effective_daily_fee_rate = est_daily_fee_rate * in_range_factor

    il_window = il_concentrated_approx(price_ratio, half_width_pct=range_width_pct)
    amortized_daily_il = il_window / max(days, 1)

    vol_daily = realized_volatility([s.rel_price for s in ordered])
    vol_to_tvl = avg_vol / avg_tvl

    return {
        "days": days,
        "avg_tvl_usd": avg_tvl,
        "avg_vol_usd": avg_vol,
        "vol_to_tvl": vol_to_tvl,
        "price_ratio": price_ratio,
        "price_change_pct": (price_ratio - 1.0) * 100.0,
        "in_range": in_range,
        "est_daily_fee_rate": effective_daily_fee_rate,
        "il_window": il_window,
        "amortized_daily_il": amortized_daily_il,
        "daily_vol": vol_daily,
    }


def score_pool_today(
    pool_snaps: List[DailyPoolSnapshot],
    as_of_date: str,
    min_tvl_usd: float = 50_000.0,
    range_width_pct: float = 0.15,
    window_weights: Optional[Dict[int, float]] = None,
) -> Optional[Dict]:
    """Combina janelas de 7d, 14d e 30d em um Score Líquido Diário."""
    relevant = [s for s in pool_snaps if s.date <= as_of_date]
    if not relevant:
        return None

    ordered = sorted(relevant, key=lambda s: s.date)
    latest = ordered[-1]

    if latest.tvl_usd < min_tvl_usd:
        return None

    w7 = analyze_pool_window(ordered[-7:], 7, range_width_pct)
    w14 = analyze_pool_window(ordered[-14:], 14, range_width_pct)
    w30 = analyze_pool_window(ordered[-30:], 30, range_width_pct)

    windows = [w for w in (w7, w14, w30) if w is not None]
    if not windows:
        return None

    default_w = window_weights or {7: 0.45, 14: 0.35, 30: 0.20}
    raw_weights = [default_w.get(w["days"], 0.33) for w in windows]
    total_w = sum(raw_weights) or 1.0
    weights = [wt / total_w for wt in raw_weights]

    weighted_fee = sum(w["est_daily_fee_rate"] * wt for w, wt in zip(windows, weights))
    weighted_il_drag = sum(w["amortized_daily_il"] * wt for w, wt in zip(windows, weights))
    weighted_vol = sum(w["daily_vol"] * wt for w, wt in zip(windows, weights))

    volume_decay_penalty = 0.0
    if w7 and w30 and w30["avg_vol_usd"] > 0:
        vol_ratio_7_30 = w7["avg_vol_usd"] / w30["avg_vol_usd"]
        if vol_ratio_7_30 < 0.65:
            volume_decay_penalty = (0.65 - vol_ratio_7_30) * 0.002

    vol_penalty = weighted_vol * 0.03
    net_daily_score = weighted_fee + weighted_il_drag - vol_penalty - volume_decay_penalty

    # Diagnóstico textual rápido
    in_range_all = all(w["in_range"] for w in windows)
    if abs(w30["il_window"] if w30 else 0.0) < 0.001:
        regime = "Estável / IL mínimo"
    elif in_range_all and net_daily_score > 0:
        regime = "Dentro da faixa / Fluxo saudável"
    elif not in_range_all:
        regime = "Alerta: Preço testou/saiu da faixa"
    else:
        regime = "Volatilidade elevada vs. Taxas"

    return {
        "date": latest.date,
        "chain": latest.chain,
        "version": latest.version,
        "pool_id": latest.pool_id,
        "pair": latest.pair,
        "fee_pct": latest.fee_tier * 100.0,
        "tvl_usd": latest.tvl_usd,
        "vol_24h_usd": latest.volume_24h_usd,
        "rel_price": latest.rel_price,
        "est_daily_fee_pct": weighted_fee * 100.0,
        "est_apr_pct": weighted_fee * 365.0 * 100.0,
        "il_7d_pct": (w7["il_window"] * 100.0) if w7 else 0.0,
        "il_14d_pct": (w14["il_window"] * 100.0) if w14 else 0.0,
        "il_30d_pct": (w30["il_window"] * 100.0) if w30 else 0.0,
        "px_chg_7d_pct": w7["price_change_pct"] if w7 else 0.0,
        "px_chg_14d_pct": w14["price_change_pct"] if w14 else 0.0,
        "px_chg_30d_pct": w30["price_change_pct"] if w30 else 0.0,
        "vol_to_tvl_7d": w7["vol_to_tvl"] if w7 else 0.0,
        "in_range_7d": w7["in_range"] if w7 else True,
        "in_range_14d": w14["in_range"] if w14 else True,
        "in_range_30d": w30["in_range"] if w30 else True,
        "net_daily_score_pct": net_daily_score * 100.0,
        "regime": regime,
    }


def load_snapshots_from_df(df: pd.DataFrame) -> List[DailyPoolSnapshot]:
    snaps: List[DailyPoolSnapshot] = []
    for _, row in df.iterrows():
        snaps.append(
            DailyPoolSnapshot(
                date=str(row["date"]).strip(),
                chain=str(row["chain"]).strip().lower(),
                version=str(row["version"]).strip().lower(),
                pool_id=str(row["pool_id"]).strip(),
                pair=str(row["pair"]).strip(),
                fee_tier=float(row["fee_tier"]),
                tvl_usd=float(row["tvl_usd"]),
                volume_24h_usd=float(row["volume_24h_usd"]),
                rel_price=float(row["rel_price"]),
                active_liq_share=float(row.get("active_liq_share", 0.25)),
            )
        )
    return snaps


def generate_demo_snapshots(as_of: datetime) -> List[DailyPoolSnapshot]:
    """Gera 35 dias de dados realistas para BNB Chain e Robinhood Chain."""
    snaps: List[DailyPoolSnapshot] = []
    specs = [
        ("bnb", "v3", "0xbnb_usdt_005", "BNB/USDT", 0.0005, 8_500_000, 4_200_000, 620.0, 0.007, 0.22),
        ("bnb", "v3", "0busdc_usdt_001", "USDC/USDT", 0.0001, 14_200_000, 7_900_000, 1.000, 0.0002, 0.45),
        ("bnb", "v3", "0beth_bnb_005", "ETH/BNB", 0.0005, 4_100_000, 2_050_000, 5.05, 0.005, 0.28),
        ("robinhood", "v3", "0reth_usdg_005", "ETH/USDG", 0.0005, 6_400_000, 3_650_000, 3100.0, 0.0045, 0.26),
        ("robinhood", "v3", "0rusdc_usdg_001", "USDC/USDG", 0.0001, 9_800_000, 5_100_000, 1.000, 0.0002, 0.48),
        ("robinhood", "v4", "0rstock_usdg_030", "TSLA_TOK/USDG", 0.0030, 950_000, 780_000, 245.0, 0.022, 0.18),
    ]

    for day_idx in range(35):
        d_str = (as_of - timedelta(days=34 - day_idx)).strftime("%Y-%m-%d")
        for chain, ver, pid, pair, fee, base_tvl, base_vol, base_p, drift, share in specs:
            wave = math.sin(day_idx * 0.35) * drift * 3.0
            trend = (day_idx - 17) * drift * 0.35
            rel_p = max(0.01, base_p * (1.0 + wave + trend))
            vol_mult = 1.0 + 0.25 * math.cos(day_idx * 0.5)
            snaps.append(
                DailyPoolSnapshot(
                    date=d_str,
                    chain=chain,
                    version=ver,
                    pool_id=pid,
                    pair=pair,
                    fee_tier=fee,
                    tvl_usd=base_tvl * (1.0 + 0.03 * math.sin(day_idx * 0.2)),
                    volume_24h_usd=base_vol * vol_mult,
                    rel_price=rel_p,
                    active_liq_share=share,
                )
            )
    return snaps


# ==============================================================================
# 2. INTERFACE STREAMLIT
# ==============================================================================

st.set_page_config(
    page_title="Uniswap LP Optimizer — BNB & Robinhood Chain",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Uniswap LP Optimizer — BNB Chain & Robinhood Chain")
st.caption(
    "Análise diária de rendimento estimado em taxas vs. Impermanent Loss (IL) "
    "combinando movimentos de 7, 14 e 30 dias."
)

# --- SIDEBAR: FILTROS E PARÂMETROS ---
with st.sidebar:
    st.header("⚙️ Parâmetros da Estratégia")

    selected_chains = st.multiselect(
        "Redes",
        options=["bnb", "robinhood"],
        default=["bnb", "robinhood"],
        format_func=lambda x: "BNB Chain" if x == "bnb" else "Robinhood Chain",
    )

    selected_versions = st.multiselect(
        "Versões Uniswap",
        options=["v2", "v3", "v4"],
        default=["v2", "v3", "v4"],
        format_func=lambda x: x.upper(),
    )

    range_width_pct = st.slider(
        "Largura da Faixa (±% do preço atual)",
        min_value=1,
        max_value=50,
        value=15,
        step=1,
        help="Faixas mais estreitas aumentam taxas por capital, mas amplificam o IL e o risco de sair de range.",
    ) / 100.0

    min_tvl_usd = st.number_input(
        "TVL Mínimo (USD)",
        min_value=10_000,
        max_value=50_000_000,
        value=100_000,
        step=50_000,
    )

    st.divider()
    st.subheader("⏱️ Pesos das Janelas Temporais")
    focus_preset = st.selectbox(
        "Perfil de Horizonte",
        options=[
            "Equilibrado (7d: 45% | 14d: 35% | 30d: 20%)",
            "Curto Prazo / Rotação (7d: 65% | 14d: 25% | 30d: 10%)",
            "Estrutural / Menor IL (7d: 20% | 14d: 35% | 30d: 45%)",
            "Foco Exclusivo 7 Dias",
            "Foco Exclusivo 14 Dias",
            "Foco Exclusivo 30 Dias",
        ],
    )

    if focus_preset.startswith("Curto"):
        weights_map = {7: 0.65, 14: 0.25, 30: 0.10}
    elif focus_preset.startswith("Estrutural"):
        weights_map = {7: 0.20, 14: 0.35, 30: 0.45}
    elif "7 Dias" in focus_preset:
        weights_map = {7: 1.0, 14: 0.0, 30: 0.0}
    elif "14 Dias" in focus_preset:
        weights_map = {7: 0.0, 14: 1.0, 30: 0.0}
    elif "30 Dias" in focus_preset:
        weights_map = {7: 0.0, 14: 0.0, 30: 1.0}
    else:
        weights_map = {7: 0.45, 14: 0.35, 30: 0.20}

    st.divider()
    st.subheader("📂 Fonte de Dados")
    uploaded_csv = st.file_uploader(
        "Carregar historico_pools.csv (opcional)",
        type=["csv"],
        help="Colunas esperadas: date, chain, version, pool_id, pair, fee_tier, tvl_usd, volume_24h_usd, rel_price, active_liq_share",
    )

# Carregamento de snapshots
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = f"Arquivo carregado ({uploaded_csv.name})"
elif Path("historico_pools.csv").exists():
    df_raw = pd.read_csv("historico_pools.csv")
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = "Arquivo local (historico_pools.csv)"
else:
    snapshots = generate_demo_snapshots(datetime.now(timezone.utc))
    data_source_label = "Modo Demonstração (dados simulados de 35 dias)"

# Filtro de rede e versão
filtered_snaps = [
    s for s in snapshots
    if s.chain in selected_chains and s.version in selected_versions
]

if not filtered_snaps:
    st.warning("Nenhuma pool encontrada com os filtros de rede/versão selecionados.")
    st.stop()

available_dates = sorted({s.date for s in filtered_snaps})
selected_date = st.sidebar.selectbox(
    "Data de Referência da Análise",
    options=available_dates,
    index=len(available_dates) - 1,
)

# Executa ranking para a data selecionada
grouped: Dict[tuple, List[DailyPoolSnapshot]] = {}
for s in filtered_snaps:
    grouped.setdefault((s.chain, s.pool_id), []).append(s)

ranking_rows = []
for (_, _), p_snaps in grouped.items():
    res = score_pool_today(
        p_snaps,
        as_of_date=selected_date,
        min_tvl_usd=float(min_tvl_usd),
        range_width_pct=range_width_pct,
        window_weights=weights_map,
    )
    if res:
        ranking_rows.append(res)

ranking_rows.sort(key=lambda r: r["net_daily_score_pct"], reverse=True)

st.info(f"**Fonte ativa:** {data_source_label} | **Data analisada:** `{selected_date}` | **Faixa simulada:** `±{range_width_pct*100:.0f}%`")

if not ranking_rows:
    st.warning("Nenhuma pool atingiu o TVL mínimo configurado.")
    st.stop()

df_rank = pd.DataFrame(ranking_rows)
df_rank.insert(0, "Rank", range(1, len(df_rank) + 1))

# --- KPIs DO TOP 1 DO DIA ---
top = ranking_rows[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "🏆 Melhor Pool do Dia",
    f"{top['pair']} ({top['fee_pct']:.2f}%)",
    f"{top['chain'].upper()} • {top['version'].upper()}",
)
c2.metric(
    "Taxa Diária Estimada",
    f"{top['est_daily_fee_pct']:.3f}%",
    f"APR Est.: {top['est_apr_pct']:.1f}%",
)
c3.metric(
    "IL (7d / 14d / 30d)",
    f"{top['il_7d_pct']:.2f}% / {top['il_14d_pct']:.2f}%",
    f"30d: {top['il_30d_pct']:.2f}%",
)
c4.metric(
    "Score Líquido Diário",
    f"{top['net_daily_score_pct']:+.4f}%",
    top["regime"],
)

# --- TABELA PRINCIPAL DE RANKING ---
st.subheader("📋 Ranking Diário de Pools (Taxas vs. Minimização de IL)")

display_cols = {
    "Rank": "Rank",
    "chain": "Rede",
    "version": "Versão",
    "pair": "Par",
    "fee_pct": "Fee (%)",
    "tvl_usd": "TVL (USD)",
    "vol_24h_usd": "Volume 24h (USD)",
    "est_daily_fee_pct": "Taxa Est./Dia (%)",
    "il_7d_pct": "IL 7d (%)",
    "il_14d_pct": "IL 14d (%)",
    "il_30d_pct": "IL 30d (%)",
    "net_daily_score_pct": "Score Líquido (%/dia)",
    "regime": "Diagnóstico",
}

df_display = df_rank[list(display_cols.keys())].rename(columns=display_cols).copy()
df_display["Rede"] = df_display["Rede"].map({"bnb": "BNB Chain", "robinhood": "Robinhood Chain"})
df_display["Versão"] = df_display["Versão"].str.upper()

st.dataframe(
    df_display.style.format(
        {
            "Fee (%)": "{:.2f}%",
            "TVL (USD)": "${:,.0f}",
            "Volume 24h (USD)": "${:,.0f}",
            "Taxa Est./Dia (%)": "{:.3f}%",
            "IL 7d (%)": "{:.2f}%",
            "IL 14d (%)": "{:.2f}%",
            "IL 30d (%)": "{:.2f}%",
            "Score Líquido (%/dia)": "{:+.4f}%",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

# --- COMPARATIVO VISUAL E INSPEÇÃO POR POOL ---
st.divider()
col_left, col_right = st.columns([1.1, 1.2])

with col_left:
    st.subheader("⚖️ Risco (IL 30d) vs. Retorno Diário de Taxas")
    chart_df = df_rank[["pair", "est_daily_fee_pct", "il_30d_pct", "net_daily_score_pct"]].copy()
    chart_df["IL 30d Abs (%)"] = chart_df["il_30d_pct"].abs()
    chart_df = chart_df.set_index("pair")[["est_daily_fee_pct", "IL 30d Abs (%)"]]
    chart_df.columns = ["Taxa Est./Dia (%)", "Magnitude IL 30d (%)"]
    st.bar_chart(chart_df)

with col_right:
    st.subheader("🔍 Detalhamento Histórico da Pool")
    pool_options = {
        f"{r['pair']} ({r['chain'].upper()} • {r['fee_pct']:.2f}%)": (r["chain"], r["pool_id"])
        for r in ranking_rows
    }
    chosen_label = st.selectbox("Selecione uma pool para inspecionar 30 dias:", list(pool_options.keys()))
    chosen_chain, chosen_pid = pool_options[chosen_label]

    hist_snaps = sorted(
        [s for s in filtered_snaps if s.chain == chosen_chain and s.pool_id == chosen_pid and s.date <= selected_date],
        key=lambda x: x.date,
    )[-30:]

    df_hist = pd.DataFrame(
        [
            {
                "Data": s.date,
                "Preço Relativo": s.rel_price,
                "Volume 24h (USD)": s.volume_24h_usd,
                "TVL (USD)": s.tvl_usd,
            }
            for s in hist_snaps
        ]
    ).set_index("Data")

    tab_px, tab_vol = st.tabs(["📈 Preço Relativo (30d)", "💧 Volume & TVL (30d)"])
    with tab_px:
        st.line_chart(df_hist[["Preço Relativo"]])
        current_px = df_hist["Preço Relativo"].iloc[-1]
        st.caption(
            f"Faixa simulada atual (±{range_width_pct*100:.0f}%): "
            f"**{current_px*(1-range_width_pct):,.4f}** até **{current_px*(1+range_width_pct):,.4f}**"
        )
    with tab_vol:
        st.area_chart(df_hist[["Volume 24h (USD)", "TVL (USD)"]])

# --- EXPORTAÇÃO DO TEMPLATE CSV ---
with st.expander("📥 Baixar Template CSV para alimentar com seus dados reais"):
    sample_df = pd.DataFrame([s.__dict__ for s in snapshots[:15]])
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Baixar exemplo_historico_pools.csv",
        data=csv_bytes,
        file_name="exemplo_historico_pools.csv",
        mime="text/csv",
    )
