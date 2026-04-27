import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sales Forecasting Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS — BLUE/WHITE THEME
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Background */
.stApp {
    background: #f0f4ff;
    color: #1a1a2e;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e0e7ff;
    box-shadow: 2px 0 12px rgba(59,130,246,0.06);
}
section[data-testid="stSidebar"] * {
    color: #374151;
}
section[data-testid="stSidebar"] h2 {
    color: #1e40af !important;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #e0e7ff;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 2px 8px rgba(59,130,246,0.08);
}
div[data-testid="metric-container"] label {
    color: #6b7280 !important;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 600;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #1e3a8a !important;
    font-size: 26px;
    font-weight: 800;
}

/* Headers */
h1, h2, h3, h4 {
    color: #1e3a8a !important;
    font-weight: 700 !important;
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    background: #ffffff;
    border-radius: 12px;
    padding: 4px;
    border: 1px solid #e0e7ff;
    gap: 4px;
    box-shadow: 0 2px 8px rgba(59,130,246,0.06);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6b7280;
    border-radius: 8px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 600;
    padding: 8px 28px;
}
.stTabs [aria-selected="true"] {
    background: #2563eb !important;
    color: white !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.3);
}

/* Buttons */
.stButton > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 10px 28px;
    transition: all 0.2s;
    box-shadow: 0 2px 8px rgba(37,99,235,0.3);
}
.stButton > button:hover {
    background: #1d4ed8;
    box-shadow: 0 4px 16px rgba(37,99,235,0.4);
    transform: translateY(-1px);
}

/* File uploader */
.stFileUploader > div {
    background: #ffffff;
    border: 2px dashed #bfdbfe;
    border-radius: 12px;
}

/* Divider */
hr { border-color: #e0e7ff; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f0f4ff; }
::-webkit-scrollbar-thumb { background: #bfdbfe; border-radius: 3px; }

/* Custom alert boxes */
.alert-warning {
    background: #fffbeb;
    border: 1px solid #fbbf24;
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 14px 18px;
    color: #92400e;
    margin: 10px 0;
    font-weight: 500;
}
.alert-success {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-left: 4px solid #22c55e;
    border-radius: 10px;
    padding: 14px 18px;
    color: #166534;
    margin: 10px 0;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PLOTLY LIGHT TEMPLATE
# ─────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(248,250,255,0.9)",
    font=dict(family="Plus Jakarta Sans", color="#374151"),
    margin=dict(l=20, r=20, t=45, b=20),
    colorway=["#2563eb","#10b981","#f59e0b","#ef4444","#8b5cf6","#06b6d4"],
)
BLUE  = "#2563eb"
GREEN = "#10b981"
RED   = "#ef4444"
GOLD  = "#f59e0b"
GRAY  = "#6b7280"

# ─────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_data(file) -> pd.DataFrame:
    if file is None:
        return None
    # df = pd.read_csv("Sample_-_Superstore.csv", encoding="latin1")
    else:
        df = pd.read_csv(file, encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=False)
    df["YearMonth"]  = df["Order Date"].dt.to_period("M").dt.to_timestamp()
    return df

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Sales Forecasting")
    st.markdown("---")
    st.markdown("### 📥 Download Contoh Dataset")
    # st.markdown("### 📥 Download Contoh Dataset")

    with open("sample_superstore.csv", "rb") as f:
        st.download_button(
            label="📄 Download Sample CSV",
            data=f,
            file_name="sample_superstore.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    uploaded = st.file_uploader(
        "Upload CSV Kamu",
        type=["csv"],
        help="Kolom wajib: Order Date, Sales, Category, Region, Segment"
    )

    try:
        # df_raw = load_data(uploaded)
        df_raw = load_data(uploaded)

        if df_raw is None:
            st.markdown("""
            <div class="alert-warning">
            📂 Belum ada data yang diinput.<br>
            Silakan upload file CSV untuk mulai analisis.
            </div>
            """, unsafe_allow_html=True)

            data_ok = False
            df = pd.DataFrame()
        # ── DATA PREVIEW (hanya saat upload) ──
        if uploaded is not None:
            st.markdown("---")
            st.markdown("**📋 Preview Data**")
            st.dataframe(df_raw.head(5), use_container_width=True, hide_index=True)
            st.caption(f"✅ {len(df_raw):,} baris · {df_raw.shape[1]} kolom")

        st.markdown("---")
        st.markdown("**🔽 Filter Data**")

        years = sorted(df_raw["Order Date"].dt.year.unique())
        sel_years = st.multiselect("Tahun", years, default=years)

        categories = sorted(df_raw["Category"].unique())
        sel_cats = st.multiselect("Kategori", categories, default=categories)

        regions = sorted(df_raw["Region"].unique())
        sel_regions = st.multiselect("Region", regions, default=regions)

        df = df_raw[
            df_raw["Order Date"].dt.year.isin(sel_years) &
            df_raw["Category"].isin(sel_cats) &
            df_raw["Region"].isin(sel_regions)
        ].copy()
        data_ok = True

    except Exception as e:
        st.error(f"Error: {e}")
        data_ok = False
        df = pd.DataFrame()

    st.markdown("---")
    if data_ok:
        st.caption(f"**{len(df):,}** transaksi aktif")
    st.caption("Built by **Rizki Widianto**")

# ─────────────────────────────────────────────
#  TITLE
# ─────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 6px 0;'>
    <span style='font-size:30px;font-weight:800;color:#1e3a8a;'>📊 Sales Intelligence</span>
    <span style='color:#6b7280;font-size:14px;margin-left:12px;font-weight:500;'>
        Superstore Analytics & Forecasting
    </span>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📈   Dashboard", "🔮   Forecasting"])

if not data_ok or df.empty:
    st.error("Gagal memuat data.")
    st.stop()

# ══════════════════════════════════════════════
#  TAB 1 — DASHBOARD
# ══════════════════════════════════════════════
with tab1:

    # KPI
    total_sales   = df["Sales"].sum()
    total_profit  = df["Profit"].sum()
    total_orders  = df["Order ID"].nunique()
    profit_margin = (total_profit / total_sales * 100) if total_sales else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("💰 Total Sales",   f"${total_sales:,.0f}")
    k2.metric("📦 Total Orders",  f"{total_orders:,}")
    k3.metric("💹 Total Profit",  f"${total_profit:,.0f}")
    k4.metric("📊 Profit Margin", f"{profit_margin:.1f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: Monthly Trend + Category Pie
    col1, col2 = st.columns([2, 1])
    with col1:
        monthly = df.groupby("YearMonth")["Sales"].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly["YearMonth"], y=monthly["Sales"],
            mode="lines+markers",
            line=dict(color=BLUE, width=2.5),
            marker=dict(size=5, color=BLUE),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
            name="Sales"
        ))
        fig.update_layout(title="Monthly Sales Trend", height=310,
                          xaxis=dict(showgrid=False),
                          yaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                          **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cat_sales = df.groupby("Category")["Sales"].sum().reset_index()
        fig2 = go.Figure(go.Pie(
            labels=cat_sales["Category"], values=cat_sales["Sales"],
            hole=0.55, marker=dict(colors=[BLUE, GREEN, GOLD]),
            textinfo="label+percent",
            textfont=dict(family="Plus Jakarta Sans", size=12),
        ))
        fig2.update_layout(title="Sales by Category", showlegend=False, height=310,
                           **{k: v for k, v in PLOTLY_LAYOUT.items() if k != "colorway"})
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: Region + Sub-Category
    col3, col4 = st.columns(2)
    with col3:
        reg = df.groupby("Region")[["Sales","Profit"]].sum().reset_index().sort_values("Sales", ascending=True)
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(y=reg["Region"], x=reg["Sales"], orientation="h",
                              name="Sales", marker_color=BLUE, opacity=0.85))
        fig3.add_trace(go.Bar(y=reg["Region"], x=reg["Profit"], orientation="h",
                              name="Profit", marker_color=GREEN, opacity=0.85))
        fig3.update_layout(title="Sales & Profit by Region", barmode="group", height=300,
                           xaxis=dict(showgrid=True, gridcolor="#e0e7ff"),
                           yaxis=dict(showgrid=False),
                           legend=dict(orientation="h", y=1.08),
                           **PLOTLY_LAYOUT)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        sub = df.groupby("Sub-Category")["Profit"].sum().reset_index().sort_values("Profit")
        colors = [RED if v < 0 else GREEN for v in sub["Profit"]]
        fig4 = go.Figure(go.Bar(x=sub["Profit"], y=sub["Sub-Category"],
                                orientation="h", marker_color=colors, opacity=0.85))
        fig4.update_layout(title="Profit by Sub-Category", height=300,
                           xaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                           yaxis=dict(showgrid=False), **PLOTLY_LAYOUT)
        st.plotly_chart(fig4, use_container_width=True)

    # Row 3: Heatmap + Segment
    col5, col6 = st.columns([2, 1])
    with col5:
        df["Year"]  = df["Order Date"].dt.year
        df["Month"] = df["Order Date"].dt.month
        heat_pivot = df.groupby(["Year","Month"])["Sales"].sum().reset_index() \
                       .pivot(index="Year", columns="Month", values="Sales").fillna(0)
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        heat_pivot.columns = [month_names[m-1] for m in heat_pivot.columns]
        fig5 = px.imshow(heat_pivot,
                         color_continuous_scale=[[0,"#dbeafe"],[0.5,"#3b82f6"],[1,"#1e3a8a"]],
                         aspect="auto", title="Sales Heatmap (Year × Month)")
        fig5.update_layout(height=270, **{k:v for k,v in PLOTLY_LAYOUT.items() if k!="colorway"})
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        seg = df.groupby("Segment")["Sales"].sum().reset_index()
        fig6 = go.Figure(go.Bar(x=seg["Segment"], y=seg["Sales"],
                                marker_color=[BLUE, GOLD, GREEN], opacity=0.85))
        fig6.update_layout(title="Sales by Segment", height=270,
                           xaxis=dict(showgrid=False),
                           yaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                           **PLOTLY_LAYOUT)
        st.plotly_chart(fig6, use_container_width=True)

    # Row 4: Top 10 Products
    top10 = df.groupby("Product Name")["Sales"].sum().nlargest(10).reset_index() \
               .sort_values("Sales", ascending=True)
    fig7 = go.Figure(go.Bar(
        x=top10["Sales"], y=top10["Product Name"], orientation="h",
        marker=dict(color=top10["Sales"], colorscale=[[0,"#bfdbfe"],[1,"#1e40af"]]),
    ))
    fig7.update_layout(title="Top 10 Products by Sales", height=360,
                       xaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                       yaxis=dict(showgrid=False), **PLOTLY_LAYOUT)
    st.plotly_chart(fig7, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 2 — FORECASTING
# ══════════════════════════════════════════════
with tab2:

    st.markdown("### 🔮 Sales Forecasting dengan Prophet")
    st.markdown("Prediksi penjualan masa depan berdasarkan tren historis. "
                "Didukung **Facebook Prophet** — robust terhadap seasonality & outlier.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        forecast_by = st.selectbox("Forecast Berdasarkan",
                                   ["Overall", "Category", "Region", "Segment"])
    with c2:
        if forecast_by == "Overall":
            group_val = "All"
            st.selectbox("Pilih Grup", ["All"], disabled=True)
        elif forecast_by == "Category":
            group_val = st.selectbox("Pilih Kategori", sorted(df["Category"].unique()))
        elif forecast_by == "Region":
            group_val = st.selectbox("Pilih Region", sorted(df["Region"].unique()))
        else:
            group_val = st.selectbox("Pilih Segment", sorted(df["Segment"].unique()))
    with c3:
        periods = st.slider("Periode Prediksi (bulan)", 3, 24, 6)

    alert_threshold = st.slider("🔔 Alert jika prediksi turun lebih dari (%)",
                                 5, 50, 20, 5)

    if st.button("▶  Jalankan Forecast", type="primary"):

        if forecast_by == "Overall":
            series_df = df.copy()
        elif forecast_by == "Category":
            series_df = df[df["Category"] == group_val]
        elif forecast_by == "Region":
            series_df = df[df["Region"] == group_val]
        else:
            series_df = df[df["Segment"] == group_val]

        monthly_s = series_df.groupby("YearMonth")["Sales"].sum().reset_index()
        monthly_s.columns = ["ds", "y"]
        monthly_s["ds"] = pd.to_datetime(monthly_s["ds"])

        if len(monthly_s) < 6:
            st.warning("Data terlalu sedikit (minimal 6 bulan). Coba perluas filter.")
        else:
            with st.spinner("🔄 Melatih model Prophet..."):
                m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                            daily_seasonality=False, seasonality_mode="multiplicative",
                            interval_width=0.95)
                m.fit(monthly_s)
                future   = m.make_future_dataframe(periods=periods, freq="MS")
                forecast = m.predict(future)

            last_hist_date = monthly_s["ds"].max()
            pred_part = forecast[forecast["ds"] > last_hist_date].copy()

            # ── Forecast Chart ──
            fig_f = go.Figure()

            # Confidence band
            fig_f.add_trace(go.Scatter(
                x=pd.concat([pred_part["ds"], pred_part["ds"][::-1]], ignore_index=True),
                y=pd.concat([pred_part["yhat_upper"], pred_part["yhat_lower"][::-1]], ignore_index=True),
                fill="toself", fillcolor="rgba(37,99,235,0.10)",
                line=dict(color="rgba(0,0,0,0)"),
                showlegend=True, name="95% Confidence Band",
            ))

            # Actual
            fig_f.add_trace(go.Scatter(
                x=monthly_s["ds"], y=monthly_s["y"],
                mode="lines+markers",
                line=dict(color=BLUE, width=2.5),
                marker=dict(size=5, color=BLUE),
                name="Actual Sales",
            ))

            # Predicted
            fig_f.add_trace(go.Scatter(
                x=pred_part["ds"], y=pred_part["yhat"],
                mode="lines+markers",
                line=dict(color=GREEN, width=2.5, dash="dash"),
                marker=dict(size=7, symbol="diamond", color=GREEN),
                name="Predicted Sales",
            ))

            # ── FIX: gunakan add_shape + add_annotation, bukan add_vline ──
            # (add_vline menggunakan arithmetic Timestamp yg tidak kompatibel dg pandas baru)
            last_date_str = str(last_hist_date.date())
            fig_f.add_shape(
                type="line",
                x0=last_date_str, x1=last_date_str,
                y0=0, y1=1,
                xref="x", yref="paper",
                line=dict(color=GRAY, width=1.5, dash="dot"),
            )
            fig_f.add_annotation(
                x=last_date_str, y=0.97,
                xref="x", yref="paper",
                text="  ← Historis | Prediksi →",
                showarrow=False,
                font=dict(color=GRAY, size=11),
                xanchor="left",
            )

            fig_f.update_layout(
                title=f"Sales Forecast — {forecast_by}: {group_val}",
                height=430,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_f, use_container_width=True)

            # ── Alert ──
            last_actual = monthly_s["y"].iloc[-1]
            first_pred  = pred_part["yhat"].iloc[0]
            pct_change  = (first_pred - last_actual) / last_actual * 100

            if pct_change < -alert_threshold:
                st.markdown(f"""
                <div class="alert-warning">
                ⚠️ <b>Peringatan!</b> Prediksi bulan pertama turun <b>{abs(pct_change):.1f}%</b>
                dibanding bulan terakhir historis (${last_actual:,.0f} → ${first_pred:,.0f}).
                Pertimbangkan strategi promosi atau pengecekan stok!
                </div>""", unsafe_allow_html=True)
            else:
                arah = "naik" if pct_change >= 0 else "turun"
                label = "Positif" if pct_change >= 0 else "Stabil"
                st.markdown(f"""
                <div class="alert-success">
                ✅ <b>Tren {label}!</b> Prediksi bulan pertama {arah}
                <b>{abs(pct_change):.1f}%</b> dibanding bulan terakhir historis
                (${last_actual:,.0f} → ${first_pred:,.0f}).
                </div>""", unsafe_allow_html=True)

            # ── Tabel ──
            st.markdown("#### 📋 Tabel Prediksi")
            tbl = pred_part[["ds","yhat","yhat_lower","yhat_upper"]].copy()
            tbl.columns = ["Bulan","Prediksi Sales","Lower Bound","Upper Bound"]
            tbl["Bulan"]          = tbl["Bulan"].dt.strftime("%b %Y")
            tbl["Prediksi Sales"] = tbl["Prediksi Sales"].apply(lambda x: f"${max(x,0):,.2f}")
            tbl["Lower Bound"]    = tbl["Lower Bound"].apply(lambda x: f"${max(x,0):,.2f}")
            tbl["Upper Bound"]    = tbl["Upper Bound"].apply(lambda x: f"${max(x,0):,.2f}")
            st.dataframe(tbl, use_container_width=True, hide_index=True)

            # ── Komponen ──
            st.markdown("#### 📐 Komponen Model")
            ca, cb = st.columns(2)
            with ca:
                tr = go.Figure(go.Scatter(x=forecast["ds"], y=forecast["trend"],
                               mode="lines", line=dict(color=BLUE, width=2),
                               fill="tozeroy", fillcolor="rgba(37,99,235,0.07)"))
                tr.update_layout(title="Trend Keseluruhan", height=270,
                                 xaxis=dict(showgrid=False),
                                 yaxis=dict(showgrid=True, gridcolor="#e0e7ff", tickprefix="$"),
                                 **PLOTLY_LAYOUT)
                st.plotly_chart(tr, use_container_width=True)
            with cb:
                se = go.Figure(go.Scatter(x=forecast["ds"], y=forecast["yearly"],
                               mode="lines", line=dict(color=GOLD, width=2),
                               fill="tozeroy", fillcolor="rgba(245,158,11,0.08)"))
                se.update_layout(title="Pola Musiman Tahunan", height=270,
                                 xaxis=dict(showgrid=False),
                                 yaxis=dict(showgrid=True, gridcolor="#e0e7ff"),
                                 **PLOTLY_LAYOUT)
                st.plotly_chart(se, use_container_width=True)

    else:
        st.markdown("""
        <div style='background:#ffffff;border:2px dashed #bfdbfe;border-radius:14px;
        padding:48px 24px;text-align:center;margin-top:16px;'>
            <div style='font-size:52px;margin-bottom:12px;'>🔮</div>
            <div style='font-size:20px;font-weight:800;color:#1e3a8a;'>Siap Jalankan Forecast</div>
            <div style='font-size:14px;color:#6b7280;margin-top:8px;'>
                Pilih parameter di atas lalu klik <b>Jalankan Forecast</b>
            </div>
        </div>
        """, unsafe_allow_html=True)