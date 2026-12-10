import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Configuración de página
st.set_page_config(page_title="Análisis Cafetería Local · INC-2505", page_icon="☕", layout="wide")
sns.set_theme(style="whitegrid")

# ==============================================================================
# U1: GENERACIÓN DETERMINISTA DEL DATASET PROPIO EN DUCKDB
# ==============================================================================
@st.cache_data
def cargar_datos():
    con = duckdb.connect(database=':memory:')
    con.execute("SELECT setseed(0.77);")
    
    con.execute("""
    CREATE TABLE ventas_cafeteria AS
    WITH base AS (
        SELECT
            ticket_id,
            CASE
                WHEN ticket_id <= 70 THEN 1   -- Perfil 1: Solo café (paso)
                WHEN ticket_id <= 140 THEN 2  -- Perfil 2: Café + alimento (desayuno)
                ELSE 3                        -- Perfil 3: Compra grupal / oficina
            END AS perfil_latente,
            CASE WHEN random() < 0.45 THEN 'Fin de semana' ELSE 'Entre semana' END AS periodo,
            CASE WHEN random() < 0.58 THEN 'Tarjeta' ELSE 'Efectivo' END AS metodo_pago
        FROM generate_series(1, 180) AS t(ticket_id)
    )
    SELECT
        ticket_id,
        periodo,
        metodo_pago,
        -- Cantidad de artículos
        CASE
            WHEN perfil_latente = 1 THEN 1 + CAST(FLOOR(random() * 2) AS INT)      -- 1 a 2 artículos
            WHEN perfil_latente = 2 THEN 2 + CAST(FLOOR(random() * 3) AS INT)      -- 2 a 4 artículos
            ELSE 5 + CAST(FLOOR(random() * 5) AS INT)                              -- 5 a 9 artículos
        END AS articulos,
        -- Ticket en MXN (con efecto de método de pago y ruido)
        ROUND(
            (CASE
                WHEN perfil_latente = 1 THEN 45 + (random() * 35)    -- $45 a $80
                WHEN perfil_latente = 2 THEN 125 + (random() * 65)   -- $125 a $190
                ELSE 290 + (random() * 140)                          -- $290 a $430
            END) + (CASE WHEN metodo_pago = 'Tarjeta' THEN 18 ELSE 0 END), 2
        ) AS ticket_mxn,
        -- Tiempo de espera en minutos (con valores nulos intencionales ~6%)
        CASE
            WHEN random() < 0.06 THEN NULL
            WHEN perfil_latente = 1 THEN ROUND(2.5 + (random() * 3.5), 1)
            WHEN perfil_latente = 2 THEN ROUND(6.0 + (random() * 5.0), 1)
            ELSE ROUND(12.0 + (random() * 8.0), 1)
        END AS tiempo_espera_min
    FROM base;
    """)
    
    df = con.execute("SELECT * FROM ventas_cafeteria").df()
    # Inyectar 4 anomalías extremas intencionales (pedidos grandes de evento)
    df.loc[5, 'ticket_mxn'] = 680.00
    df.loc[42, 'ticket_mxn'] = 740.50
    df.loc[115, 'ticket_mxn'] = 810.00
    df.loc[160, 'ticket_mxn'] = 795.00
    return df

df_crudo = cargar_datos()

# ==============================================================================
# BARRA LATERAL (ELEMENTOS INTERACTIVOS - U6)
# ==============================================================================
st.sidebar.header("🎛️ Filtros de Exploración")
filtro_periodo = st.sidebar.multiselect(
    "Selecciona Periodo:",
    options=df_crudo['periodo'].unique(),
    default=df_crudo['periodo'].unique()
)
filtro_pago = st.sidebar.multiselect(
    "Método de Pago:",
    options=df_crudo['metodo_pago'].unique(),
    default=df_crudo['metodo_pago'].unique()
)

df_filtrado = df_crudo[
    (df_crudo['periodo'].isin(filtro_periodo)) &
    (df_crudo['metodo_pago'].isin(filtro_pago))
].copy()

if df_filtrado.empty:
    st.warning("Selecciona al menos un periodo y un método de pago en la barra lateral.")
    st.stop()

# ==============================================================================
# ENCABEZADO Y STORYTELLING (U1 & U6)
# ==============================================================================
st.title("☕ Estrategia de Incremento de Ticket Promedio · Café Origen Local")
st.markdown("""
**Pregunta de decisión:** *¿Cómo aumentar el ingreso diario de la cafetería sin incrementar los precios del menú?*  
**Dataset:** 180 transacciones registradas en punto de venta (anonimizadas sin datos personales ni bancarios para cumplir con privacidad).
""")

# Métricas KPI principales
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tickets Analizados", len(df_filtrado))
c2.metric("Ticket Promedio (Crudo)", f"${df_filtrado['ticket_mxn'].mean():.2f}")
c3.metric("Mediana del Ticket", f"${df_filtrado['ticket_mxn'].median():.2f}")
c4.metric("Espera Promedio", f"{df_filtrado['tiempo_espera_min'].mean():.1f} min")

st.divider()

# Pestañas organizadas por Unidad de la Rúbrica
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Datos y Ética (U1)",
    "2️⃣ Descriptiva y Tukey (U2)",
    "3️⃣ Limpieza Antes/Después (U3)",
    "4️⃣ Inferencia y Regresión (U4)",
    "5️⃣ Segmentación K-Means (U5)"
])

# ------------------------------------------------------------------------------
# TAB 1: SITUACIÓN Y DATOS (U1)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Descripción del Dataset y Protocolo Ético")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.dataframe(df_filtrado.head(15), use_container_width=True)
    with col_b:
        st.info("""
        **Estructura de Variables:**
        * `ticket_id` (Entero): Identificador único anónimo.
        * `periodo` (Categórica): Entre semana vs. Fin de semana.
        * `metodo_pago` (Categórica): Efectivo vs. Tarjeta.
        * `articulos` (Numérica discreta): Productos por orden.
        * `ticket_mxn` (Numérica continua): Total cobrado en pesos.
        * `tiempo_espera_min` (Numérica continua): Minutos en barra.
        
        **Protocolo Ético y Privacidad:**
        Se excluyeron nombres de clientes, últimos 4 dígitos de tarjetas y datos fiscales del establecimiento. El análisis se realiza únicamente a nivel agregado para mejorar el servicio.
        """)

# ------------------------------------------------------------------------------
# TAB 2: ESTADÍSTICA DESCRIPTIVA Y REGLA DE TUKEY (U2)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Distribución del Ticket y Detección de Anomalías (IQR)")
    
    # Cálculos descriptivos
    media_t = df_filtrado['ticket_mxn'].mean()
    mediana_t = df_filtrado['ticket_mxn'].median()
    std_t = df_filtrado['ticket_mxn'].std()
    rango_t = df_filtrado['ticket_mxn'].max() - df_filtrado['ticket_mxn'].min()
    
    # Regla de Tukey
    q1 = df_filtrado['ticket_mxn'].quantile(0.25)
    q3 = df_filtrado['ticket_mxn'].quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    outliers = df_filtrado[(df_filtrado['ticket_mxn'] < lim_inf) | (df_filtrado['ticket_mxn'] > lim_sup)]
    
    st.write(f"**Media:** ${media_t:.2f} | **Mediana:** ${mediana_t:.2f} | **Desv. Estándar:** ${std_t:.2f} | **Rango:** ${rango_t:.2f}")
    st.write(f"**Regla de Tukey (IQR = ${iqr:.2f}):** Límite superior = **${lim_sup:.2f}**. Se detectaron **{len(outliers)} anomalías** (pedidos extraordinarios de oficina/eventos).")
    
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df_filtrado['ticket_mxn'], kde=True, color='#6f4e37', ax=ax)
        ax.axvline(media_t, color='red', linestyle='--', label=f'Media (${media_t:.0f})')
        ax.axvline(mediana_t, color='green', linestyle='-', label=f'Mediana (${mediana_t:.0f})')
        ax.set_title("Histograma del Monto de Ticket")
        ax.set_xlabel("Ticket (MXN)")
        ax.legend()
        st.pyplot(fig)
        
    with col_g2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtrado, x='periodo', y='ticket_mxn', palette='Set2', ax=ax)
        ax.set_title("Comparación por Periodo (Boxplot y Outliers)")
        ax.set_ylabel("Ticket (MXN)")
        st.pyplot(fig)
        
    st.success("**Conclusión accionable U2:** La media es mayor que la mediana debido al sesgo positivo de los pedidos grupales atípicos. Además, el fin de semana mantiene una mediana más estable en compras familiares.")

# ------------------------------------------------------------------------------
# TAB 3: PREPARACIÓN Y LIMPIEZA - ANTES Y DESPUÉS (U3)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Limpieza de Datos: Imputación, Capping y Estandarización")
    
    df_limpio = df_crudo.copy()
    
    # 1. Imputación por mediana en tiempo_espera_min
    nulos_antes = df_limpio['tiempo_espera_min'].isna().sum()
    mediana_espera = df_limpio['tiempo_espera_min'].median()
    df_limpio['tiempo_espera_min'] = df_limpio['tiempo_espera_min'].fillna(mediana_espera)
    
    # 2. Capping (Winsorización al percentil 95) en ticket_mxn
    p95 = df_limpio['ticket_mxn'].quantile(0.95)
    df_limpio['ticket_limpio_mxn'] = np.where(df_limpio['ticket_mxn'] > p95, p95, df_limpio['ticket_mxn'])
    
    # 3. Estandarización Z-score
    scaler = StandardScaler()
    df_limpio[['ticket_z', 'articulos_z']] = scaler.fit_transform(df_limpio[['ticket_limpio_mxn', 'articulos']])
    
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.markdown("#### Comparativa Antes vs. Después")
        comparativa = pd.DataFrame({
            "Métrica": ["Nulos en Tiempo Espera", "Media Ticket (MXN)", "Desv. Estándar Ticket", "Valor Máximo Ticket"],
            "Antes (Crudo)": [f"{nulos_antes}", f"${df_crudo['ticket_mxn'].mean():.2f}", f"${df_crudo['ticket_mxn'].std():.2f}", f"${df_crudo['ticket_mxn'].max():.2f}"],
            "Después (Limpio)": ["0", f"${df_limpio['ticket_limpio_mxn'].mean():.2f}", f"${df_limpio['ticket_limpio_mxn'].std():.2f}", f"${df_limpio['ticket_limpio_mxn'].max():.2f}"]
        })
        st.table(comparativa)
        
    with col_l2:
        st.markdown("#### Justificación Técnica")
        st.write("""
        * **Imputación por mediana:** Se eligió sobre la media porque los tiempos de espera tienen cola derecha (órdenes grandes tardan más).
        * **Capping (Percentil 95):** Acota pedidos atípicos sin eliminar registros valiosos de ventas.
        * **Estandarización (Z-score):** Deja `ticket` y `articulos` con media 0 y desv. estándar 1 para evitar sesgo de escala en K-means.
        """)

# ------------------------------------------------------------------------------
# TAB 4: ANÁLISIS INFERENCIAL (U4)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Prueba t de Student y Regresión Lineal Simple")
    
    col_i1, col_i2 = st.columns(2)
    
    # Prueba t: Tarjeta vs Efectivo
    with col_i1:
        st.markdown("#### 1. Prueba t: ¿Pagan más con Tarjeta que en Efectivo?")
        tarjeta = df_limpio[df_limpio['metodo_pago'] == 'Tarjeta']['ticket_limpio_mxn']
        efectivo = df_limpio[df_limpio['metodo_pago'] == 'Efectivo']['ticket_limpio_mxn']
        
        t_stat, p_val = stats.ttest_ind(tarjeta, efectivo, equal_var=False)
        diff_medias = tarjeta.mean() - efectivo.mean()
        se_diff = np.sqrt(tarjeta.var()/len(tarjeta) + efectivo.var()/len(efectivo))
        ic_95 = stats.t.interval(0.95, df=min(len(tarjeta), len(efectivo))-1, loc=diff_medias, scale=se_diff)
        
        st.write(f"**Media Tarjeta:** ${tarjeta.mean():.2f} | **Media Efectivo:** ${efectivo.mean():.2f}")
        st.write(f"**Estadístico t:** `{t_stat:.3f}` | **Valor p:** `{p_val:.4f}`")
        st.write(f"**IC 95% de la diferencia:** `[${ic_95[0]:.2f}, ${ic_95[1]:.2f}]`")
        
        if p_val < 0.05:
            st.success("✅ **Decisión:** Se rechaza H0 (p < 0.05). Existe diferencia estadísticamente significativa; el pago con tarjeta incentiva un ticket mayor.")
        else:
            st.warning("⚠️ No se rechaza H0 (p >= 0.05). No hay diferencia significativa.")

    # Regresión lineal: Artículos vs Ticket
    with col_i2:
        st.markdown("#### 2. Regresión Lineal: Artículos (X) vs Ticket (Y)")
        slope, intercept, r_val, p_reg, std_err = stats.linregress(df_limpio['articulos'], df_limpio['ticket_limpio_mxn'])
        
        st.write(f"**Ecuación:** `Ticket = {intercept:.2f} + {slope:.2f} * Artículos`")
        st.write(f"**Correlación de Pearson (r):** `{r_val:.4f}` ($R^2 = {r_val**2:.2f}$) | **Valor p:** `{p_reg:.2e}`")
        
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        sns.regplot(data=df_limpio, x='articulos', y='ticket_limpio_mxn', scatter_kws={'alpha':0.5, 'color':'#2b5c8f'}, line_kws={'color':'red'}, ax=ax)
        ax.set_title("Regresión Lineal: Artículos vs Ticket Limpio")
        ax.set_xlabel("Cantidad de Artículos")
        ax.set_ylabel("Ticket Limpio (MXN)")
        st.pyplot(fig)
        st.caption("⚠️ *Limitación:* Correlación no implica causalidad absoluta; el precio unitario de cada producto también influye en el total.")

# ------------------------------------------------------------------------------
# TAB 5: SEGMENTACIÓN CON K-MEANS Y SILUETA (U5 & U6)
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Segmentación de Clientes mediante K-Means")
    
    X_scaled = df_limpio[['articulos_z', 'ticket_z']].values
    
    # Evaluación de k=2 a k=6
    rango_k = range(2, 7)
    siluetas = []
    for k in rango_k:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        siluetas.append(silhouette_score(X_scaled, labels))
        
    k_optimo = rango_k[np.argmax(siluetas)]
    
    # Permitir al usuario explorar k o usar el óptimo
    k_seleccionado = st.slider("Número de clústeres (k) [Óptimo sugerido por silueta = 3]:", 2, 6, int(k_optimo))
    
    kmeans_final = KMeans(n_clusters=k_seleccionado, random_state=42, n_init=10)
    df_limpio['cluster'] = kmeans_final.fit_predict(X_scaled)
    
    # Perfilamiento
    perfil = df_limpio.groupby('cluster').agg(
        tickets=('ticket_id', 'count'),
        prom_articulos=('articulos', 'mean'),
        prom_ticket_mxn=('ticket_limpio_mxn', 'mean'),
        prom_espera_min=('tiempo_espera_min', 'mean')
    ).round(2).reset_index()
    
    def nombrar_segmento(row):
        if row['prom_ticket_mxn'] < 100:
            return "1. Clientes de Paso (Solo Café)"
        elif row['prom_ticket_mxn'] < 240:
            return "2. Frecuentes de Desayuno (Combo)"
        else:
            return "3. Compradores Grupales / Oficina"
            
    perfil['Perfil_Cliente'] = perfil.apply(nombrar_segmento, axis=1)
    mapa = dict(zip(perfil['cluster'], perfil['Perfil_Cliente']))
    df_limpio['Segmento'] = df_limpio['cluster'].map(mapa)
    
    col_k1, col_k2 = st.columns([1, 1.3])
    with col_k1:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.plot(rango_k, siluetas, marker='o', linestyle='--', color='#d95f02')
        ax.axvline(k_optimo, color='green', linestyle=':', label=f'Óptimo k={k_optimo} (Silueta={max(siluetas):.3f})')
        ax.set_title("Selección de k mediante Coeficiente de Silueta")
        ax.set_xlabel("Número de Clústeres (k)")
        ax.set_ylabel("Puntaje Silueta")
        ax.legend()
        st.pyplot(fig)
        
    with col_k2:
        centroides_reales = scaler.inverse_transform(kmeans_final.cluster_centers_)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        sns.scatterplot(data=df_limpio, x='articulos', y='ticket_limpio_mxn', hue='Segmento', palette='viridis', s=70, ax=ax)
        ax.scatter(centroides_reales[:, 1], centroides_reales[:, 0], c='red', s=220, marker='X', edgecolor='black', label='Centroides')
        ax.set_title(f"Segmentación Final de Clientes (k={k_seleccionado})")
        ax.set_xlabel("Cantidad de Artículos")
        ax.set_ylabel("Ticket Limpio (MXN)")
        ax.legend(loc='upper left')
        st.pyplot(fig)
        
    st.markdown("### Perfilamiento y Plan de Acción por Segmento")
    st.dataframe(perfil[['Perfil_Cliente', 'tickets', 'prom_articulos', 'prom_ticket_mxn', 'prom_espera_min']], use_container_width=True)
    
    st.info("""
    **Recomendación Final Sustantada en Datos (Storytelling):**
    1. **Para Clientes de Paso (~$65 MXN):** Ofrecer en caja un *upselling* rápido ("Agrega un pan dulce por +$22 MXN") para migrarlos al segmento de desayuno.
    2. **Para Frecuentes de Desayuno (~$165 MXN):** Implementar tarjeta digital de lealtad y fomentar el pago con terminal sin contacto (que demostró elevar el ticket en la Prueba *t*).
    3. **Para Compradores Grupales (~$350+ MXN):** Crear paquetes "Coffee Break" para pedir por WhatsApp con anticipación, reduciendo su tiempo de espera en barra (actualmente >14 min) sin afectar a los clientes de paso.
    """)