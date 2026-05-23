import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import datetime
import warnings
import io

warnings.filterwarnings("ignore")

try:
    import motor_cuantitativo
    RUST_AVAILABLE = True
except ImportError:
    RUST_AVAILABLE = False

st.set_page_config(page_title="Dashboard Modelos Estadísticos y Cuantitativos", layout="wide")

st.subheader("Dashboard Avanzado: Modelos Estadísticos y Cuantitativos")
if RUST_AVAILABLE:
    st.success(":material/done_all: Motor de Rust detectado. Ejecutando simulaciones a máxima velocidad.")
else:
    st.warning(":material/warning: Motor de Rust no encontrado. Usando motor nativo de Python (rendimiento limitado).")

# --- CARGA DE DATOS ---
@st.cache_data
def load_dolar_data():
    df = pd.read_excel("data/Dolar.xlsx")
    df['FECHA'] = pd.to_datetime(df['FECHA'])
    return df.sort_values('FECHA')

@st.cache_data
def load_ipc_data():
    df = pd.read_excel("data/dolar-ipc.xlsx")
    df['fecha'] = pd.to_datetime(df['fecha'])
    return df.sort_values('fecha')

try:
    df_dolar = load_dolar_data()
    df_ipc = load_ipc_data()
except FileNotFoundError:
    st.error(":material/error: Error al cargar archivos. Verifica la carpeta 'data'.")
    st.stop()

# --- BARRA LATERAL ---
st.sidebar.header(":material/settings: Configuración")
opcion_principal = st.sidebar.radio("Variable:", ("Dólar", "Inflación / IPC"))
modelos_seleccionados = st.sidebar.multiselect(
    "Modelos:",
    ["Holt (Exponencial)", "ARIMA", "Tendencia Lineal", "Monte Carlo (Física Browniana)"],
    default=["Holt (Exponencial)", "ARIMA", "Monte Carlo (Física Browniana)"]
)

if opcion_principal == "Dólar":
    tipo_dolar = st.sidebar.radio("Cotización:", ("VENTA", "COMPRA"))
    horizonte = st.sidebar.slider("Días a predecir:", 5, 60, 30)
    df_reciente = df_dolar.tail(1000).copy() # Cargamos más historia para buscar patrones
    serie_y = pd.Series(df_reciente[tipo_dolar].values, index=df_reciente['FECHA'])
    unidad, frecuencia = "$", "días"
else:
    columnas_excluidas = ['fecha', 'Dólar-compra', 'Dolar-venta']
    opciones_ipc = [col for col in df_ipc.columns if col not in columnas_excluidas]
    categoria_ipc = st.sidebar.selectbox("Categoría IPC:", opciones_ipc)
    horizonte = st.sidebar.slider("Meses a predecir:", 3, 12, 6)
    df_ipc_clean = df_ipc.dropna(subset=[categoria_ipc, 'fecha'])
    serie_y = pd.Series(df_ipc_clean[categoria_ipc].values, index=df_ipc_clean['fecha'])
    unidad, frecuencia = "%", "meses"

y = serie_y.values
fechas_historicas = serie_y.index

# --- SISTEMA DE PESTAÑAS ---
tab1, tab2, tab3, tab4 = st.tabs(["Predicciones", "Regímen Mercado/Volatilidad", "Física", "Lab Cuantitativo (RUST)"])
dict_preds_futuro = {}
df_metricas_export = pd.DataFrame()

# ==========================================
# PESTAÑA 1, 2 y 3 (Mantienen la lógica anterior que ya funciona perfecto)
# ==========================================
with tab1:
    st.header(f":material/rate_review: Proyección Futura")
    if opcion_principal == "Dólar":
        fechas_futuras = [fechas_historicas[-1] + datetime.timedelta(days=i) for i in range(1, horizonte + 1)]
    else:
        fechas_futuras = [fechas_historicas[-1] + pd.DateOffset(months=i) for i in range(1, horizonte + 1)]

    dict_preds_futuro["Fecha"] = fechas_futuras
    fig1 = go.Figure()
    visual_hist = 90 if opcion_principal == "Dólar" else 24
    fig1.add_trace(go.Scatter(x=fechas_historicas[-visual_hist:], y=y[-visual_hist:], mode='lines+markers', name='Histórico', line=dict(color='blue', width=2)))

    for modelo in modelos_seleccionados:
        try:
            if modelo == "Holt (Exponencial)":
                preds = ExponentialSmoothing(y, trend='add', initialization_method="estimated").fit().forecast(horizonte)
                fig1.add_trace(go.Scatter(x=fechas_futuras, y=preds, mode='lines', name='Holt', line=dict(dash='dash', color='orange')))
                dict_preds_futuro[modelo] = preds
            elif modelo == "ARIMA":
                preds = ARIMA(y, order=(1, 1, 1)).fit().forecast(horizonte)
                fig1.add_trace(go.Scatter(x=fechas_futuras, y=preds, mode='lines', name='ARIMA', line=dict(dash='dot', color='green')))
                dict_preds_futuro[modelo] = preds
            elif modelo == "Tendencia Lineal":
                z = np.polyfit(range(len(y)), y, 1)
                preds = np.poly1d(z)(range(len(y), len(y) + horizonte))
                fig1.add_trace(go.Scatter(x=fechas_futuras, y=preds, mode='lines', name='Lineal', line=dict(dash='dashdot', color='red')))
                dict_preds_futuro[modelo] = preds
            elif modelo == "Monte Carlo (Física Browniana)":
                retornos = pd.Series(y).pct_change().dropna()
                if RUST_AVAILABLE:
                    preds = motor_cuantitativo.monte_carlo_rust(y[-1], retornos.mean(), retornos.std(), horizonte, 1_000_000)
                else:
                    preds = np.full(horizonte, y[-1]) # Fallback básico
                fig1.add_trace(go.Scatter(x=fechas_futuras, y=preds, mode='lines', name='Monte Carlo', line=dict(dash='longdash', color='purple')))
                dict_preds_futuro[modelo] = preds
        except Exception: pass
    fig1.update_layout(hovermode="x unified")
    st.plotly_chart(fig1, width='stretch')
#     # =========================================================================
#     # NUEVO: TABLA COMPARATIVA DE PERSPECTIVA CUANTITATIVA (HITOS TEMPORALES)
#     # =========================================================================
    st.markdown("---")
    st.subheader("Cuadro de Perspectiva y Consenso de Modelos")
    st.markdown(
        "Consulte los valores exactos proyectados por cada metodología para diferentes horizontes temporales, "
        "junto con el rendimiento estimado (**Delta %**) calculado desde el último cierre histórico."
    )

    # 1. Construcción SEGURA del DataFrame maestro extrayendo los datos del diccionario central
    # Si un modelo no está en el diccionario, se genera un array de NaNs del tamaño del horizonte
    df_comparativo = pd.DataFrame({
        "Fecha": fechas_futuras,
        "ARIMA": dict_preds_futuro.get("ARIMA", np.full(horizonte, np.nan)),
        "Holt-Winters": dict_preds_futuro.get("Holt (Exponencial)", np.full(horizonte, np.nan)),
        "Monte Carlo": dict_preds_futuro.get("Monte Carlo (Física Browniana)", np.full(horizonte, np.nan))
    })

    # 2. Calcular el rendimiento esperado (Delta %) desde el último precio histórico
    #ultimo_precio_real = float(y.iloc[-1])
    ultimo_precio_real = float(y.iloc[-1]) if hasattr(y, 'iloc') else float(y[-1])
    
    df_comparativo["Δ ARIMA"] = ((df_comparativo["ARIMA"] - ultimo_precio_real) / ultimo_precio_real) * 100
    df_comparativo["Δ Holt"] = ((df_comparativo["Holt-Winters"] - ultimo_precio_real) / ultimo_precio_real) * 100
    df_comparativo["Δ Monte Carlo"] = ((df_comparativo["Monte Carlo"] - ultimo_precio_real) / ultimo_precio_real) * 100

    # 3. Selección inteligente de Hitos Temporales para no saturar la pantalla
    total_dias_pred = len(df_comparativo)
    indices_hitos = [
        0,                          # T+1 (Mañana / Próximo Mes)
        min(4, total_dias_pred-1),  # T+5 (1 Semana)
        min(19, total_dias_pred-1), # T+20 (1 Mes laborable)
        total_dias_pred - 1         # Fin del Horizonte seleccionado
    ]
    
    # Eliminar duplicados si el horizonte total es muy corto y ordenar
    indices_hitos = sorted(list(set(indices_hitos)))
    
    # Filtrar el dataframe por las filas de los hitos
    df_hitos = df_comparativo.iloc[indices_hitos].copy()
    
    # Añadir etiquetas de horizonte de forma dinámica
    etiquetas = ["Corto Plazo (T+1)", "Corto Plazo (T+5)", "Mediano Plazo (T+20)", "Largo Plazo (Cierre)"]
    df_hitos["Plazo / Horizonte"] = etiquetas[:len(indices_hitos)]

    # Reordenar las columnas para una lectura institucional y estructurada
    columnas_ordenadas = [
        "Plazo / Horizonte", "Fecha", 
        "ARIMA", "Δ ARIMA", 
        "Holt-Winters", "Δ Holt", 
        "Monte Carlo", "Δ Monte Carlo"
    ]
    df_hitos = df_hitos[columnas_ordenadas]

    # Convertir la columna Fecha a formato de texto estilizado
    df_hitos['Fecha'] = pd.to_datetime(df_hitos['Fecha']).dt.strftime('%d-%b-%Y')

    # 4. Desplegar la tabla interactiva aplicando estilos (reemplazando los NaNs por un guion "-")
    st.dataframe(
        df_hitos.style.format({
            "ARIMA": f"{unidad}{{:.2f}}",
            "Δ ARIMA": "{:+.2f}%",
            "Holt-Winters": f"{unidad}{{:.2f}}",
            "Δ Holt": "{:+.2f}%",
            "Monte Carlo": f"{unidad}{{:.2f}}",
            "Δ Monte Carlo": "{:+.2f}%"
        }, na_rep="-"),
        width='stretch'
    )

    # 5. Tarjetas de Consenso Rápido dinámicas (Solo evalúan los modelos activos que no sean NaN)
    st.markdown("##### Nota de Consenso Cuantitativo")
    
    final_deltas = []
    if "ARIMA" in dict_preds_futuro:
        final_deltas.append(df_comparativo["Δ ARIMA"].iloc[-1])
    if "Holt (Exponencial)" in dict_preds_futuro:
        final_deltas.append(df_comparativo["Δ Holt"].iloc[-1])
    if "Monte Carlo (Física Browniana)" in dict_preds_futuro:
        final_deltas.append(df_comparativo["Δ Monte Carlo"].iloc[-1])
        
    # Filtrar valores nulos por seguridad
    final_deltas = [x for x in final_deltas if pd.notna(x)]
    
    if len(final_deltas) > 0:
        subidas = sum([1 for x in final_deltas if x > 0])
        total_activos = len(final_deltas)
        
        if subidas == total_activos:
            st.success(f"{st.session_state.get('icon_up', ':material/arrow_warm_up:')} **Consenso Alcista Unánime:** Todos los modelos cuantitativos activos proyectan un crecimiento positivo hacia el final del período.")
        elif subidas == 0:
            st.error(f"{st.session_state.get('icon_down', ':material/arrow_cool_down:')} **Consenso Bajista Unánime:** Todas las metodologías seleccionadas apuntan a una corrección o tendencia a la baja en el horizonte seleccionado.")
        else:
            st.warning(f"{st.session_state.get('icon_warning', ':material/warning:')} **Perspectiva Mixta / Lateral:** No existe consenso absoluto entre los modelos analíticos. Las proyecciones matemáticas difieren en la trayectoria de largo plazo.")
    else:
        st.info("Seleccione al menos un modelo predictivo en la barra lateral para calcular el consenso algorítmico.")

#------------------------------------------------------------------------------

with tab2:
    st.header("Analizador de Regímenes de Mercado y Volatilidad")
    st.markdown("Identifica matemáticamente las fases estructurales del activo analizando clústeres dinámicos de volatilidad en tiempo real.")
    
    if not RUST_AVAILABLE:
        st.error("Es necesario tener el motor de Rust compilado para este análisis.")
    else:
        # Ventana de cálculo (20 observaciones para capturar cambios rápidos de estado)
        vol_móvil = motor_cuantitativo.calcular_regimenes_rust(list(y), 20)
        
        df_vol = pd.DataFrame({
            "Fecha": fechas_historicas,
            "Precio": y,
            "Volatilidad": vol_móvil
        }).tail(500)  # Mostramos el último año y medio aproximadamente para claridad visual
        
        # Clasificar régimen basado en percentiles de volatilidad histórica
        p33 = np.percentile(vol_móvil, 33)
        p66 = np.percentile(vol_móvil, 66)
        
        ultimo_regimen_vol = df_vol["Volatilidad"].iloc[-1]
        if ultimo_regimen_vol > p66:
            st.error(f"**Régimen Actual: ALTA VOLATILIDAD / ESTRÉS** (Nivel: {ultimo_regimen_vol:.1f}%)")
        elif ultimo_regimen_vol < p33:
            st.success(f"**Régimen Actual: COMPRESIÓN / CALMA** (Nivel: {ultimo_regimen_vol:.1f}%)")
        else:
            st.warning(f"**Régimen Actual: CONDICIÓN NORMAL** (Nivel: {ultimo_regimen_vol:.1f}%)")
            
        # Gráfico dinámico de Volatilidad Histórica
        fig_regimen = go.Figure()
        fig_regimen.add_trace(go.Scatter(x=df_vol["Fecha"], y=df_vol["Precio"], name="Precio", line=dict(color="blue", width=2)))
        fig_regimen.update_layout(title="Evolución del Precio en el Tiempo", yaxis_title="Precio", hovermode="x unified")
        st.plotly_chart(fig_regimen, width='stretch')
        
        fig_vol_line = go.Figure()
        fig_vol_line.add_trace(go.Scatter(x=df_vol["Fecha"], y=df_vol["Volatilidad"], name="Volatilidad Dinámica %", line=dict(color="purple", width=1.5)))
        fig_vol_line.add_hline(y=p66, line_dash="dash", line_color="red", annotation_text="Umbral de Estrés")
        fig_vol_line.add_hline(y=p33, line_dash="dash", line_color="green", annotation_text="Umbral de Calma")
        fig_vol_line.update_layout(title="Sensor Cuantitativo de Volatilidad (Fuerza del Ruido)", yaxis_title="Volatilidad Anualizada %")
        st.plotly_chart(fig_vol_line, width='stretch')

#-----------------------------------------------------------------------------------
with tab3:
    st.header("Cinemática Macroeconómica Avanzada")
    st.markdown("Eliminamos el ruido caótico convirtiendo los movimientos en **Ondas de Velocidad Porcentual** y **Desviaciones de Tendencia (Z-Score)**.")
    
    if not RUST_AVAILABLE:
        st.error("Es necesario tener el motor de Rust compilado para este análisis.")
    else:
        # Usamos una ventana de 20 para suavizar las ondas cinemáticas
        z_scores, velocidad = motor_cuantitativo.cinematica_suave_rust(list(y), 20)
        
        df_cine = pd.DataFrame({
            "Fecha": fechas_historicas,
            "Z_Score": z_scores,
            "Velocidad": velocidad
        }).tail(250) # Ventana visual óptima para analizar oscilaciones recientes
        
        # Gráfico 1: Z-Score (Sobrecompra / Sobreventa estructural)
        fig_z = go.Figure()
        fig_z.add_trace(go.Scatter(x=df_cine["Fecha"], y=df_cine["Z_Score"], name="Z-Score", line=dict(color="teal", width=2), fill='tozeroy'))
        fig_z.add_hline(y=2.0, line_dash="dot", line_color="red", annotation_text="+2 Desviaciones (Techo Máximo)")
        fig_z.add_hline(y=-2.0, line_dash="dot", line_color="green", annotation_text="-2 Desviaciones (Suelo Mínimo)")
        fig_z.update_layout(title="Métrica Z-Score: ¿Qué tan alejado está el precio de su equilibrio promedio?", yaxis_title="Desviaciones Estándar")
        st.plotly_chart(fig_z, width='stretch')
        
        # Gráfico 2: Velocidad Limpia del Impulso
        fig_vel = go.Figure()
        fig_vel.add_trace(go.Scatter(x=df_cine["Fecha"], y=df_cine["Velocidad"], name="Velocidad Impulso %", line=dict(color="crimson", width=2)))
        fig_vel.add_hline(y=0.0, line_color="gray", line_width=1)
        fig_vel.update_layout(title="Velocidad del Impulso: Tasa de variación neta del activo", yaxis_title="Aceleración Relativa %")
        st.plotly_chart(fig_vel, width='stretch')
        
        st.info(":material/info: **Cómo leer este panel:** Cuando el Z-Score cruza los límites (+2 o -2), el mercado está en anomalía matemática extrema. Las ondas rojas de velocidad muestran la inercia real del precio libre del ruido de la cotización del día a día.")

# ==========================================
# PESTAÑA 4: LABORATATORIO CUANTITATIVO AVANZADO
# ==========================================
with tab4:
    st.header("Análisis de Grado Institucional")
    if not RUST_AVAILABLE:
        st.error(":material/warning: Necesitas compilar el motor de Rust para acceder a esta pestaña (maturin develop --release)")
    else:
        # --- 1. EXPONENTE DE HURST ---
        st.subheader("1. Memoria del Mercado (Exponente de Hurst)")
        st.markdown("Calcula matemáticamente si la tendencia actual tiene 'memoria' e inercia ($H > 0.5$) o si es puro ruido aleatorio ($H = 0.5$).")
        
        h_val = motor_cuantitativo.hurst_exponent_rust(list(y))
        
        fig_hurst = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = h_val,
            title = {'text': "Exponente de Hurst (H)"},
            domain = {'x': [0, 1], 'y': [0, 1]},
            gauge = {
                'axis': {'range': [0, 1]},
                'bar': {'color': "black"},
                'steps': [
                    {'range': [0, 0.45], 'color': "red"},
                    {'range': [0.45, 0.55], 'color': "lightgray"},
                    {'range': [0.55, 1.0], 'color': "green"}],
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': h_val}
            }
        ))
        fig_hurst.update_layout(height=300)
        st.plotly_chart(fig_hurst, width='stretch')
        
        if h_val > 0.6: st.success(":material/data_info_alert: **Resultado:** Fuerte tendencia con inercia. Es muy probable que la dirección actual continúe.")
        elif h_val < 0.4: st.error(":material/data_info_alert:  **Resultado:** Reversión a la media. El mercado está errático y rebotando constantemente.")
        else: st.warning(":material/data_info_alert:  **Resultado:** Paseo Aleatorio. El comportamiento actual es matemáticamente impredecible a corto plazo.")

        st.markdown("---")

        # --- 2. RADAR DE PATRONES ---
        st.subheader(f"2. Radar de Fractales Históricos ({horizonte} {frecuencia})")
        st.markdown("El motor escaneó todo el pasado para encontrar el momento geométricamente más parecido al actual.")
        
        idx_match, similitud = motor_cuantitativo.encontrar_patron_rust(list(y), horizonte)
        
        if idx_match != 0:
            hist_match = y[idx_match : idx_match + horizonte]
            fechas_match = fechas_historicas[idx_match : idx_match + horizonte]
            hist_actual = y[-horizonte:]
            
            # Normalizamos a base 100 para poder comparar manzanas con manzanas visualmente
            norm_actual = (hist_actual / hist_actual[0]) * 100
            norm_match = (hist_match / hist_match[0]) * 100
            
            fig_patron = go.Figure()
            fig_patron.add_trace(go.Scatter(y=norm_actual, mode='lines', name='Comportamiento Actual', line=dict(color='blue', width=3)))
            fig_patron.add_trace(go.Scatter(y=norm_match, mode='lines', name=f'Patrón Histórico ({fechas_match[0].strftime("%b %Y")})', line=dict(color='orange', dash='dash')))
            fig_patron.update_layout(title=f"Similitud Matemática: {similitud:.1f}%", yaxis_title="Índice Base 100", xaxis_title=f"Días/Meses desde inicio del patrón")
            
            st.plotly_chart(fig_patron, width='stretch')
            
            # Qué pasó después
            try:
                precio_antes = y[idx_match + horizonte - 1]
                precio_despues = y[idx_match + (horizonte * 2) - 1]
                var_hist = ((precio_despues - precio_antes) / precio_antes) * 100
                st.info(f":material/chat_info: **La última vez que pasó esto:** En el período posterior al patrón histórico, el precio varió un **{var_hist:.2f}%**.")
            except IndexError:
                pass # Por si el patrón encontrado fue muy cerca del final de la historia

        st.markdown("---")

        # --- 3. RIESGO EXTREMO (VaR y CVaR) ---
        st.subheader("3. Prueba de Estrés: Value at Risk (VaR 95%)")
        st.markdown("Analizando las peores colas de probabilidad entre 1.000.000 de universos paralelos.")
        
        ret_mean = pd.Series(y).pct_change().dropna().mean()
        ret_std = pd.Series(y).pct_change().dropna().std()
        var_95, cvar_95, dist_sample = motor_cuantitativo.riesgo_extremo_rust(y[-1], ret_mean, ret_std, horizonte, 1_000_000)
        
        fig_var = px.histogram(dist_sample, nbins=100, title=f"Distribución de {unidad} proyectados a {horizonte} {frecuencia}")
        fig_var.add_vline(x=var_95, line_dash="dash", line_color="orange", annotation_text=f"VaR 95%: {unidad}{var_95:.2f}")
        fig_var.add_vline(x=cvar_95, line_dash="solid", line_color="red", annotation_text=f"CVaR 95%: {unidad}{cvar_95:.2f}")
        st.plotly_chart(fig_var, width='stretch')
        
        col1, col2 = st.columns(2)
        col1.metric("Riesgo (VaR 95%)", f"{unidad}{var_95:.2f}", "Existe un 5% de riesgo de superar este nivel")
        col2.metric("Catástrofe (CVaR)", f"{unidad}{cvar_95:.2f}", "Si rompemos el VaR, este sería el promedio esperado")

        # (Esto va dentro del bloque de `with tab4:`, al final, debajo del gráfico de Riesgo Extremo)

        st.markdown("---")

        # --- 4. GEOMETRÍA FRACTAL DE MERCADO ---
        st.subheader("4. Geometría Fractal (Soportes y Resistencias Estructurales)")
        st.markdown("Identifica los puntos de inflexión exactos donde la estructura matemática del mercado gira. Acompañado de los últimos niveles clave a vigilar.")
        
        # Obtenemos los fractales calculados desde Rust
        idx_res, val_res, idx_sop, val_sop = motor_cuantitativo.fractales_geometricos_rust(list(y))
        
        # Filtramos para visualizar solo el período reciente (últimos 200 datos) para mayor claridad
        ultimos_n = 200 if len(y) > 200 else len(y)
        hist_reciente = y[-ultimos_n:]
        fechas_recientes = fechas_historicas[-ultimos_n:]
        
        fig_fractal = go.Figure()
        # Línea de precio
        fig_fractal.add_trace(go.Scatter(x=fechas_recientes, y=hist_reciente, mode='lines', name='Precio', line=dict(color='gray', width=1.5)))
        
        # Filtrar los puntos fractales que caen dentro del período que estamos graficando
        offset = len(y) - ultimos_n
        x_res_plot = [fechas_historicas[i] for i in idx_res if i >= offset]
        y_res_plot = [val_res[idx_res.index(i)] for i in idx_res if i >= offset]
        
        x_sop_plot = [fechas_historicas[i] for i in idx_sop if i >= offset]
        y_sop_plot = [val_sop[idx_sop.index(i)] for i in idx_sop if i >= offset]

        # Triángulos Rojos hacia abajo (Resistencias)
        fig_fractal.add_trace(go.Scatter(
            x=x_res_plot, y=y_res_plot, mode='markers', name='Techo Estructural (Resistencia)',
            marker=dict(symbol='triangle-down', size=12, color='red', line=dict(width=1, color='darkred'))
        ))
        
        # Triángulos Verdes hacia arriba (Soportes)
        fig_fractal.add_trace(go.Scatter(
            x=x_sop_plot, y=y_sop_plot, mode='markers', name='Suelo Estructural (Soporte)',
            marker=dict(symbol='triangle-up', size=12, color='green', line=dict(width=1, color='darkgreen'))
        ))
        
        fig_fractal.update_layout(title="Mapeo Geométrico de Puntos Pivot", hovermode="x unified")
        st.plotly_chart(fig_fractal, width='stretch')

        # TABLA EXPLICATIVA PARA EL USUARIO
        st.markdown("#### Niveles Críticos a Vigilar")
        st.markdown("Si el precio actual logra cruzar hacia arriba la **Última Resistencia**, se genera una señal de suba fuerte. Si cruza hacia abajo el **Último Soporte**, hay riesgo de caída acelerada.")
        
        # Armar un DataFrame ordenado de los últimos fractales detectados
        datos_tabla = []
        for i, idx in enumerate(idx_res[-3:]): # Traemos las últimas 3 resistencias
            datos_tabla.append({"Fecha": fechas_historicas[idx], "Tipo": "🔴 Resistencia (Techo)", "Nivel": val_res[-3:][i]})
        for i, idx in enumerate(idx_sop[-3:]): # Traemos los últimos 3 soportes
            datos_tabla.append({"Fecha": fechas_historicas[idx], "Tipo": "🟢 Soporte (Suelo)", "Nivel": val_sop[-3:][i]})
            
        df_niveles = pd.DataFrame(datos_tabla).sort_values(by="Fecha", ascending=False).reset_index(drop=True)
        # Formateo de fecha y valores
        df_niveles['Fecha'] = df_niveles['Fecha'].dt.strftime('%d-%b-%Y')
        
        st.dataframe(df_niveles.style.format({"Nivel": f"{unidad}{{:.2f}}"}), width='stretch')