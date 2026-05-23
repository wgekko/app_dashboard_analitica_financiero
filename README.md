# Hybrid Quantitative Finance & Macroeconomic Analytics Dashboard (Python & Rust)

Dashboard de grado institucional diseñado para la analítica avanzada, la sensorización de riesgos sistémicos y la detección de *Red Flags* estructurales en variables macroeconómicas de alta volatilidad (tales como la cotización del Dólar y el Índice de Precios al Consumidor - IPC).

Este sistema abandona el enfoque predictivo ingenuo de precios nominales y adopta un marco analítico basado en la **física del movimiento de precios**, la **geometría fractal** y el **cálculo numérico de alto rendimiento**, explotando la potencia computacional de **Rust** para el procesamiento pesado en microsegundos y la flexibilidad de **Python/Streamlit** para la interfaz analítica.

---

## 🛠️ Arquitectura de Módulos Core

### 1. 🔮 Proyecciones (`Tab 1`)
* **Modelos Implementados:** Modelado clásico autorregresivo (ARIMA), Suavizado Exponencial Lineal (Holt) y Simulación Dinámica de Monte Carlo (Física Browniana).
* **Lógica Institucional:** Cuadro de hitos temporales paramétricos ($T+1$, $T+5$, $T+20$, Cierre de Horizonte) que extrae los rendimientos esperados (Delta %) y genera un indicador dinámico de consenso algorítmico (Alcista/Bajista/Mixto) bajo criterios estrictos de control de fallas (*NaN-Safe*).

### 2. 📊 Régimen Mercado/Volatilidad (`Tab 2`)
* **Motor Dinámico:** Segmentación del mercado mediante el cálculo de la volatilidad histórica anualizada móvil en ventanas cortas (20 períodos).
* **Sensorización de Estado:** Clasificación automatizada del ecosistema macroeconómico en fases estructurales basadas en percentiles estadísticos: *Compresión/Calma* ($<P_{33}$), *Condición Normal* y *Alta Volatilidad/Estrés* ($>P_{66}$).

### 3. ⚛️ Modelo c/Física (`Tab 3`)
* **Cinemática Macroeconómica Avanzada:** Se elimina el ruido caótico del mercado y las variaciones crudas, convirtiendo los movimientos direccionales en **Ondas de Velocidad Porcentual**.
* **Z-Score Estructural:** Cálculo en tiempo real de sobrecompra o sobreventa estructural mediante desviaciones estándar ($Z-Score$), identificando visualmente qué tan alejado está el precio de su equilibrio matemático promedio (límites +2/-2).

### 4. 📈 Análisis Estadístico (`Tab 4`)
* **Monitor Base de Inercia:** Utiliza cálculo numérico fundamental para aislar los vectores matemáticos detrás del activo.
* **Cálculo de Derivadas Reales:** Procesa la 1° Derivada (velocidad cinética) y la 2° Derivada (aceleración/momentum) libre de oscilaciones espasmódicas, estableciendo las métricas base para evaluar la fuerza o el agotamiento del mercado.

### 5. 🔬 Modelos Avanzados - Laboratorio Cuantitativo (`Tab 5`)
* **Memoria de Largo Plazo (Exponente de Hurst):** Diagnóstico matemático de persistencia fractal ($H > 0.60$, tendencia dura) o comportamiento antipersistente ($H < 0.40$).
* **Radar de Patrones Históricos:** Algoritmo que escanea toda la serie histórica y aísla el período exacto de mayor similitud geométrica con el entorno actual (autosimilitud).
* **Prueba de Estrés Extremo (VaR & CVaR 95%):** Motor de simulación en Rust de ejecución ultra veloz que computa 1.000.000 de trayectorias paralelas para aislar el riesgo catastrófico.
* **Geometría Fractal (Puntos Pivot):** Mapeo automatizado de soportes y resistencias estructurales delineando una tabla analítica de "Niveles Críticos a Vigilar".

### 6. 🚨 Alertas de Riesgo (`Tab 6`)
* **Diagnóstico de Red Flags Estructurales:** Motor de inferencia cuantitativa que cruza los vectores cinéticos calculados para predecir colapsos y anomalías.
* **Detección de Patrones de Peligro:**
  * *Expansión Parabólica:* Movimientos alimentados de forma geométrica (Aceleración y Velocidad Positivas). Peligro extremo de descontrol nominal.
  * *Divergencia Ciega:* El precio sigue subiendo pero la aceleración colapsa (Aceleración Negativa). Señal de techo inminente.
* **Energía de Presión Acumulada (Integral):** Cálculo del área geométrica total de separación entre el precio y su equilibrio, funcionando como un resorte macroeconómico previo a shocks devaluatorios.

---

## 🚀 Requisitos de Instalación y Despliegue

### Prerrequisitos
* **Python 3.10+**
* **Rust & Cargo** (Entorno de compilación nativo)
* **Maturin** (Para la compilación de bindings híbridos de Rust a Python)

### Instalación del Entorno
1. Clonar el repositorio.
https://github.com/wgekko/app_dashboard_analitica_financiero.git


video demo




https://github.com/user-attachments/assets/19258ed3-0c93-442e-a08d-c660e634842c








