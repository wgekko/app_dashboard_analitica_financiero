use pyo3::prelude::*;
use rand::thread_rng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

// 1. MONTE CARLO TRADICIONAL
#[pyfunction]
fn monte_carlo_rust(ultimo_precio: f64, mu: f64, sigma: f64, horizonte: usize, num_simulaciones: usize) -> PyResult<Vec<f64>> {
    let normal = Normal::new(0.0, 1.0).unwrap();
    let drift = mu - (0.5 * sigma * sigma);
    let paths: Vec<Vec<f64>> = (0..num_simulaciones).into_par_iter().map(|_| {
        let mut rng = thread_rng();
        let mut path = Vec::with_capacity(horizonte);
        let mut precio = ultimo_precio;
        for _ in 0..horizonte {
            let shock = normal.sample(&mut rng);
            precio = precio * f64::exp(drift + sigma * shock);
            path.push(precio);
        }
        path
    }).collect();

    let mut medianas = Vec::with_capacity(horizonte);
    for day in 0..horizonte {
        let mut dia_valores: Vec<f64> = paths.iter().map(|p| p[day]).collect();
        dia_valores.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        medianas.push(dia_valores[num_simulaciones / 2]);
    }
    Ok(medianas)
}

// 2. RADAR DE PATRONES HISTÓRICOS
#[pyfunction]
fn encontrar_patron_rust(precios: Vec<f64>, ventana: usize) -> PyResult<(usize, f64)> {
    let n = precios.len();
    if n < ventana * 2 { return Ok((0, 0.0)); }
    
    let patron_actual = &precios[n - ventana..];
    let max_actual = patron_actual.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min_actual = patron_actual.iter().cloned().fold(f64::INFINITY, f64::min);
    let rango_actual = (max_actual - min_actual).max(1e-8);
    let patron_norm: Vec<f64> = patron_actual.iter().map(|x| (x - min_actual) / rango_actual).collect();
    
    let mut mejor_indice = 0;
    let mut menor_distancia = f64::INFINITY;
    
    let resultados: Vec<(usize, f64)> = (0..(n - ventana * 2)).into_par_iter().map(|i| {
        let segmento = &precios[i..i + ventana];
        let max_seg = segmento.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_seg = segmento.iter().cloned().fold(f64::INFINITY, f64::min);
        let rango_seg = (max_seg - min_seg).max(1e-8);
        let mut distancia = 0.0;
        for j in 0..ventana {
            let val_norm = (segmento[j] - min_seg) / rango_seg;
            distancia += (patron_norm[j] - val_norm).powi(2);
        }
        (i, distancia)
    }).collect();

    for (indice, distancia) in resultados {
        if distancia < menor_distancia {
            menor_distancia = distancia;
            mejor_indice = indice;
        }
    }
    let similitud = (1.0 / (1.0 + menor_distancia)).max(0.0).min(1.0) * 100.0;
    Ok((mejor_indice, similitud))
}

// 3. EXPONENTE DE HURST
#[pyfunction]
fn hurst_exponent_rust(precios: Vec<f64>) -> PyResult<f64> {
    let n = precios.len();
    if n < 50 { return Ok(0.5); }
    let mut log_rets = Vec::with_capacity(n - 1);
    for i in 1..n { log_rets.push((precios[i] / precios[i - 1]).ln()); }
    let (mut rs_values, mut lags) = (Vec::new(), Vec::new());
    let (min_lag, max_lag) = (10, n / 2);
    let step = ((max_lag - min_lag) / 10).max(1);
    
    for lag in (min_lag..max_lag).step_by(step) {
        let mut chunk_rs = Vec::new();
        for chunk in log_rets.chunks(lag) {
            if chunk.len() == lag {
                let mean = chunk.iter().sum::<f64>() / lag as f64;
                let mut y = Vec::with_capacity(lag);
                let mut cumsum = 0.0;
                for &val in chunk {
                    cumsum += val - mean;
                    y.push(cumsum);
                }
                let max_y = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let min_y = y.iter().cloned().fold(f64::INFINITY, f64::min);
                let r = max_y - min_y;
                let variance = chunk.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / lag as f64;
                let s = variance.sqrt();
                if s > 1e-8 { chunk_rs.push(r / s); }
            }
        }
        if !chunk_rs.is_empty() {
            let avg_rs = chunk_rs.iter().sum::<f64>() / chunk_rs.len() as f64;
            rs_values.push(avg_rs.ln());
            lags.push((lag as f64).ln());
        }
    }
    if lags.is_empty() { return Ok(0.5); }
    let mean_x = lags.iter().sum::<f64>() / lags.len() as f64;
    let mean_y = rs_values.iter().sum::<f64>() / rs_values.len() as f64;
    let (mut cov_xy, mut var_x) = (0.0, 0.0);
    for i in 0..lags.len() {
        cov_xy += (lags[i] - mean_x) * (rs_values[i] - mean_y);
        var_x += (lags[i] - mean_x).powi(2);
    }
    Ok(if var_x == 0.0 { 0.5 } else { cov_xy / var_x })
}

// 4. ANÁLISIS DE RIESGO EXTREMO
#[pyfunction]
fn riesgo_extremo_rust(ultimo_precio: f64, mu: f64, sigma: f64, horizonte: usize, num_simulaciones: usize) -> PyResult<(f64, f64, Vec<f64>)> {
    let normal = Normal::new(0.0, 1.0).unwrap();
    let drift = mu - (0.5 * sigma * sigma);
    let mut precios_finales: Vec<f64> = (0..num_simulaciones).into_par_iter().map(|_| {
        let mut rng = thread_rng();
        let mut precio = ultimo_precio;
        for _ in 0..horizonte {
            precio = precio * f64::exp(drift + sigma * normal.sample(&mut rng));
        }
        precio
    }).collect();
    precios_finales.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    let idx_95 = (num_simulaciones as f64 * 0.95) as usize;
    let var_95 = precios_finales[idx_95];
    let sum_cvar: f64 = precios_finales[idx_95..].iter().sum();
    let cvar_95 = sum_cvar / (num_simulaciones - idx_95) as f64;
    let step = (num_simulaciones / 5000).max(1);
    let dist_sample: Vec<f64> = (0..num_simulaciones).step_by(step).map(|i| precios_finales[i]).collect();
    Ok((var_95, cvar_95, dist_sample))
}

// NUEVO - 5. ANALIZADOR DE REGÍMENES DE MERCADO (Para Pestaña 2)
#[pyfunction]
fn calcular_regimenes_rust(precios: Vec<f64>, ventana: usize) -> PyResult<Vec<f64>> {
    let n = precios.len();
    let mut vols = vec![0.0; n];
    if n < ventana + 1 { return Ok(vols); }

    let mut log_returns = vec![0.0; n - 1];
    for i in 1..n {
        log_returns[i - 1] = (precios[i] / precios[i - 1]).ln();
    }

    // Calcular desviación estándar móvil en paralelo
    let calculos: Vec<(usize, f64)> = (ventana..n).into_par_iter().map(|i| {
        let chunk = &log_returns[i - ventana..i - 1];
        let mean = chunk.iter().sum::<f64>() / chunk.len() as f64;
        let variance = chunk.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / chunk.len() as f64;
        (i, variance.sqrt() * f64::sqrt(252.0) * 100.0) // Volatilidad Anualizada en %
    }).collect();

    for (idx, vol) in calculos {
        vols[idx] = vol;
    }
    Ok(vols)
}

// NUEVO - 6. CINEMÁTICA AVANZADA SUAVIZADA (Para Pestaña 3)
#[pyfunction]
fn cinematica_suave_rust(precios: Vec<f64>, ventana: usize) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let n = precios.len();
    let mut z_scores = vec![0.0; n];
    let mut velocidad = vec![0.0; n];
    if n < ventana { return Ok((z_scores, velocidad)); }

    let resultados: Vec<(usize, f64, f64)> = (ventana..n).into_par_iter().map(|i| {
        let chunk = &precios[i - ventana..i];
        let mean = chunk.iter().sum::<f64>() / ventana as f64;
        let variance = chunk.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ventana as f64;
        let std = variance.sqrt();
        
        let z = if std > 1e-8 { (precios[i] - mean) / std } else { 0.0 };
        // Tasa de cambio porcentual limpia respecto al inicio del bloque móvile
        let vel = ((precios[i] - precios[i - ventana]) / precios[i - ventana]) * 100.0;
        
        (i, z, vel)
    }).collect();

    for (idx, z, vel) in resultados {
        z_scores[idx] = z;
        velocidad[idx] = vel;
    }
    Ok((z_scores, velocidad))
}

#[pymodule]
fn motor_cuantitativo(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(monte_carlo_rust, m)?)?;
    m.add_function(wrap_pyfunction!(encontrar_patron_rust, m)?)?;
    m.add_function(wrap_pyfunction!(hurst_exponent_rust, m)?)?;
    m.add_function(wrap_pyfunction!(riesgo_extremo_rust, m)?)?;
    m.add_function(wrap_pyfunction!(calcular_regimenes_rust, m)?)?;
    m.add_function(wrap_pyfunction!(cinematica_suave_rust, m)?)?;
    Ok(())
}