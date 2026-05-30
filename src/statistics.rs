use num_complex::Complex64;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use rand::SeedableRng;
use rand_distr::{Normal, Distribution};

#[derive(Debug, Error)]
pub enum StatisticsError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("Empty data provided")]
    EmptyData,
    #[error("Dimension mismatch: {0}")]
    DimensionMismatch(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnrResult {
    pub snr: Array1<f64>,
    pub times: Array1<f64>,
    pub peak_snr: f64,
    pub peak_time: f64,
    pub peak_index: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionResult {
    pub detected: bool,
    pub snr_threshold: f64,
    pub peak_snr: f64,
    pub peak_time: f64,
    pub significance: f64,
    pub false_alarm_rate: f64,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventCandidate {
    pub peak_snr: f64,
    pub peak_time: f64,
    pub template_index: usize,
    pub m1: f64,
    pub m2: f64,
    pub significance: f64,
    pub snr_series: Array1<f64>,
}

pub fn mean(data: &[f64]) -> Result<f64, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    Ok(data.iter().sum::<f64>() / data.len() as f64)
}

pub fn variance(data: &[f64]) -> Result<f64, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    let m = mean(data)?;
    let var = data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / data.len() as f64;
    Ok(var)
}

pub fn std(data: &[f64]) -> Result<f64, StatisticsError> {
    Ok(variance(data)?.sqrt())
}

pub fn median(data: &[f64]) -> Result<f64, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 0 {
        Ok((sorted[n / 2 - 1] + sorted[n / 2]) / 2.0)
    } else {
        Ok(sorted[n / 2])
    }
}

pub fn percentile(data: &[f64], p: f64) -> Result<f64, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if !(0.0..=100.0).contains(&p) {
        return Err(StatisticsError::InvalidParameter(
            "Percentile must be in [0, 100]".to_string(),
        ));
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    if lower == upper {
        Ok(sorted[lower])
    } else {
        let frac = rank - lower as f64;
        Ok(sorted[lower] * (1.0 - frac) + sorted[upper] * frac)
    }
}

pub fn rms(data: &[f64]) -> Result<f64, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    let sum_sq = data.iter().map(|x| x * x).sum::<f64>();
    Ok((sum_sq / data.len() as f64).sqrt())
}

pub fn snr_from_amplitude(signal: f64, noise_std: f64) -> Result<f64, StatisticsError> {
    if noise_std <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Noise standard deviation must be positive".to_string(),
        ));
    }
    Ok(signal / noise_std)
}

pub fn optimal_snr(template_fft: &[Complex64], data_fft: &[Complex64], psd: &[f64]) -> Result<f64, StatisticsError> {
    if template_fft.len() != data_fft.len() || template_fft.len() != psd.len() {
        return Err(StatisticsError::DimensionMismatch(
            "All arrays must have the same length".to_string(),
        ));
    }
    if template_fft.is_empty() {
        return Err(StatisticsError::EmptyData);
    }

    let mut numerator = Complex64::new(0.0, 0.0);
    let mut denominator = 0.0;

    for i in 0..template_fft.len() {
        let psd_val = psd[i];
        if psd_val > 0.0 {
            numerator += template_fft[i].conj() * data_fft[i] / psd_val;
            denominator += template_fft[i].norm_sqr() / psd_val;
        }
    }

    if denominator <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Template power is zero or negative".to_string(),
        ));
    }

    Ok(numerator.norm() / denominator.sqrt())
}

pub fn snr_time_series(
    snr: &Array1<f64>,
    times: &Array1<f64>,
) -> Result<SnrResult, StatisticsError> {
    if snr.is_empty() || times.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if snr.len() != times.len() {
        return Err(StatisticsError::DimensionMismatch(
            "SNR and times arrays must have the same length".to_string(),
        ));
    }

    let (peak_index, &peak_snr) = snr
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .ok_or(StatisticsError::EmptyData)?;

    let peak_time = times[peak_index];

    Ok(SnrResult {
        snr: snr.clone(),
        times: times.clone(),
        peak_snr,
        peak_time,
        peak_index,
    })
}

pub fn gaussian_false_alarm_probability(snr: f64) -> f64 {
    0.5 * (1.0 - libm::erf(snr / std::f64::consts::SQRT_2))
}

pub fn false_alarm_rate(snr: f64, sample_rate: f64, n_samples: usize) -> f64 {
    let p = gaussian_false_alarm_probability(snr);
    p * sample_rate * n_samples as f64
}

pub fn significance(snr: f64) -> f64 {
    snr
}

pub fn detection_statistic(
    snr_series: &Array1<f64>,
    threshold: f64,
    sample_rate: f64,
) -> Result<DetectionResult, StatisticsError> {
    if snr_series.is_empty() {
        return Err(StatisticsError::EmptyData);
    }

    let peak_snr = snr_series
        .iter()
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let peak_index = snr_series
        .iter()
        .position(|&x| x == peak_snr)
        .ok_or(StatisticsError::EmptyData)?;
    let peak_time = peak_index as f64 / sample_rate;

    let detected = peak_snr >= threshold;
    let sig = significance(peak_snr);
    let far = false_alarm_rate(threshold, sample_rate, snr_series.len());
    let confidence = if detected {
        1.0 - gaussian_false_alarm_probability(peak_snr)
    } else {
        gaussian_false_alarm_probability(peak_snr)
    };

    Ok(DetectionResult {
        detected,
        snr_threshold: threshold,
        peak_snr,
        peak_time,
        significance: sig,
        false_alarm_rate: far,
        confidence,
    })
}

pub fn find_peaks(
    snr_series: &Array1<f64>,
    threshold: f64,
    min_distance: usize,
) -> Result<Vec<usize>, StatisticsError> {
    if snr_series.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if min_distance == 0 {
        return Err(StatisticsError::InvalidParameter(
            "Minimum distance must be positive".to_string(),
        ));
    }

    let mut peaks = Vec::new();
    let n = snr_series.len();

    for i in 1..n - 1 {
        if snr_series[i] >= threshold
            && snr_series[i] > snr_series[i - 1]
            && snr_series[i] >= snr_series[i + 1]
        {
            if let Some(&last) = peaks.last() {
                if i - last >= min_distance {
                    peaks.push(i);
                } else if snr_series[i] > snr_series[last] {
                    *peaks.last_mut().unwrap() = i;
                }
            } else {
                peaks.push(i);
            }
        }
    }

    peaks.sort_by(|&a, &b| snr_series[b].partial_cmp(&snr_series[a]).unwrap_or(std::cmp::Ordering::Equal));
    Ok(peaks)
}

pub fn trigger_events(
    snr_matrix: &Array2<f64>,
    mass_grid: &Array2<f64>,
    times: &Array1<f64>,
    threshold: f64,
    min_distance: usize,
) -> Result<Vec<EventCandidate>, StatisticsError> {
    if snr_matrix.is_empty() || mass_grid.is_empty() || times.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if snr_matrix.nrows() != mass_grid.nrows() {
        return Err(StatisticsError::DimensionMismatch(
            "SNR matrix rows must match mass grid rows".to_string(),
        ));
    }
    if snr_matrix.ncols() != times.len() {
        return Err(StatisticsError::DimensionMismatch(
            "SNR matrix columns must match times length".to_string(),
        ));
    }

    let mut candidates = Vec::new();

    for template_idx in 0..snr_matrix.nrows() {
        let snr_series = snr_matrix.row(template_idx).to_owned();
        let peaks = find_peaks(&snr_series, threshold, min_distance)?;

        for &peak_idx in &peaks {
            let peak_snr = snr_series[peak_idx];
            let peak_time = times[peak_idx];
            let m1 = mass_grid[[template_idx, 0]];
            let m2 = mass_grid[[template_idx, 1]];
            let sig = significance(peak_snr);

            candidates.push(EventCandidate {
                peak_snr,
                peak_time,
                template_index: template_idx,
                m1,
                m2,
                significance: sig,
                snr_series: snr_series.clone(),
            });
        }
    }

    candidates.sort_by(|a, b| b.peak_snr.partial_cmp(&a.peak_snr).unwrap_or(std::cmp::Ordering::Equal));
    Ok(candidates)
}

pub fn noise_weighted_inner_product(
    a: &[Complex64],
    b: &[Complex64],
    psd: &[f64],
    df: f64,
) -> Result<Complex64, StatisticsError> {
    if a.len() != b.len() || a.len() != psd.len() {
        return Err(StatisticsError::DimensionMismatch(
            "All arrays must have the same length".to_string(),
        ));
    }
    if a.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if df <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Frequency resolution must be positive".to_string(),
        ));
    }

    let mut result = Complex64::new(0.0, 0.0);
    for i in 0..a.len() {
        let psd_val = psd[i];
        if psd_val > 0.0 {
            result += a[i].conj() * b[i] / psd_val;
        }
    }

    Ok(4.0 * df * result)
}

pub fn overlap(
    a: &[Complex64],
    b: &[Complex64],
    psd: &[f64],
    df: f64,
) -> Result<f64, StatisticsError> {
    let ip_ab = noise_weighted_inner_product(a, b, psd, df)?;
    let ip_aa = noise_weighted_inner_product(a, a, psd, df)?.re;
    let ip_bb = noise_weighted_inner_product(b, b, psd, df)?.re;

    if ip_aa <= 0.0 || ip_bb <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Template power must be positive".to_string(),
        ));
    }

    Ok(ip_ab.re / (ip_aa * ip_bb).sqrt())
}

pub fn compute_effective_distance(
    amplitude: f64,
    snr: f64,
    horizon_snr: f64,
) -> Result<f64, StatisticsError> {
    if amplitude <= 0.0 || snr <= 0.0 || horizon_snr <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Amplitude, SNR, and horizon SNR must be positive".to_string(),
        ));
    }
    Ok(amplitude * horizon_snr / snr)
}

pub fn generate_gaussian_noise(n_samples: usize, mean: f64, std: f64, seed: Option<u64>) -> Result<Array1<f64>, StatisticsError> {
    if n_samples == 0 {
        return Err(StatisticsError::InvalidParameter(
            "Number of samples must be positive".to_string(),
        ));
    }
    if std <= 0.0 {
        return Err(StatisticsError::InvalidParameter(
            "Standard deviation must be positive".to_string(),
        ));
    }

    let mut rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_entropy(),
    };

    let normal = Normal::new(mean, std).map_err(|e| {
        StatisticsError::InvalidParameter(format!("Failed to create normal distribution: {}", e))
    })?;

    Ok(Array1::from_iter((0..n_samples).map(|_| normal.sample(&mut rng))))
}

pub fn chi_squared_test(
    data: &[f64],
    expected: &[f64],
    bins: usize,
) -> Result<(f64, f64), StatisticsError> {
    if data.is_empty() || expected.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if data.len() != expected.len() {
        return Err(StatisticsError::DimensionMismatch(
            "Data and expected arrays must have the same length".to_string(),
        ));
    }
    if bins == 0 {
        return Err(StatisticsError::InvalidParameter(
            "Number of bins must be positive".to_string(),
        ));
    }

    let min_val = data.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    let max_val = data.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let bin_width = (max_val - min_val) / bins as f64;

    let mut observed_counts = vec![0; bins];
    let mut expected_counts = vec![0; bins];

    for (&d, &e) in data.iter().zip(expected.iter()) {
        let d_bin = ((d - min_val) / bin_width).floor() as usize;
        let e_bin = ((e - min_val) / bin_width).floor() as usize;
        let d_bin = d_bin.min(bins - 1);
        let e_bin = e_bin.min(bins - 1);
        observed_counts[d_bin] += 1;
        expected_counts[e_bin] += 1;
    }

    let mut chi_sq = 0.0;
    for i in 0..bins {
        let o = observed_counts[i] as f64;
        let e = expected_counts[i] as f64;
        if e > 0.0 {
            chi_sq += (o - e).powi(2) / e;
        }
    }

    let dof = (bins - 1) as f64;
    let p_value = 1.0 - gamma_lower_inc(dof / 2.0, chi_sq / 2.0);

    Ok((chi_sq, p_value))
}

fn gamma_lower_inc(s: f64, x: f64) -> f64 {
    if x < 0.0 || s <= 0.0 {
        return 0.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x < s + 1.0 {
        let mut term = 1.0 / s;
        let mut sum = term;
        for n in 1..100 {
            term *= x / (s + n as f64);
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        sum * (-x).exp() * x.powf(s) / gamma(s)
    } else {
        let mut term = 1.0 / x;
        let mut sum = term;
        for n in 1..100 {
            term *= -(s - n as f64) / x;
            sum += term;
            if term.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        1.0 - (-x).exp() * x.powf(s) / gamma(s) * sum
    }
}

fn gamma(x: f64) -> f64 {
    let g = 7.0;
    let c = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];

    if x < 0.5 {
        std::f64::consts::PI / ((std::f64::consts::PI * x).sin() * gamma(1.0 - x))
    } else {
        let x = x - 1.0;
        let mut a = c[0];
        let t = x + g + 0.5;
        for i in 1..c.len() {
            a += c[i] / (x + i as f64);
        }
        (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
    }
}

pub fn auto_correlation(data: &[f64], max_lag: usize) -> Result<Array1<f64>, StatisticsError> {
    if data.is_empty() {
        return Err(StatisticsError::EmptyData);
    }
    if max_lag >= data.len() {
        return Err(StatisticsError::InvalidParameter(
            "Max lag must be less than data length".to_string(),
        ));
    }

    let n = data.len();
    let m = mean(data)?;
    let var = variance(data)?;

    let mut acf = Array1::zeros(max_lag + 1);
    acf[0] = 1.0;

    for lag in 1..=max_lag {
        let mut sum = 0.0;
        for i in 0..n - lag {
            sum += (data[i] - m) * (data[i + lag] - m);
        }
        acf[lag] = sum / ((n - lag) as f64 * var);
    }

    Ok(acf)
}
