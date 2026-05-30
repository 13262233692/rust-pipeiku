//! Pipeiku - 高性能引力波信号模板匹配库
//!
//! 该库提供了致密双星并合 (CBC) 引力波信号的模板生成、
//! 匹配滤波、SNR 计算和统计分析功能。

use ndarray::{Array1, Array2};
use thiserror::Error;

pub mod waveform;
pub mod fft;
pub mod statistics;
pub mod phenomd;
pub mod mcmc;

#[cfg(feature = "python")]
pub mod python;

pub use waveform::{
    BinaryParameters, Waveform, CBCWaveformGenerator,
    generate_template_bank, generate_mass_aligned_templates,
    WaveformError,
};

pub use fft::{
    FftEngine, PowerSpectrum, MatchedFilter, FftError,
    next_power_of_two, cross_correlation, convolve,
    compute_psd, hann_window, generate_colored_noise,
    batch_match_filter,
};

pub use statistics::{
    SnrResult, DetectionResult, EventCandidate, StatisticsError,
    mean, variance, std, median, percentile, rms,
    snr_from_amplitude, optimal_snr, snr_time_series,
    gaussian_false_alarm_probability, false_alarm_rate,
    significance, detection_statistic, find_peaks,
    trigger_events, noise_weighted_inner_product, overlap,
    compute_effective_distance, generate_gaussian_noise,
    chi_squared_test, auto_correlation,
};

pub use phenomd::{
    IMRPhenomD, PhenomDParameters, PhenomDError,
};

pub use mcmc::{
    MCMCSampler, MCMCConfig, MCMCResult, MCMCSample,
    ParameterBounds, MCMCError,
    mcmc_parameter_estimation,
};

#[derive(Debug, Error)]
pub enum PipeikuError {
    #[error("Waveform error: {0}")]
    Waveform(#[from] WaveformError),
    #[error("FFT error: {0}")]
    Fft(#[from] FftError),
    #[error("Statistics error: {0}")]
    Statistics(#[from] StatisticsError),
    #[error("PhenomD error: {0}")]
    PhenomD(#[from] PhenomDError),
    #[error("MCMC error: {0}")]
    MCMC(#[from] MCMCError),
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, PipeikuError>;

#[derive(Debug, Clone)]
pub struct TemplateMatchResult {
    pub snr_series: Array1<f64>,
    pub times: Array1<f64>,
    pub peak_snr: f64,
    pub peak_time: f64,
    pub template_params: BinaryParameters,
    pub detection: DetectionResult,
}

pub struct MatchedFilterPipeline {
    generator: CBCWaveformGenerator,
    sample_rate: f64,
    duration: f64,
    psd: Option<PowerSpectrum>,
}

impl MatchedFilterPipeline {
    pub fn new(
        sample_rate: f64,
        f_low: f64,
        f_high: Option<f64>,
        pn_order: u32,
        duration: f64,
    ) -> Result<Self> {
        let generator = CBCWaveformGenerator::new(sample_rate, f_low, f_high, pn_order)?;
        Ok(Self {
            generator,
            sample_rate,
            duration,
            psd: None,
        })
    }

    pub fn set_psd(&mut self, psd: PowerSpectrum) {
        self.psd = Some(psd);
    }

    pub fn estimate_psd(
        &mut self,
        data: &[f64],
        segment_size: usize,
        overlap: f64,
    ) -> Result<&PowerSpectrum> {
        let psd = compute_psd(data, self.sample_rate, segment_size, overlap)?;
        self.psd = Some(psd);
        Ok(self.psd.as_ref().unwrap())
    }

    pub fn generate_template(&self, params: &BinaryParameters) -> Result<Waveform> {
        let waveform = self.generator.generate(params, self.duration)?;
        Ok(waveform)
    }

    pub fn match_filter(
        &self,
        template: &Waveform,
        data: &[f64],
        polarization: f64,
        snr_threshold: f64,
    ) -> Result<TemplateMatchResult> {
        let psd = self.psd.as_ref().ok_or_else(|| {
            PipeikuError::Statistics(StatisticsError::InvalidParameter(
                "PSD not set. Call set_psd() or estimate_psd() first.".to_string(),
            ))
        })?;

        let mf = MatchedFilter::new(template, data.len(), psd.clone(), polarization)?;
        let snr = mf.compute_snr(data)?;

        let n_result = data.len() + template.len() - 1;
        let times: Array1<f64> = Array1::from_iter(
            (0..n_result).map(|i| i as f64 / self.sample_rate)
        );

        let snr_result = snr_time_series(&snr, &times)?;
        let detection = detection_statistic(&snr, snr_threshold, self.sample_rate)?;

        Ok(TemplateMatchResult {
            snr_series: snr_result.snr,
            times: snr_result.times,
            peak_snr: snr_result.peak_snr,
            peak_time: snr_result.peak_time,
            template_params: template.params,
            detection,
        })
    }

    pub fn batch_match_filter(
        &self,
        templates: &[Waveform],
        data: &[f64],
        mass_grid: &Array2<f64>,
        polarization: f64,
        snr_threshold: f64,
        min_peak_distance: usize,
    ) -> Result<(Array2<f64>, Vec<EventCandidate>)> {
        let psd = self.psd.as_ref().ok_or_else(|| {
            PipeikuError::Statistics(StatisticsError::InvalidParameter(
                "PSD not set. Call set_psd() or estimate_psd() first.".to_string(),
            ))
        })?;

        let snr_matrix = batch_match_filter(templates, data, psd, polarization)?;

        let n_result = data.len() + templates[0].len() - 1;
        let times: Array1<f64> = Array1::from_iter(
            (0..n_result).map(|i| i as f64 / self.sample_rate)
        );

        let candidates = trigger_events(
            &snr_matrix,
            mass_grid,
            &times,
            snr_threshold,
            min_peak_distance,
        )?;

        Ok((snr_matrix, candidates))
    }
}

pub fn create_standard_psd(
    sample_rate: f64,
    fft_size: usize,
    asd_amplitude: f64,
    f_low: f64,
) -> PowerSpectrum {
    let df = sample_rate / fft_size as f64;
    let mut frequencies = Array1::zeros(fft_size / 2 + 1);
    let mut power = Array1::zeros(fft_size / 2 + 1);

    for i in 0..frequencies.len() {
        let f = i as f64 * df;
        frequencies[i] = f;

        if f < f_low {
            power[i] = (asd_amplitude * (f_low / f).powf(4.0)).powi(2);
        } else {
            power[i] = asd_amplitude.powi(2) * (1.0 + (f / f_low).powi(4));
        }
    }

    PowerSpectrum::new(frequencies, power, sample_rate)
}

pub fn simulate_data(
    params: &BinaryParameters,
    sample_rate: f64,
    duration: f64,
    f_low: f64,
    noise_std: f64,
    seed: Option<u64>,
) -> Result<(Array1<f64>, Waveform)> {
    let generator = CBCWaveformGenerator::new(sample_rate, f_low, None, 3)?;
    let waveform = generator.generate(params, duration)?;

    let n_samples = (duration * sample_rate) as usize;
    let noise = generate_gaussian_noise(n_samples, 0.0, noise_std, seed)?;

    let hp_real: Array1<f64> = waveform.hp.iter().map(|x| x.re).collect();

    let signal_scale = 1.0;
    let data = noise + hp_real * signal_scale;

    Ok((data, waveform))
}

pub fn save_snr_timeseries(
    times: &Array1<f64>,
    snr: &Array1<f64>,
    path: &str,
) -> Result<()> {
    let mut wtr = csv::Writer::from_path(path)?;
    wtr.write_record(["time", "snr"])?;

    for i in 0..times.len() {
        wtr.write_record([
            format!("{:.9e}", times[i]),
            format!("{:.9e}", snr[i]),
        ])?;
    }

    wtr.flush()?;
    Ok(())
}

pub fn load_snr_timeseries(path: &str) -> Result<(Array1<f64>, Array1<f64>)> {
    let mut rdr = csv::Reader::from_path(path)?;
    let mut times = Vec::new();
    let mut snr = Vec::new();

    for result in rdr.records().skip(1) {
        let record = result?;
        if let (Ok(t), Ok(s)) = (
            record[0].parse::<f64>(),
            record[1].parse::<f64>(),
        ) {
            times.push(t);
            snr.push(s);
        }
    }

    Ok((Array1::from(times), Array1::from(snr)))
}

pub fn save_waveform(waveform: &Waveform, path: &str) -> Result<()> {
    let json = serde_json::to_string_pretty(waveform)?;
    std::fs::write(path, json)?;
    Ok(())
}

pub fn load_waveform(path: &str) -> Result<Waveform> {
    let content = std::fs::read_to_string(path)?;
    let waveform: Waveform = serde_json::from_str(&content)?;
    Ok(waveform)
}

#[cfg(test)]
mod tests {
    use super::*;
    use float_cmp::approx_eq;

    #[test]
    fn test_mean_variance() {
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        assert!(approx_eq!(f64, mean(&data).unwrap(), 3.0, epsilon = 1e-10));
        assert!(approx_eq!(f64, variance(&data).unwrap(), 2.0, epsilon = 1e-10));
    }

    #[test]
    fn test_binary_parameters() {
        let params = BinaryParameters::new(
            10.0, 10.0, 100.0, std::f64::consts::PI / 2.0,
            1.0, 0.0, 0.0, 0.0,
        ).unwrap();

        let mc = params.chirp_mass();
        assert!(mc > 0.0);
        assert!(approx_eq!(f64, params.total_mass(), 20.0, epsilon = 1e-10));
        assert!(approx_eq!(f64, params.symmetric_mass_ratio(), 0.25, epsilon = 1e-10));
    }

    #[test]
    fn test_hann_window() {
        let w = hann_window(5);
        assert_eq!(w.len(), 5);
        assert!(approx_eq!(f64, w[0], 0.0, epsilon = 1e-10));
        assert!(approx_eq!(f64, w[2], 1.0, epsilon = 1e-10));
        assert!(approx_eq!(f64, w[4], 0.0, epsilon = 1e-10));
    }

    #[test]
    fn test_next_power_of_two() {
        assert_eq!(next_power_of_two(1), 1);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(100), 128);
        assert_eq!(next_power_of_two(1024), 1024);
    }
}
