use num_complex::Complex64;
use ndarray::{Array1, Array2, s};
use rustfft::{FftPlanner, num_traits::Zero};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use crate::waveform::Waveform;

#[derive(Debug, Error)]
pub enum FftError {
    #[error("Size mismatch: {0}")]
    SizeMismatch(String),
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("FFT operation failed: {0}")]
    FftFailed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PowerSpectrum {
    pub frequencies: Array1<f64>,
    pub power: Array1<f64>,
    pub sample_rate: f64,
}

impl PowerSpectrum {
    pub fn new(frequencies: Array1<f64>, power: Array1<f64>, sample_rate: f64) -> Self {
        Self {
            frequencies,
            power,
            sample_rate,
        }
    }

    pub fn interpolate(&self, f: f64) -> f64 {
        if f <= self.frequencies[0] {
            return self.power[0];
        }
        if f >= self.frequencies[self.frequencies.len() - 1] {
            return self.power[self.power.len() - 1];
        }

        let idx = self.frequencies
            .iter()
            .position(|&freq| freq > f)
            .unwrap_or(self.frequencies.len());

        if idx == 0 {
            return self.power[0];
        }

        let f1 = self.frequencies[idx - 1];
        let f2 = self.frequencies[idx];
        let p1 = self.power[idx - 1];
        let p2 = self.power[idx];

        let t = (f - f1) / (f2 - f1);
        p1 * (1.0 - t) + p2 * t
    }
}

pub struct FftEngine {
    planner: FftPlanner<f64>,
    forward_fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    inverse_fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    size: usize,
}

impl FftEngine {
    pub fn new(size: usize) -> Result<Self, FftError> {
        if size == 0 {
            return Err(FftError::InvalidParameter(
                "FFT size must be positive".to_string(),
            ));
        }
        if !size.is_power_of_two() {
            return Err(FftError::InvalidParameter(
                "FFT size must be a power of two".to_string(),
            ));
        }

        let mut planner = FftPlanner::<f64>::new();
        let forward_fft = planner.plan_fft_forward(size);
        let inverse_fft = planner.plan_fft_inverse(size);

        Ok(Self {
            planner,
            forward_fft,
            inverse_fft,
            size,
        })
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn forward(&self, data: &mut [Complex64]) -> Result<(), FftError> {
        if data.len() != self.size {
            return Err(FftError::SizeMismatch(format!(
                "Expected size {}, got {}",
                self.size,
                data.len()
            )));
        }
        self.forward_fft.process(data);
        Ok(())
    }

    pub fn inverse(&self, data: &mut [Complex64]) -> Result<(), FftError> {
        if data.len() != self.size {
            return Err(FftError::SizeMismatch(format!(
                "Expected size {}, got {}",
                self.size,
                data.len()
            )));
        }
        self.inverse_fft.process(data);
        let norm = 1.0 / self.size as f64;
        for x in data.iter_mut() {
            *x *= norm;
        }
        Ok(())
    }

    pub fn rfft(&self, data: &[f64]) -> Result<Array1<Complex64>, FftError> {
        if data.len() > self.size {
            return Err(FftError::SizeMismatch(format!(
                "Data length {} exceeds FFT size {}",
                data.len(),
                self.size
            )));
        }

        let mut complex_data: Vec<Complex64> = data
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .chain(std::iter::repeat(Complex64::zero()).take(self.size - data.len()))
            .collect();

        self.forward(&mut complex_data)?;
        Ok(Array1::from(complex_data))
    }

    pub fn irfft(&self, data: &[Complex64]) -> Result<Array1<f64>, FftError> {
        if data.len() != self.size {
            return Err(FftError::SizeMismatch(format!(
                "Expected size {}, got {}",
                self.size,
                data.len()
            )));
        }

        let mut complex_data = data.to_vec();
        self.inverse(&mut complex_data)?;
        Ok(Array1::from_iter(complex_data.iter().map(|x| x.re)))
    }
}

pub fn next_power_of_two(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    let mut p = 1;
    while p < n {
        p <<= 1;
    }
    p
}

pub fn cross_correlation(
    data: &[f64],
    template: &[f64],
    engine: &FftEngine,
) -> Result<Array1<f64>, FftError> {
    let n_data = data.len();
    let n_template = template.len();
    let n_result = n_data + n_template - 1;

    if n_result > engine.size() {
        return Err(FftError::SizeMismatch(format!(
            "Required FFT size {} exceeds engine size {}",
            n_result,
            engine.size()
        )));
    }

    let mut data_fft: Vec<Complex64> = data
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .chain(std::iter::repeat(Complex64::zero()).take(engine.size() - n_data))
        .collect();

    let mut template_fft: Vec<Complex64> = template
        .iter()
        .map(|&x| Complex64::new(x, 0.0))
        .chain(std::iter::repeat(Complex64::zero()).take(engine.size() - n_template))
        .collect();

    engine.forward(&mut data_fft)?;
    engine.forward(&mut template_fft)?;

    let mut product: Vec<Complex64> = data_fft
        .iter()
        .zip(template_fft.iter())
        .map(|(d, t)| d * t.conj())
        .collect();

    engine.inverse(&mut product)?;

    Ok(Array1::from_iter(
        product.iter().take(n_result).map(|x| x.re),
    ))
}

pub fn convolve(
    data: &[f64],
    kernel: &[f64],
    engine: &FftEngine,
) -> Result<Array1<f64>, FftError> {
    let kernel_reversed: Vec<f64> = kernel.iter().rev().cloned().collect();
    cross_correlation(data, &kernel_reversed, engine)
}

pub struct MatchedFilter {
    template_fft: Array1<Complex64>,
    template_norm: f64,
    psd: PowerSpectrum,
    engine: FftEngine,
    n_data: usize,
    n_template: usize,
}

impl MatchedFilter {
    pub fn new(
        template: &Waveform,
        data_length: usize,
        psd: PowerSpectrum,
        polarization: f64,
    ) -> Result<Self, FftError> {
        let n_template = template.len();
        let n_result = data_length + n_template - 1;
        let fft_size = next_power_of_two(n_result);

        if fft_size < n_result {
            return Err(FftError::InvalidParameter(
                "FFT size calculation failed".to_string(),
            ));
        }

        let engine = FftEngine::new(fft_size)?;

        let template_strain = template.strain(polarization);
        let template_real: Vec<f64> = template_strain.iter().map(|x| x.re).collect();

        let mut template_fft: Vec<Complex64> = template_real
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .chain(std::iter::repeat(Complex64::zero()).take(fft_size - n_template))
            .collect();

        engine.forward(&mut template_fft)?;
        let template_fft = Array1::from(template_fft);

        let df = psd.sample_rate / fft_size as f64;
        let mut norm = 0.0;
        for i in 0..fft_size / 2 + 1 {
            let f = i as f64 * df;
            let psd_val = psd.interpolate(f);
            if psd_val > 0.0 {
                norm += (template_fft[i].norm_sqr()) / psd_val;
            }
        }
        let template_norm = (2.0 * df * norm).sqrt();

        Ok(Self {
            template_fft,
            template_norm,
            psd,
            engine,
            n_data: data_length,
            n_template,
        })
    }

    pub fn compute_snr(&self, data: &[f64]) -> Result<Array1<f64>, FftError> {
        if data.len() != self.n_data {
            return Err(FftError::SizeMismatch(format!(
                "Expected data length {}, got {}",
                self.n_data,
                data.len()
            )));
        }

        let fft_size = self.engine.size();
        let df = self.psd.sample_rate / fft_size as f64;

        let mut data_fft: Vec<Complex64> = data
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .chain(std::iter::repeat(Complex64::zero()).take(fft_size - self.n_data))
            .collect();

        self.engine.forward(&mut data_fft)?;

        let mut product: Vec<Complex64> = data_fft
            .iter()
            .zip(self.template_fft.iter())
            .enumerate()
            .map(|(i, (d, t))| {
                let f = i as f64 * df;
                let psd_val = self.psd.interpolate(f);
                if psd_val > 0.0 {
                    d * t.conj() / psd_val
                } else {
                    Complex64::zero()
                }
            })
            .collect();

        self.engine.inverse(&mut product)?;

        let n_result = self.n_data + self.n_template - 1;
        let snr: Array1<f64> = product
            .iter()
            .take(n_result)
            .map(|x| x.re / self.template_norm)
            .collect();

        Ok(snr)
    }

    pub fn compute_complex_snr(&self, data: &[f64]) -> Result<Array1<Complex64>, FftError> {
        if data.len() != self.n_data {
            return Err(FftError::SizeMismatch(format!(
                "Expected data length {}, got {}",
                self.n_data,
                data.len()
            )));
        }

        let fft_size = self.engine.size();
        let df = self.psd.sample_rate / fft_size as f64;

        let mut data_fft: Vec<Complex64> = data
            .iter()
            .map(|&x| Complex64::new(x, 0.0))
            .chain(std::iter::repeat(Complex64::zero()).take(fft_size - self.n_data))
            .collect();

        self.engine.forward(&mut data_fft)?;

        let mut product: Vec<Complex64> = data_fft
            .iter()
            .zip(self.template_fft.iter())
            .enumerate()
            .map(|(i, (d, t))| {
                let f = i as f64 * df;
                let psd_val = self.psd.interpolate(f);
                if psd_val > 0.0 {
                    d * t.conj() / psd_val
                } else {
                    Complex64::zero()
                }
            })
            .collect();

        self.engine.inverse(&mut product)?;

        let n_result = self.n_data + self.n_template - 1;
        let snr: Array1<Complex64> = product
            .iter()
            .take(n_result)
            .map(|x| *x / self.template_norm)
            .collect();

        Ok(snr)
    }

    pub fn template_norm(&self) -> f64 {
        self.template_norm
    }
}

pub fn compute_psd(
    data: &[f64],
    sample_rate: f64,
    segment_size: usize,
    overlap: f64,
) -> Result<PowerSpectrum, FftError> {
    if segment_size == 0 {
        return Err(FftError::InvalidParameter(
            "Segment size must be positive".to_string(),
        ));
    }
    if !(0.0..1.0).contains(&overlap) {
        return Err(FftError::InvalidParameter(
            "Overlap must be in [0, 1)".to_string(),
        ));
    }
    if !segment_size.is_power_of_two() {
        return Err(FftError::InvalidParameter(
            "Segment size must be a power of two".to_string(),
        ));
    }

    let hop_size = (segment_size as f64 * (1.0 - overlap)) as usize;
    if hop_size == 0 {
        return Err(FftError::InvalidParameter(
            "Hop size must be positive".to_string(),
        ));
    }

    let engine = FftEngine::new(segment_size)?;
    let window = hann_window(segment_size);
    let window_norm: f64 = window.iter().map(|w| w * w).sum::<f64>() * segment_size as f64;

    let mut segments = Vec::new();
    let mut start = 0;
    while start + segment_size <= data.len() {
        let segment: Vec<f64> = data[start..start + segment_size]
            .iter()
            .zip(window.iter())
            .map(|(d, w)| d * w)
            .collect();

        let fft = engine.rfft(&segment)?;
        let power: Array1<f64> = fft.iter().map(|x| x.norm_sqr()).collect();
        segments.push(power);
        start += hop_size;
    }

    if segments.is_empty() {
        return Err(FftError::FftFailed(
            "No valid segments for PSD estimation".to_string(),
        ));
    }

    let n_segments = segments.len();
    let n_freqs = segments[0].len();
    let mut avg_power = Array1::zeros(n_freqs);

    for seg in &segments {
        avg_power += seg;
    }
    avg_power /= n_segments as f64;

    let df = sample_rate / segment_size as f64;
    let frequencies: Array1<f64> =
        Array1::from_iter((0..n_freqs).map(|i| i as f64 * df));

    avg_power *= 2.0 / window_norm;

    Ok(PowerSpectrum::new(frequencies, avg_power, sample_rate))
}

pub fn hann_window(size: usize) -> Vec<f64> {
    (0..size)
        .map(|i| {
            0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / (size - 1).max(1) as f64).cos())
        })
        .collect()
}

pub fn generate_colored_noise(
    n_samples: usize,
    psd: &PowerSpectrum,
    seed: Option<u64>,
) -> Result<Array1<f64>, FftError> {
    use rand::SeedableRng;
    use rand_distr::{Normal, Distribution};

    let fft_size = next_power_of_two(n_samples * 2);
    let engine = FftEngine::new(fft_size)?;

    let mut rng = match seed {
        Some(s) => rand::rngs::StdRng::seed_from_u64(s),
        None => rand::rngs::StdRng::from_entropy(),
    };

    let normal = Normal::new(0.0, 1.0).unwrap();
    let df = psd.sample_rate / fft_size as f64;

    let mut noise_fft: Vec<Complex64> = (0..fft_size)
        .map(|i| {
            let f = i as f64 * df;
            let psd_val = psd.interpolate(f);
            let amplitude = (psd_val * fft_size as f64 / 2.0).sqrt();
            let re: f64 = normal.sample(&mut rng);
            let im: f64 = normal.sample(&mut rng);
            Complex64::new(re * amplitude, im * amplitude)
        })
        .collect();

    noise_fft[0] = Complex64::new(noise_fft[0].re * std::f64::consts::SQRT_2, 0.0);
    noise_fft[fft_size / 2] = Complex64::new(noise_fft[fft_size / 2].re * std::f64::consts::SQRT_2, 0.0);

    let noise = engine.irfft(&noise_fft)?;
    Ok(noise.slice(s![..n_samples]).to_owned())
}

pub fn batch_match_filter(
    templates: &[Waveform],
    data: &[f64],
    psd: &PowerSpectrum,
    polarization: f64,
) -> Result<Array2<f64>, FftError> {
    let n_templates = templates.len();
    if n_templates == 0 {
        return Err(FftError::InvalidParameter(
            "No templates provided".to_string(),
        ));
    }

    let n_result = data.len() + templates[0].len() - 1;
    let mut snr_matrix = Array2::zeros((n_templates, n_result));

    for (i, template) in templates.iter().enumerate() {
        let mf = MatchedFilter::new(template, data.len(), psd.clone(), polarization)?;
        let snr = mf.compute_snr(data)?;
        snr_matrix.row_mut(i).assign(&snr);
    }

    Ok(snr_matrix)
}
