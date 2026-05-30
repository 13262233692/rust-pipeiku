use num_complex::Complex64;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const M_SUN: f64 = 1.989e30;
const G: f64 = 6.67430e-11;
const C: f64 = 299792458.0;
const MPC: f64 = 3.086e22;
const MASS_MAX: f64 = 100000.0;
const F_MIN: f64 = 1.0e-10;
const F_MAX: f64 = 1.0e6;
const MAX_FREQ_STEPS: usize = 1_000_000;

#[derive(Debug, Error)]
pub enum WaveformError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("Waveform generation failed: {0}")]
    GenerationFailed(String),
    #[error("Physical inconsistency: {0}")]
    PhysicalInconsistency(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BinaryParameters {
    pub m1: f64,
    pub m2: f64,
    pub distance: f64,
    pub inclination: f64,
    pub coalescence_time: f64,
    pub coalescence_phase: f64,
    pub spin1z: f64,
    pub spin2z: f64,
}

impl BinaryParameters {
    pub fn new(
        m1: f64,
        m2: f64,
        distance: f64,
        inclination: f64,
        coalescence_time: f64,
        coalescence_phase: f64,
        spin1z: f64,
        spin2z: f64,
    ) -> Result<Self, WaveformError> {
        if m1 <= 0.0 || m2 <= 0.0 {
            return Err(WaveformError::InvalidParameter(
                "Masses must be positive".to_string(),
            ));
        }
        if m1 > MASS_MAX || m2 > MASS_MAX {
            return Err(WaveformError::InvalidParameter(
                format!("Masses exceed maximum allowed value of {} Msun", MASS_MAX)
            ));
        }
        if distance <= 0.0 {
            return Err(WaveformError::InvalidParameter(
                "Distance must be positive".to_string(),
            ));
        }
        if !(0.0..=std::f64::consts::PI).contains(&inclination) {
            return Err(WaveformError::InvalidParameter(
                "Inclination must be in [0, π]".to_string(),
            ));
        }
        Ok(Self {
            m1,
            m2,
            distance,
            inclination,
            coalescence_time,
            coalescence_phase,
            spin1z,
            spin2z,
        })
    }

    pub fn chirp_mass(&self) -> f64 {
        let mtot = self.m1 + self.m2;
        let eta = (self.m1 * self.m2) / (mtot * mtot);
        mtot * eta.powf(3.0 / 5.0)
    }

    pub fn total_mass(&self) -> f64 {
        self.m1 + self.m2
    }

    pub fn symmetric_mass_ratio(&self) -> f64 {
        let mtot = self.m1 + self.m2;
        (self.m1 * self.m2) / (mtot * mtot)
    }

    pub fn f_isco(&self) -> f64 {
        let mtot_si = self.total_mass() * M_SUN;
        let sqrt_6: f64 = 6.0_f64.sqrt();
        C.powi(3) / (6.0 * sqrt_6 * G * mtot_si)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Waveform {
    pub hp: Array1<Complex64>,
    pub hc: Array1<Complex64>,
    pub times: Array1<f64>,
    pub params: BinaryParameters,
    pub sample_rate: f64,
}

impl Waveform {
    pub fn new(
        hp: Array1<Complex64>,
        hc: Array1<Complex64>,
        times: Array1<f64>,
        params: BinaryParameters,
        sample_rate: f64,
    ) -> Self {
        Self {
            hp,
            hc,
            times,
            params,
            sample_rate,
        }
    }

    pub fn strain(&self, polarization: f64) -> Array1<Complex64> {
        let cos_pol = polarization.cos();
        let sin_pol = polarization.sin();
        &self.hp * cos_pol + &self.hc * sin_pol
    }

    pub fn len(&self) -> usize {
        self.hp.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hp.is_empty()
    }
}

pub struct CBCWaveformGenerator {
    sample_rate: f64,
    f_low: f64,
    f_high: Option<f64>,
    order: u32,
}

impl CBCWaveformGenerator {
    pub fn new(sample_rate: f64, f_low: f64, f_high: Option<f64>, order: u32) -> Result<Self, WaveformError> {
        if sample_rate <= 0.0 {
            return Err(WaveformError::InvalidParameter(
                "Sample rate must be positive".to_string(),
            ));
        }
        if f_low <= 0.0 || f_low >= sample_rate / 2.0 {
            return Err(WaveformError::InvalidParameter(
                "Lower frequency cutoff must be in (0, Nyquist)".to_string(),
            ));
        }
        if f_low < F_MIN {
            return Err(WaveformError::InvalidParameter(
                format!("f_low {} is below minimum allowed {}", f_low, F_MIN)
            ));
        }
        if let Some(fh) = f_high {
            if fh > F_MAX {
                return Err(WaveformError::InvalidParameter(
                    format!("f_high {} is above maximum allowed {}", fh, F_MAX)
                ));
            }
            if fh <= f_low {
                return Err(WaveformError::InvalidParameter(
                    "f_high must be greater than f_low".to_string()
                ));
            }
        }
        Ok(Self {
            sample_rate,
            f_low,
            f_high,
            order,
        })
    }

    pub fn generate(&self, params: &BinaryParameters, duration: f64) -> Result<Waveform, WaveformError> {
        if duration <= 0.0 {
            return Err(WaveformError::InvalidParameter(
                "Duration must be positive".to_string(),
            ));
        }

        let f_isco = params.f_isco();
        let f_high = self.f_high.unwrap_or(f_isco);
        let f_high = f_high.min(self.sample_rate / 2.0);

        if self.f_low > f_high {
            return Err(WaveformError::PhysicalInconsistency(
                format!(
                    "Lower frequency cutoff ({} Hz) exceeds ISCO/high frequency ({} Hz). \
                    For large mass systems, use a lower f_low or smaller mass values.",
                    self.f_low, f_high
                )
            ));
        }

        let n_samples = (duration * self.sample_rate) as usize;
        let dt = 1.0 / self.sample_rate;
        let times: Array1<f64> = Array1::from_iter(
            (0..n_samples).map(|i| (i as f64) * dt - duration + params.coalescence_time)
        );

        let mc = params.chirp_mass();
        let eta = params.symmetric_mass_ratio();

        let mc_si = mc * M_SUN;
        let distance_si = params.distance * MPC;

        let amp0 = (4.0 / distance_si) * (G * mc_si / C.powi(2)).powf(5.0 / 4.0)
            * (5.0 * std::f64::consts::PI / 24.0).powf(3.0 / 4.0);

        let cos_i = params.inclination.cos();
        let hp_amp = amp0 * (1.0 + cos_i * cos_i);
        let hc_amp = -2.0 * amp0 * cos_i;

        let mut hp = Array1::zeros(n_samples);
        let mut hc = Array1::zeros(n_samples);

        let t_ref = params.coalescence_time;

        let freq_coeff = (std::f64::consts::PI * mc_si * G / C.powi(3)).powf(-5.0 / 8.0);
        let tau_min = 5.0 / (256.0 * (f_high / freq_coeff).powf(8.0 / 3.0));

        for i in 0..n_samples {
            let t = times[i];
            let tau = t_ref - t;

            if tau <= tau_min {
                hp[i] = Complex64::new(0.0, 0.0);
                hc[i] = Complex64::new(0.0, 0.0);
                continue;
            }

            let freq = (5.0 / (256.0 * tau)).powf(3.0 / 8.0) * freq_coeff;

            if freq < self.f_low || freq > f_high || freq.is_nan() || freq.is_infinite() {
                hp[i] = Complex64::new(0.0, 0.0);
                hc[i] = Complex64::new(0.0, 0.0);
                continue;
            }

            let phase = params.coalescence_phase
                + 2.0 * std::f64::consts::PI * self.phase_integral(freq, mc, eta, self.order);

            let amp_scale = freq.powf(2.0 / 3.0);

            hp[i] = Complex64::new(
                hp_amp * amp_scale * phase.cos(),
                hp_amp * amp_scale * phase.sin(),
            );
            hc[i] = Complex64::new(
                hc_amp * amp_scale * phase.sin(),
                -hc_amp * amp_scale * phase.cos(),
            );
        }

        self.apply_taper(&mut hp, 0.05);
        self.apply_taper(&mut hc, 0.05);

        Ok(Waveform::new(hp, hc, times, *params, self.sample_rate))
    }

    pub fn generate_with_ode(&self, params: &BinaryParameters, duration: f64) -> Result<Waveform, WaveformError> {
        if duration <= 0.0 {
            return Err(WaveformError::InvalidParameter(
                "Duration must be positive".to_string(),
            ));
        }

        let f_isco = params.f_isco();
        let f_high = self.f_high.unwrap_or(f_isco);
        let f_high = f_high.min(self.sample_rate / 2.0);

        if self.f_low > f_high {
            return Err(WaveformError::PhysicalInconsistency(
                format!(
                    "Lower frequency cutoff ({} Hz) exceeds ISCO/high frequency ({} Hz). \
                    For large mass systems, use a lower f_low or smaller mass values.",
                    self.f_low, f_high
                )
            ));
        }

        let (freq_series, time_series) = self.evolve_frequency_ode(
            params,
            self.f_low,
            f_high,
            duration,
        )?;

        let n_samples = (duration * self.sample_rate) as usize;
        let dt = 1.0 / self.sample_rate;
        let times: Array1<f64> = Array1::from_iter(
            (0..n_samples).map(|i| (i as f64) * dt - duration + params.coalescence_time)
        );

        let mc = params.chirp_mass();
        let eta = params.symmetric_mass_ratio();

        let mc_si = mc * M_SUN;
        let distance_si = params.distance * MPC;

        let amp0 = (4.0 / distance_si) * (G * mc_si / C.powi(2)).powf(5.0 / 4.0)
            * (5.0 * std::f64::consts::PI / 24.0).powf(3.0 / 4.0);

        let cos_i = params.inclination.cos();
        let hp_amp = amp0 * (1.0 + cos_i * cos_i);
        let hc_amp = -2.0 * amp0 * cos_i;

        let mut hp = Array1::zeros(n_samples);
        let mut hc = Array1::zeros(n_samples);

        let t_ref = params.coalescence_time;

        for i in 0..n_samples {
            let t = times[i];
            let tau = t_ref - t;

            if tau <= 0.0 || t > t_ref {
                hp[i] = Complex64::new(0.0, 0.0);
                hc[i] = Complex64::new(0.0, 0.0);
                continue;
            }

            let freq = self.interpolate_frequency(&time_series, &freq_series, tau);

            if freq < self.f_low || freq > f_high || freq.is_nan() || freq.is_infinite() {
                hp[i] = Complex64::new(0.0, 0.0);
                hc[i] = Complex64::new(0.0, 0.0);
                continue;
            }

            let phase = params.coalescence_phase
                + 2.0 * std::f64::consts::PI * self.phase_integral(freq, mc, eta, self.order);

            let amp_scale = freq.powf(2.0 / 3.0);

            hp[i] = Complex64::new(
                hp_amp * amp_scale * phase.cos(),
                hp_amp * amp_scale * phase.sin(),
            );
            hc[i] = Complex64::new(
                hc_amp * amp_scale * phase.sin(),
                -hc_amp * amp_scale * phase.cos(),
            );
        }

        self.apply_taper(&mut hp, 0.05);
        self.apply_taper(&mut hc, 0.05);

        Ok(Waveform::new(hp, hc, times, *params, self.sample_rate))
    }

    fn evolve_frequency_ode(
        &self,
        params: &BinaryParameters,
        f_start: f64,
        f_end: f64,
        duration: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), WaveformError> {
        let mc = params.chirp_mass();
        let mc_si = mc * M_SUN;
        let eta = params.symmetric_mass_ratio();

        let mut freq = f_start;
        let mut tau = 0.0;

        let mut freq_series = Vec::new();
        let mut time_series = Vec::new();

        freq_series.push(freq);
        time_series.push(tau);

        let mut step = 1.0 / self.sample_rate;
        let mut steps_taken = 0;

        while freq < f_end && tau < duration && steps_taken < MAX_FREQ_STEPS {
            let dfdt = self.df_dt(freq, mc_si, eta);

            if dfdt <= 0.0 || dfdt.is_nan() || dfdt.is_infinite() {
                break;
            }

            let step_candidate = 0.01 * freq / dfdt;
            step = step_candidate.min(step * 2.0).max(1.0e-8);
            step = step.min(duration - tau);

            tau += step;
            freq += dfdt * step;

            if freq > f_end {
                freq = f_end;
            }

            freq_series.push(freq);
            time_series.push(tau);
            steps_taken += 1;
        }

        if steps_taken >= MAX_FREQ_STEPS {
            return Err(WaveformError::GenerationFailed(
                format!(
                    "Frequency evolution exceeded maximum steps ({}). \
                    This may indicate a numerical instability for the given mass parameters.",
                    MAX_FREQ_STEPS
                )
            ));
        }

        time_series.reverse();
        freq_series.reverse();

        Ok((freq_series, time_series))
    }

    fn df_dt(&self, f: f64, mc_si: f64, eta: f64) -> f64 {
        let pi = std::f64::consts::PI;
        let v = (pi * f * mc_si * G / C.powi(3)).powf(1.0 / 3.0);

        let mut prefactor = (96.0 / 5.0) * pi.powf(8.0 / 3.0) * (G * mc_si / C.powi(3)).powf(5.0 / 3.0);
        prefactor *= eta;
        prefactor *= f.powf(11.0 / 3.0);

        let mut correction = 1.0;
        if self.order >= 1 {
            correction += -(743.0 / 336.0 + 11.0 * eta / 4.0) * v.powi(2);
        }
        if self.order >= 2 {
            correction += 4.0 * pi * v.powi(3);
        }
        if self.order >= 3 {
            correction += (34103.0 / 18144.0 + 13661.0 * eta / 2016.0 + 59.0 * eta * eta / 18.0) * v.powi(4);
        }

        prefactor * correction
    }

    fn interpolate_frequency(&self, times: &[f64], freqs: &[f64], tau: f64) -> f64 {
        if times.is_empty() {
            return 0.0;
        }
        if tau <= times[0] {
            return freqs[0];
        }
        if tau >= times[times.len() - 1] {
            return freqs[freqs.len() - 1];
        }

        let idx = times
            .iter()
            .position(|&t| t > tau)
            .unwrap_or(times.len());

        if idx == 0 {
            return freqs[0];
        }

        let t1 = times[idx - 1];
        let t2 = times[idx];
        let f1 = freqs[idx - 1];
        let f2 = freqs[idx];

        let dt = t2 - t1;
        if dt.abs() < 1e-15 {
            return f1;
        }

        let alpha = (tau - t1) / dt;
        f1 * (1.0 - alpha) + f2 * alpha
    }

    fn phase_integral(&self, f: f64, mc: f64, eta: f64, order: u32) -> f64 {
        let mc_si = mc * M_SUN;
        let v = (std::f64::consts::PI * f * mc_si * G / C.powi(3)).powf(1.0 / 3.0);

        let mut psi = 1.0;
        if order >= 1 {
            psi += (3715.0 / 756.0 + 55.0 * eta / 9.0) * v.powi(2);
        }
        if order >= 2 {
            psi += -16.0 * std::f64::consts::PI * v.powi(3);
        }
        if order >= 3 {
            psi += (15293365.0 / 508032.0 + 27145.0 * eta / 504.0 + 3085.0 * eta * eta / 72.0) * v.powi(4);
        }
        if order >= 4 {
            psi += (38645.0 * std::f64::consts::PI / 756.0 - 65.0 * std::f64::consts::PI * eta / 9.0)
                * v.powi(5)
                * (1.0 + 3.0 * (4.0 * eta - 1.0).ln() / 5.0);
        }

        let v0 = (std::f64::consts::PI * self.f_low * mc_si * G / C.powi(3)).powf(1.0 / 3.0);
        let psi0 = 1.0
            + (3715.0 / 756.0 + 55.0 * eta / 9.0) * v0.powi(2)
            + -16.0 * std::f64::consts::PI * v0.powi(3);

        (3.0 / (128.0 * eta)) * (v.powi(-5) * psi - v0.powi(-5) * psi0)
    }

    fn apply_taper(&self, data: &mut Array1<Complex64>, taper_frac: f64) {
        let n = data.len();
        let n_taper = (n as f64 * taper_frac) as usize;

        for i in 0..n_taper {
            let window = 0.5 * (1.0 - (std::f64::consts::PI * i as f64 / n_taper as f64).cos());
            data[i] *= window;
            data[n - 1 - i] *= window;
        }
    }
}

pub fn generate_template_bank(
    params_list: &[BinaryParameters],
    generator: &CBCWaveformGenerator,
    duration: f64,
) -> Result<Vec<Waveform>, WaveformError> {
    params_list
        .iter()
        .map(|params| generator.generate(params, duration))
        .collect()
}

pub fn generate_mass_aligned_templates(
    m1_min: f64,
    m1_max: f64,
    m2_min: f64,
    m2_max: f64,
    n_m1: usize,
    n_m2: usize,
    distance: f64,
    sample_rate: f64,
    f_low: f64,
    duration: f64,
) -> Result<(Vec<Waveform>, Array2<f64>), WaveformError> {
    let generator = CBCWaveformGenerator::new(sample_rate, f_low, None, 3)?;

    let m1s: Vec<f64> = (0..n_m1)
        .map(|i| m1_min + (m1_max - m1_min) * i as f64 / (n_m1 - 1).max(1) as f64)
        .collect();
    let m2s: Vec<f64> = (0..n_m2)
        .map(|i| m2_min + (m2_max - m2_min) * i as f64 / (n_m2 - 1).max(1) as f64)
        .collect();

    let mut templates = Vec::with_capacity(n_m1 * n_m2);
    let mut mass_grid = Array2::zeros((n_m1 * n_m2, 2));

    let mut idx = 0;
    for &m1 in &m1s {
        for &m2 in &m2s {
            let params = BinaryParameters::new(
                m1, m2, distance, std::f64::consts::PI / 2.0,
                duration / 2.0, 0.0, 0.0, 0.0,
            )?;
            let waveform = generator.generate(&params, duration)?;
            mass_grid[[idx, 0]] = m1;
            mass_grid[[idx, 1]] = m2;
            templates.push(waveform);
            idx += 1;
        }
    }

    Ok((templates, mass_grid))
}
