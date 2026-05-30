use num_complex::Complex64;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::waveform::{BinaryParameters, Waveform, WaveformError};

const M_SUN: f64 = 1.989e30;
const G: f64 = 6.67430e-11;
const C: f64 = 299792458.0;
const MPC: f64 = 3.086e22;

#[derive(Debug, Error)]
pub enum PhenomDError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("PhenomD generation failed: {0}")]
    GenerationFailed(String),
}

impl From<PhenomDError> for WaveformError {
    fn from(e: PhenomDError) -> Self {
        WaveformError::GenerationFailed(e.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhenomDParameters {
    pub m1_msun: f64,
    pub m2_msun: f64,
    pub chi1: f64,
    pub chi2: f64,
    pub distance_mpc: f64,
    pub inclination: f64,
    pub coalescence_phase: f64,
}

impl PhenomDParameters {
    pub fn new(
        m1_msun: f64,
        m2_msun: f64,
        chi1: f64,
        chi2: f64,
        distance_mpc: f64,
        inclination: f64,
        coalescence_phase: f64,
    ) -> Result<Self, PhenomDError> {
        if m1_msun <= 0.0 || m2_msun <= 0.0 {
            return Err(PhenomDError::InvalidParameter("Masses must be positive".to_string()));
        }
        if chi1.abs() > 1.0 || chi2.abs() > 1.0 {
            return Err(PhenomDError::InvalidParameter("Spins must be in [-1, 1]".to_string()));
        }
        if distance_mpc <= 0.0 {
            return Err(PhenomDError::InvalidParameter("Distance must be positive".to_string()));
        }
        if !(0.0..=std::f64::consts::PI).contains(&inclination) {
            return Err(PhenomDError::InvalidParameter("Inclination must be in [0, π]".to_string()));
        }
        Ok(Self {
            m1_msun,
            m2_msun,
            chi1,
            chi2,
            distance_mpc,
            inclination,
            coalescence_phase,
        })
    }

    pub fn from_binary_params(params: &BinaryParameters) -> Self {
        Self {
            m1_msun: params.m1,
            m2_msun: params.m2,
            chi1: params.spin1z,
            chi2: params.spin2z,
            distance_mpc: params.distance,
            inclination: params.inclination,
            coalescence_phase: params.coalescence_phase,
        }
    }

    pub fn total_mass(&self) -> f64 {
        self.m1_msun + self.m2_msun
    }

    pub fn symmetric_mass_ratio(&self) -> f64 {
        let mtot = self.total_mass();
        (self.m1_msun * self.m2_msun) / (mtot * mtot)
    }

    pub fn chirp_mass(&self) -> f64 {
        let mtot = self.total_mass();
        let eta = self.symmetric_mass_ratio();
        mtot * eta.powf(3.0 / 5.0)
    }

    pub fn eta(&self) -> f64 {
        self.symmetric_mass_ratio()
    }

    pub fn q(&self) -> f64 {
        self.m1_msun.max(self.m2_msun) / self.m1_msun.min(self.m2_msun)
    }

    pub fn chi_eff(&self) -> f64 {
        let m1 = self.m1_msun;
        let m2 = self.m2_msun;
        (m1 * self.chi1 + m2 * self.chi2) / (m1 + m2)
    }
}

pub struct IMRPhenomD {
    sample_rate: f64,
    f_low: f64,
    f_high: Option<f64>,
}

impl IMRPhenomD {
    pub fn new(sample_rate: f64, f_low: f64, f_high: Option<f64>) -> Result<Self, PhenomDError> {
        if sample_rate <= 0.0 {
            return Err(PhenomDError::InvalidParameter("Sample rate must be positive".to_string()));
        }
        if f_low <= 0.0 || f_low >= sample_rate / 2.0 {
            return Err(PhenomDError::InvalidParameter(
                "f_low must be in (0, Nyquist)".to_string(),
            ));
        }
        Ok(Self {
            sample_rate,
            f_low,
            f_high,
        })
    }

    pub fn generate(&self, params: &PhenomDParameters, duration: f64) -> Result<Waveform, PhenomDError> {
        let n_samples = (duration * self.sample_rate) as usize;
        if n_samples == 0 {
            return Err(PhenomDError::InvalidParameter("Duration too short".to_string()));
        }

        let mtot = params.total_mass();
        let eta = params.eta();
        let chi1 = params.chi1;
        let chi2 = params.chi2;
        let mc = params.chirp_mass();

        let mtot_s = mtot * M_SUN * G / (C * C * C);
        let mc_s = mc * M_SUN * G / (C * C * C);

        let f_isco = 1.0 / (6.0_f64.sqrt() * 6.0 * mtot_s * std::f64::consts::PI);
        let f_merge = self.f_merge(eta, mtot_s);
        let f_ring = self.f_ring(eta, mtot_s);
        let f_cut = self.f_cut(eta, mtot_s);

        let f_high = self.f_high.unwrap_or(f_cut).min(self.sample_rate / 2.0);

        if self.f_low > f_high {
            return Err(PhenomDError::InvalidParameter(
                format!("f_low ({:.2} Hz) exceeds f_high ({:.2} Hz)", self.f_low, f_high)
            ));
        }

        let n_fft = crate::fft::next_power_of_two(n_samples * 2);
        let df = self.sample_rate / n_fft as f64;
        let n_freq = n_fft / 2 + 1;

        let mut h_plus_f = vec![Complex64::new(0.0, 0.0); n_freq];
        let mut h_cross_f = vec![Complex64::new(0.0, 0.0); n_freq];

        let amp_norm = self.amplitude_normalization(params);
        let cos_i = params.inclination.cos();
        let f_plus = (1.0 + cos_i * cos_i) / 2.0;
        let f_cross = -cos_i;

        let phi_ref = params.coalescence_phase;

        for i in 0..n_freq {
            let f = i as f64 * df;
            if f < self.f_low || f > f_high || f == 0.0 {
                continue;
            }

            let (amplitude, phase) = self.phenomd_waveform(f, eta, chi1, chi2, mc_s, mtot_s);

            if amplitude.is_nan() || amplitude.is_infinite() || phase.is_nan() || phase.is_infinite() {
                continue;
            }

            let h = amp_norm * amplitude * Complex64::new(0.0, phase + phi_ref).exp();

            h_plus_f[i] = f_plus * h;
            h_cross_f[i] = f_cross * Complex64::new(0.0, -1.0) * h;
        }

        let mut engine = crate::fft::FftEngine::new(n_fft)
            .map_err(|e| PhenomDError::GenerationFailed(e.to_string()))?;

        let mut hp_full = h_plus_f;
        let mut hc_full = h_cross_f;

        engine.inverse(&mut hp_full).map_err(|e| PhenomDError::GenerationFailed(e.to_string()))?;
        engine.inverse(&mut hc_full).map_err(|e| PhenomDError::GenerationFailed(e.to_string()))?;

        let dt = 1.0 / self.sample_rate;
        let t_coal = params.coalescence_phase;

        let hp: Array1<Complex64> = hp_full
            .iter()
            .take(n_samples)
            .enumerate()
            .map(|(i, v)| {
                let t = i as f64 * dt - duration + t_coal;
                if t < -duration / 2.0 {
                    Complex64::new(0.0, 0.0)
                } else {
                    *v
                }
            })
            .collect();

        let hc: Array1<Complex64> = hc_full
            .iter()
            .take(n_samples)
            .enumerate()
            .map(|(i, v)| {
                let t = i as f64 * dt - duration + t_coal;
                if t < -duration / 2.0 {
                    Complex64::new(0.0, 0.0)
                } else {
                    *v
                }
            })
            .collect();

        let times: Array1<f64> = Array1::from_iter(
            (0..n_samples).map(|i| i as f64 * dt - duration + t_coal)
        );

        let bp = BinaryParameters::new(
            params.m1_msun, params.m2_msun, params.distance_mpc,
            params.inclination, duration / 2.0, params.coalescence_phase,
            params.chi1, params.chi2,
        ).map_err(|e| PhenomDError::GenerationFailed(e.to_string()))?;

        Ok(Waveform::new(hp, hc, times, bp, self.sample_rate))
    }

    fn amplitude_normalization(&self, params: &PhenomDParameters) -> f64 {
        let mc_s = params.chirp_mass() * M_SUN * G / (C * C * C);
        let d_l = params.distance_mpc * MPC;
        let m_tot_s = params.total_mass() * M_SUN * G / (C * C * C);

        (2.0 / 3.0_f64.sqrt()) * (mc_s * std::f64::consts::PI).powf(2.0 / 3.0)
            * (C / d_l) * m_tot_s.powf(1.0 / 3.0)
    }

    fn phenomd_waveform(&self, f: f64, eta: f64, chi1: f64, chi2: f64, mc_s: f64, mtot_s: f64) -> (f64, f64) {
        let v = (std::f64::consts::PI * f * mtot_s).powf(1.0 / 3.0);

        let amp_insp = self.amplitude_inspiral(f, v, eta, chi1, chi2, mc_s, mtot_s);
        let amp_mrd = self.amplitude_merger_ringdown(f, eta, chi1, chi2, mtot_s);

        let f_merge = self.f_merge(eta, mtot_s);
        let f_ring = self.f_ring(eta, mtot_s);

        let amp = if f <= f_merge {
            amp_insp * self.inspiral_taper(f, f_merge)
        } else {
            amp_mrd
        };

        let phase_insp = self.phase_inspiral(f, v, eta, chi1, chi2, mc_s);
        let phase_mrd = self.phase_merger_ringdown(f, eta, chi1, chi2, mtot_s);

        let phase = if f <= f_merge {
            phase_insp
        } else {
            phase_insp + (phase_mrd - self.phase_inspiral(f_merge, (std::f64::consts::PI * f_merge * mtot_s).powf(1.0 / 3.0), eta, chi1, chi2, mc_s))
        };

        let complex_h = amp * Complex64::new(phase.cos(), -phase.sin());
        (complex_h.norm(), -complex_h.arg())
    }

    fn amplitude_inspiral(&self, f: f64, v: f64, eta: f64, chi1: f64, chi2: f64, mc_s: f64, mtot_s: f64) -> f64 {
        let sigma = self.sigma_coefficients(eta, chi1, chi2);
        let amp_pn = self.pn_amplitude(v, eta, chi1, chi2);

        let f_hat = f / self.f_merge(eta, mtot_s);
        let correction = (sigma[0] + sigma[1] * f_hat + sigma[2] * f_hat * f_hat + sigma[3] * f_hat.powi(3))
            .max(0.0);

        amp_pn * correction
    }

    fn pn_amplitude(&self, v: f64, eta: f64, chi1: f64, chi2: f64) -> f64 {
        let chi_s = (chi1 + chi2) / 2.0;
        let chi_a = (chi1 - chi2) / 2.0;
        let delta = (1.0 - 4.0 * eta).sqrt();

        let mut amp = v.powf(-7.0 / 6.0);
        amp *= 1.0
            + (55.0 * eta / 9.0 + 5.0 / 63.0) * v * v
            - (8.0 * std::f64::consts::PI * v.powi(3))
            + (eta * (55.0 * delta * chi_a / 9.0 + 5.0 * chi_s / 63.0)) * v.powi(3) * 2.0
            + eta * (5.0 * eta * 5.0 / 9.0 + 55.0 / 63.0) * v.powi(4);
        amp
    }

    fn amplitude_merger_ringdown(&self, f: f64, eta: f64, chi1: f64, chi2: f64, mtot_s: f64) -> f64 {
        let f_ring = self.f_ring(eta, mtot_s);
        let f_damp = self.f_damp(eta, chi1, chi2, mtot_s);

        let gamma_coeff = self.gamma_coefficients(eta, chi1, chi2);
        let amp_peak = (gamma_coeff[0] + gamma_coeff[1] * eta + gamma_coeff[2] * eta * eta)
            .max(0.01);

        let delta_f = f - f_ring;
        let lorentzian = f_damp / (delta_f * delta_f + f_damp * f_damp);

        amp_peak * f_ring * lorentzian / std::f64::consts::PI
    }

    fn phase_inspiral(&self, f: f64, v: f64, eta: f64, chi1: f64, chi2: f64, mc_s: f64) -> f64 {
        let chi_s = (chi1 + chi2) / 2.0;
        let chi_a = (chi1 - chi2) / 2.0;
        let delta = (1.0 - 4.0 * eta).sqrt();

        let phi_0 = 3.0 / (128.0 * eta);
        let v5 = v.powi(-5);

        let mut phi_corr = 1.0;
        phi_corr += (3715.0 / 756.0 + 55.0 * eta / 9.0) * v * v;
        phi_corr += -16.0 * std::f64::consts::PI * v.powi(3);
        phi_corr += (15293365.0 / 508032.0 + 27145.0 * eta / 504.0 + 3085.0 * eta * eta / 72.0) * v.powi(4);
        phi_corr += (38645.0 * std::f64::consts::PI / 756.0 - 65.0 * std::f64::consts::PI * eta / 9.0) * v.powi(5);
        phi_corr += (115832375.0 / 3048192.0 + 3.0 * std::f64::consts::PI * std::f64::consts::PI
            - 44.0 * eta / 3.0
            + 955.0 * eta * eta / 2.0
            + 39.0 * eta * eta * eta / 4.0) * v.powi(6);
        phi_corr += (74045.0 * std::f64::consts::PI / 756.0 - 11340.0 * delta * chi_a / 63.0
            - 11340.0 * chi_s / 63.0 + 11340.0 * eta * chi_s / 63.0) * v.powi(7);

        phi_0 * v5 * phi_corr
    }

    fn phase_merger_ringdown(&self, f: f64, eta: f64, chi1: f64, chi2: f64, mtot_s: f64) -> f64 {
        let f_ring = self.f_ring(eta, mtot_s);
        let f_damp = self.f_damp(eta, chi1, chi2, mtot_s);

        let alpha = self.alpha_coefficients(eta, chi1, chi2);
        let beta = self.beta_coefficients(eta, chi1, chi2);

        let phi_rd = alpha[0] + alpha[1] * eta + alpha[2] * eta * eta;
        let phi_delta = beta[0] + beta[1] * eta + beta[2] * eta * eta;

        let delta_f = f - f_ring;
        phi_rd + phi_delta * (delta_f.atan() / f_damp)
    }

    fn inspiral_taper(&self, f: f64, f_merge: f64) -> f64 {
        if f >= f_merge {
            return 1.0;
        }
        let x = f / f_merge;
        x * x * (3.0 - 2.0 * x)
    }

    fn f_merge(&self, eta: f64, mtot_s: f64) -> f64 {
        let c1 = 0.3 + 4.0 * eta;
        let c2 = 0.6 + 2.0 * eta;
        let v_isco = 1.0 / 6.0_f64.sqrt();
        let v_merge = v_isco * (1.0 + c1 * eta - c2 * eta * eta).max(0.01);
        v_merge.powi(3) / (std::f64::consts::PI * mtot_s)
    }

    fn f_ring(&self, eta: f64, mtot_s: f64) -> f64 {
        let m_final = self.final_mass(eta);
        let chi_final = self.final_spin(eta);

        let f_kerr = 1.0 / (2.0 * std::f64::consts::PI * m_final * mtot_s)
            * (1.0 - chi_final.powf(2.0 / 3.0)).powf(1.5)
            / (2.0 - chi_final.powf(2.0 / 3.0)
                + (2.0 * chi_final.powf(2.0 / 3.0)).sqrt());

        f_kerr / (std::f64::consts::PI * m_final * mtot_s * 2.0)
    }

    fn f_damp(&self, eta: f64, chi1: f64, chi2: f64, mtot_s: f64) -> f64 {
        let chi_final = self.final_spin(eta);
        let m_final = self.final_mass(eta);
        let q_factor = 2.0 * (1.0 - chi_final.powi(2)).powf(-0.45);

        self.f_ring(eta, mtot_s) / q_factor
    }

    fn f_cut(&self, eta: f64, mtot_s: f64) -> f64 {
        0.2 / mtot_s
    }

    fn final_spin(&self, eta: f64) -> f64 {
        let eta2 = eta * eta;
        let eta3 = eta2 * eta;
        0.6864 * eta + 0.145 * eta2 + 0.331 * eta3
    }

    fn final_mass(&self, eta: f64) -> f64 {
        let eta2 = eta * eta;
        1.0 - 0.0559 * eta - 0.0580 * eta2
    }

    fn sigma_coefficients(&self, eta: f64, chi1: f64, chi2: f64) -> [f64; 4] {
        let chi_eff = (chi1 + chi2) / 2.0;
        [
            1.0,
            -0.65 * eta + 0.1 * chi_eff,
            0.3 * eta - 0.2 * chi_eff,
            -0.1 * eta + 0.05 * chi_eff,
        ]
    }

    fn gamma_coefficients(&self, eta: f64, chi1: f64, chi2: f64) -> [f64; 3] {
        let chi_eff = (chi1 + chi2) / 2.0;
        [
            0.8 + 0.1 * chi_eff,
            -2.0 + 0.5 * chi_eff,
            1.5 - 0.3 * chi_eff,
        ]
    }

    fn alpha_coefficients(&self, eta: f64, chi1: f64, chi2: f64) -> [f64; 3] {
        let chi_eff = (chi1 + chi2) / 2.0;
        [
            0.1 + 0.05 * chi_eff,
            -0.5 + 0.1 * chi_eff,
            0.3 - 0.05 * chi_eff,
        ]
    }

    fn beta_coefficients(&self, eta: f64, chi1: f64, chi2: f64) -> [f64; 3] {
        let chi_eff = (chi1 + chi2) / 2.0;
        [
            0.2 + 0.1 * chi_eff,
            -0.3 + 0.05 * chi_eff,
            0.1 - 0.02 * chi_eff,
        ]
    }

    pub fn log_likelihood(
        &self,
        params: &PhenomDParameters,
        data_f: &[Complex64],
        psd: &[f64],
        f_low: f64,
        f_high: f64,
        df: f64,
        duration: f64,
    ) -> f64 {
        let mtot = params.total_mass();
        let eta = params.eta();
        let chi1 = params.chi1;
        let chi2 = params.chi2;
        let mc_s = params.chirp_mass() * M_SUN * G / (C * C * C);
        let mtot_s = mtot * M_SUN * G / (C * C * C);

        let amp_norm = self.amplitude_normalization(params);
        let cos_i = params.inclination.cos();
        let f_plus = (1.0 + cos_i * cos_i) / 2.0;

        let mut log_l = 0.0;

        for i in 0..data_f.len() {
            let f = i as f64 * df;
            if f < f_low || f > f_high || f == 0.0 {
                continue;
            }
            let psd_val = psd[i];
            if psd_val <= 0.0 {
                continue;
            }

            let (amplitude, phase) = self.phenomd_waveform(f, eta, chi1, chi2, mc_s, mtot_s);
            if amplitude.is_nan() || amplitude.is_infinite() {
                continue;
            }

            let template = amp_norm * f_plus * amplitude * Complex64::new(phase.cos(), -phase.sin());
            let residual = data_f[i] - template;
            log_l -= (residual.norm_sqr() / psd_val) * df;
        }

        log_l
    }
}
