use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_distr::{Normal, Uniform, Distribution};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::phenomd::{IMRPhenomD, PhenomDParameters, PhenomDError};
use crate::fft::PowerSpectrum;

#[derive(Debug, Error)]
pub enum MCMCError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("MCMC sampling failed: {0}")]
    SamplingFailed(String),
    #[error("PhenomD error: {0}")]
    PhenomD(#[from] PhenomDError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterBounds {
    pub m1_min: f64,
    pub m1_max: f64,
    pub m2_min: f64,
    pub m2_max: f64,
    pub chi1_min: f64,
    pub chi1_max: f64,
    pub chi2_min: f64,
    pub chi2_max: f64,
    pub distance_min: f64,
    pub distance_max: f64,
    pub inclination_min: f64,
    pub inclination_max: f64,
    pub phase_min: f64,
    pub phase_max: f64,
}

impl ParameterBounds {
    pub fn default_for_stellar_mass() -> Self {
        Self {
            m1_min: 1.0, m1_max: 100.0,
            m2_min: 1.0, m2_max: 100.0,
            chi1_min: -0.99, chi1_max: 0.99,
            chi2_min: -0.99, chi2_max: 0.99,
            distance_min: 1.0, distance_max: 5000.0,
            inclination_min: 0.0, inclination_max: std::f64::consts::PI,
            phase_min: 0.0, phase_max: 2.0 * std::f64::consts::PI,
        }
    }

    pub fn default_for_imbh() -> Self {
        Self {
            m1_min: 50.0, m1_max: 500.0,
            m2_min: 50.0, m2_max: 500.0,
            chi1_min: -0.99, chi1_max: 0.99,
            chi2_min: -0.99, chi2_max: 0.99,
            distance_min: 10.0, distance_max: 50000.0,
            inclination_min: 0.0, inclination_max: std::f64::consts::PI,
            phase_min: 0.0, phase_max: 2.0 * std::f64::consts::PI,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCMCConfig {
    pub n_walkers: usize,
    pub n_steps: usize,
    pub burn_in: usize,
    pub thin: usize,
    pub seed: Option<u64>,
    pub bounds: ParameterBounds,
    pub proposal_scale: f64,
}

impl MCMCConfig {
    pub fn new(n_walkers: usize, n_steps: usize) -> Self {
        Self {
            n_walkers,
            n_steps,
            burn_in: n_steps / 4,
            thin: 1,
            seed: None,
            bounds: ParameterBounds::default_for_stellar_mass(),
            proposal_scale: 0.01,
        }
    }

    pub fn with_burn_in(mut self, burn_in: usize) -> Self {
        self.burn_in = burn_in;
        self
    }

    pub fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin.max(1);
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    pub fn with_bounds(mut self, bounds: ParameterBounds) -> Self {
        self.bounds = bounds;
        self
    }

    pub fn with_proposal_scale(mut self, scale: f64) -> Self {
        self.proposal_scale = scale;
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCMCSample {
    pub m1: f64,
    pub m2: f64,
    pub chi1: f64,
    pub chi2: f64,
    pub distance: f64,
    pub inclination: f64,
    pub phase: f64,
    pub log_likelihood: f64,
    pub log_prior: f64,
}

impl MCMCSample {
    pub fn to_params(&self) -> Result<PhenomDParameters, PhenomDError> {
        PhenomDParameters::new(
            self.m1, self.m2, self.chi1, self.chi2,
            self.distance, self.inclination, self.phase,
        )
    }

    fn to_vector(&self) -> [f64; 7] {
        [self.m1, self.m2, self.chi1, self.chi2, self.distance, self.inclination, self.phase]
    }

    fn from_vector(v: [f64; 7], log_l: f64, log_p: f64) -> Self {
        Self {
            m1: v[0], m2: v[1], chi1: v[2], chi2: v[3],
            distance: v[4], inclination: v[5], phase: v[6],
            log_likelihood: log_l, log_prior: log_p,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCMCResult {
    pub samples: Vec<MCMCSample>,
    pub chain: Array2<f64>,
    pub log_likelihoods: Array1<f64>,
    pub acceptance_rate: f64,
    pub n_walkers: usize,
    pub n_steps: usize,
    pub n_params: usize,
    pub param_names: Vec<String>,
    pub best_sample: MCMCSample,
    pub max_log_likelihood: f64,
}

pub struct MCMCSampler {
    config: MCMCConfig,
    phenomd: IMRPhenomD,
    data_f: Vec<num_complex::Complex64>,
    psd_values: Vec<f64>,
    f_low: f64,
    f_high: f64,
    df: f64,
    duration: f64,
}

impl MCMCSampler {
    pub fn new(
        config: MCMCConfig,
        sample_rate: f64,
        f_low: f64,
        duration: f64,
    ) -> Result<Self, MCMCError> {
        let f_high = sample_rate / 2.0;
        let phenomd = IMRPhenomD::new(sample_rate, f_low, Some(f_high))?;

        let n_fft = crate::fft::next_power_of_two((duration * sample_rate) as usize * 2);
        let df = sample_rate / n_fft as f64;

        Ok(Self {
            config,
            phenomd,
            data_f: Vec::new(),
            psd_values: Vec::new(),
            f_low,
            f_high,
            df,
            duration,
        })
    }

    pub fn set_data(&mut self, data: &[f64], psd: &PowerSpectrum) -> Result<(), MCMCError> {
        let n_fft = crate::fft::next_power_of_two(data.len() * 2);
        let engine = crate::fft::FftEngine::new(n_fft)
            .map_err(|e| MCMCError::SamplingFailed(e.to_string()))?;

        let data_f = engine.rfft(data)
            .map_err(|e| MCMCError::SamplingFailed(e.to_string()))?;

        self.data_f = data_f.to_vec();

        let n_freq = n_fft / 2 + 1;
        self.psd_values = (0..n_freq)
            .map(|i| psd.interpolate(i as f64 * self.df))
            .collect();

        Ok(())
    }

    pub fn run(&self) -> Result<MCMCResult, MCMCError> {
        if self.data_f.is_empty() {
            return Err(MCMCError::SamplingFailed("Data not set. Call set_data() first.".to_string()));
        }

        let n_walkers = self.config.n_walkers;
        let n_steps = self.config.n_steps;
        let n_params = 7;

        let mut rng = match self.config.seed {
            Some(s) => rand::rngs::StdRng::seed_from_u64(s),
            None => rand::rngs::StdRng::from_entropy(),
        };

        let mut walkers: Vec<[f64; 7]> = Vec::with_capacity(n_walkers);
        let mut walker_log_l: Vec<f64> = Vec::with_capacity(n_walkers);
        let mut walker_log_p: Vec<f64> = Vec::with_capacity(n_walkers);

        for _ in 0..n_walkers {
            let mut attempts = 0;
            loop {
                let sample = self.draw_prior(&mut rng)?;
                let log_p = self.log_prior(&sample);
                if log_p.is_finite() {
                    let log_l = self.compute_log_likelihood(&sample)?;
                    if log_l.is_finite() {
                        walkers.push(sample.to_vector());
                        walker_log_l.push(log_l);
                        walker_log_p.push(log_p);
                        break;
                    }
                }
                attempts += 1;
                if attempts > 1000 {
                    return Err(MCMCError::SamplingFailed(
                        "Could not initialize walkers with finite likelihood".to_string()
                    ));
                }
            }
        }

        let mut chain = Array2::zeros((n_walkers * n_steps, n_params));
        let mut log_likelihoods = Array1::zeros(n_walkers * n_steps);
        let mut all_samples: Vec<MCMCSample> = Vec::with_capacity(n_walkers * n_steps);

        let mut total_accepted = 0usize;
        let mut total_proposed = 0usize;

        let normal = Normal::new(0.0, 1.0).unwrap();

        for step in 0..n_steps {
            for w in 0..n_walkers {
                let current = walkers[w];
                let current_log_l = walker_log_l[w];
                let current_log_p = walker_log_p[w];

                let mut proposal = current;
                for p in 0..n_params {
                    let scale = self.get_proposal_scale(p) * self.config.proposal_scale;
                    proposal[p] += normal.sample(&mut rng) * scale;
                }

                let proposal_sample = MCMCSample::from_vector(proposal, 0.0, 0.0);
                let prop_log_p = self.log_prior(&proposal_sample);

                if prop_log_p.is_finite() {
                    let prop_log_l = self.compute_log_likelihood(&proposal_sample)?;

                    if prop_log_l.is_finite() {
                        let log_alpha = (prop_log_l + prop_log_p) - (current_log_l + current_log_p);
                        let u: f64 = Uniform::new(0.0, 1.0).sample(&mut rng);

                        if u.ln() < log_alpha {
                            walkers[w] = proposal;
                            walker_log_l[w] = prop_log_l;
                            walker_log_p[w] = prop_log_p;
                            total_accepted += 1;
                        }
                    }
                }
                total_proposed += 1;

                let idx = w * n_steps + step;
                for p in 0..n_params {
                    chain[[idx, p]] = walkers[w][p];
                }
                log_likelihoods[idx] = walker_log_l[w];

                let sample = MCMCSample::from_vector(
                    walkers[w], walker_log_l[w], walker_log_p[w],
                );
                all_samples.push(sample);
            }
        }

        let acceptance_rate = total_accepted as f64 / total_proposed as f64;

        let burn_in_steps = self.config.burn_in * n_walkers;
        let post_burn: Vec<MCMCSample> = all_samples
            .into_iter()
            .skip(burn_in_steps)
            .step_by(self.config.thin)
            .collect();

        let best_idx = post_burn.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.log_likelihood.partial_cmp(&b.log_likelihood).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let best_sample = post_burn.get(best_idx).cloned().unwrap_or_else(|| {
            MCMCSample {
                m1: 10.0, m2: 10.0, chi1: 0.0, chi2: 0.0,
                distance: 100.0, inclination: 0.0, phase: 0.0,
                log_likelihood: f64::NEG_INFINITY, log_prior: 0.0,
            }
        });

        let max_log_likelihood = post_burn.iter()
            .map(|s| s.log_likelihood)
            .fold(f64::NEG_INFINITY, f64::max);

        Ok(MCMCResult {
            samples: post_burn,
            chain,
            log_likelihoods,
            acceptance_rate,
            n_walkers,
            n_steps,
            n_params,
            param_names: vec![
                "m1".to_string(), "m2".to_string(), "chi1".to_string(),
                "chi2".to_string(), "distance".to_string(),
                "inclination".to_string(), "phase".to_string(),
            ],
            best_sample,
            max_log_likelihood,
        })
    }

    fn draw_prior(&self, rng: &mut rand::rngs::StdRng) -> Result<MCMCSample, MCMCError> {
        let b = &self.config.bounds;
        let m1 = Uniform::new(b.m1_min, b.m1_max).sample(rng);
        let m2 = Uniform::new(b.m2_min, b.m2_max).sample(rng);
        let chi1 = Uniform::new(b.chi1_min, b.chi1_max).sample(rng);
        let chi2 = Uniform::new(b.chi2_min, b.chi2_max).sample(rng);
        let distance = Uniform::new(b.distance_min, b.distance_max).sample(rng);
        let inclination = Uniform::new(b.inclination_min, b.inclination_max).sample(rng);
        let phase = Uniform::new(b.phase_min, b.phase_max).sample(rng);

        Ok(MCMCSample {
            m1, m2, chi1, chi2, distance, inclination, phase,
            log_likelihood: 0.0, log_prior: 0.0,
        })
    }

    fn log_prior(&self, sample: &MCMCSample) -> f64 {
        let b = &self.config.bounds;

        if sample.m1 < b.m1_min || sample.m1 > b.m1_max { return f64::NEG_INFINITY; }
        if sample.m2 < b.m2_min || sample.m2 > b.m2_max { return f64::NEG_INFINITY; }
        if sample.chi1 < b.chi1_min || sample.chi1 > b.chi1_max { return f64::NEG_INFINITY; }
        if sample.chi2 < b.chi2_min || sample.chi2 > b.chi2_max { return f64::NEG_INFINITY; }
        if sample.distance < b.distance_min || sample.distance > b.distance_max { return f64::NEG_INFINITY; }
        if sample.inclination < b.inclination_min || sample.inclination > b.inclination_max { return f64::NEG_INFINITY; }
        if sample.phase < b.phase_min || sample.phase > b.phase_max { return f64::NEG_INFINITY; }

        let mut log_p = 0.0;
        log_p -= sample.m1.ln();
        log_p -= sample.distance.ln() * 2.0;
        log_p += (sample.inclination.sin()).ln();

        log_p
    }

    fn compute_log_likelihood(&self, sample: &MCMCSample) -> Result<f64, MCMCError> {
        let params = sample.to_params()?;
        Ok(self.phenomd.log_likelihood(
            &params,
            &self.data_f,
            &self.psd_values,
            self.f_low,
            self.f_high,
            self.df,
            self.duration,
        ))
    }

    fn get_proposal_scale(&self, param_idx: usize) -> f64 {
        match param_idx {
            0 | 1 => {
                let range = self.config.bounds.m1_max - self.config.bounds.m1_min;
                range * 0.05
            }
            2 | 3 => 0.1,
            4 => {
                let range = self.config.bounds.distance_max - self.config.bounds.distance_min;
                range * 0.05
            }
            5 => 0.1,
            6 => 0.1,
            _ => 0.01,
        }
    }
}

pub fn mcmc_parameter_estimation(
    data: &[f64],
    psd: &PowerSpectrum,
    sample_rate: f64,
    f_low: f64,
    duration: f64,
    config: MCMCConfig,
) -> Result<MCMCResult, MCMCError> {
    let mut sampler = MCMCSampler::new(config, sample_rate, f_low, duration)?;
    sampler.set_data(data, psd)?;
    sampler.run()
}
