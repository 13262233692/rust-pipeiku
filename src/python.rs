use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::{exceptions::PyException, wrap_pyfunction};
use num_complex::Complex64;
use ndarray::{Array1, Array2};
use numpy::PyArray1;
use numpy::PyArray2;
use numpy::ToPyArray;

use crate::waveform::{self, BinaryParameters, Waveform, CBCWaveformGenerator};
use crate::fft::{self, PowerSpectrum, MatchedFilter, FftEngine};
use crate::statistics::{self, SnrResult, DetectionResult, EventCandidate};
use crate::phenomd::{self, IMRPhenomD, PhenomDParameters};
use crate::mcmc::{self, MCMCSampler, MCMCConfig, MCMCResult, MCMCSample, ParameterBounds};
use crate::{MatchedFilterPipeline, PipeikuError, create_standard_psd};

impl From<PipeikuError> for PyErr {
    fn from(err: PipeikuError) -> Self {
        PyException::new_err(err.to_string())
    }
}

#[pyclass(name = "BinaryParameters")]
#[derive(Clone)]
struct PyBinaryParameters {
    inner: BinaryParameters,
}

#[pymethods]
impl PyBinaryParameters {
    #[new]
    #[pyo3(signature = (m1, m2, distance=100.0, inclination=1.5708, coalescence_time=0.5, coalescence_phase=0.0, spin1z=0.0, spin2z=0.0))]
    fn new(
        m1: f64,
        m2: f64,
        distance: f64,
        inclination: f64,
        coalescence_time: f64,
        coalescence_phase: f64,
        spin1z: f64,
        spin2z: f64,
    ) -> PyResult<Self> {
        let params = BinaryParameters::new(
            m1, m2, distance, inclination,
            coalescence_time, coalescence_phase,
            spin1z, spin2z,
        ).map_err(PipeikuError::from)?;
        Ok(Self { inner: params })
    }

    #[getter]
    fn m1(&self) -> f64 { self.inner.m1 }

    #[getter]
    fn m2(&self) -> f64 { self.inner.m2 }

    #[getter]
    fn distance(&self) -> f64 { self.inner.distance }

    #[getter]
    fn inclination(&self) -> f64 { self.inner.inclination }

    #[getter]
    fn coalescence_time(&self) -> f64 { self.inner.coalescence_time }

    #[getter]
    fn coalescence_phase(&self) -> f64 { self.inner.coalescence_phase }

    #[getter]
    fn spin1z(&self) -> f64 { self.inner.spin1z }

    #[getter]
    fn spin2z(&self) -> f64 { self.inner.spin2z }

    fn chirp_mass(&self) -> f64 { self.inner.chirp_mass() }

    fn total_mass(&self) -> f64 { self.inner.total_mass() }

    fn symmetric_mass_ratio(&self) -> f64 { self.inner.symmetric_mass_ratio() }

    fn __repr__(&self) -> String {
        format!(
            "BinaryParameters(m1={:.2}, m2={:.2}, distance={:.1f} Mpc)",
            self.inner.m1, self.inner.m2, self.inner.distance
        )
    }
}

#[pyclass(name = "Waveform")]
struct PyWaveform {
    inner: Waveform,
}

#[pymethods]
impl PyWaveform {
    #[getter]
    fn hp<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.hp.to_pyarray_bound(py)
    }

    #[getter]
    fn hc<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.hc.to_pyarray_bound(py)
    }

    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.times.to_pyarray_bound(py)
    }

    #[getter]
    fn params(&self) -> PyBinaryParameters {
        PyBinaryParameters { inner: self.inner.params }
    }

    #[getter]
    fn sample_rate(&self) -> f64 { self.inner.sample_rate }

    fn len(&self) -> usize { self.inner.len() }

    fn __len__(&self) -> usize { self.inner.len() }

    fn strain<'py>(&self, polarization: f64, py: Python<'py>) -> Bound<'py, PyArray1<Complex64>> {
        self.inner.strain(polarization).to_pyarray_bound(py)
    }
}

#[pyclass(name = "PowerSpectrum")]
#[derive(Clone)]
struct PyPowerSpectrum {
    inner: PowerSpectrum,
}

#[pymethods]
impl PyPowerSpectrum {
    #[new]
    fn new(frequencies: Bound<'_, PyArray1<f64>>, power: Bound<'_, PyArray1<f64>>, sample_rate: f64) -> Self {
        let frequencies = frequencies.to_owned_array();
        let power = power.to_owned_array();
        Self {
            inner: PowerSpectrum::new(frequencies, power, sample_rate),
        }
    }

    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.frequencies.to_pyarray_bound(py)
    }

    #[getter]
    fn power<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.power.to_pyarray_bound(py)
    }

    #[getter]
    fn sample_rate(&self) -> f64 { self.inner.sample_rate }

    fn interpolate(&self, f: f64) -> f64 {
        self.inner.interpolate(f)
    }
}

#[pyclass(name = "MatchedFilterPipeline")]
struct PyMatchedFilterPipeline {
    inner: MatchedFilterPipeline,
}

#[pymethods]
impl PyMatchedFilterPipeline {
    #[new]
    #[pyo3(signature = (sample_rate, f_low, f_high=None, pn_order=3, duration=1.0))]
    fn new(
        sample_rate: f64,
        f_low: f64,
        f_high: Option<f64>,
        pn_order: u32,
        duration: f64,
    ) -> PyResult<Self> {
        let pipeline = MatchedFilterPipeline::new(
            sample_rate, f_low, f_high, pn_order, duration,
        )?;
        Ok(Self { inner: pipeline })
    }

    fn set_psd(&mut self, psd: &PyPowerSpectrum) {
        self.inner.set_psd(psd.inner.clone());
    }

    fn estimate_psd(
        &mut self,
        data: Bound<'_, PyArray1<f64>>,
        segment_size: usize,
        overlap: f64,
    ) -> PyResult<PyPowerSpectrum> {
        let data_slice = unsafe { data.as_slice().unwrap() };
        let psd = self.inner.estimate_psd(data_slice, segment_size, overlap)?;
        Ok(PyPowerSpectrum { inner: psd.clone() })
    }

    fn generate_template(&self, params: &PyBinaryParameters) -> PyResult<PyWaveform> {
        let waveform = self.inner.generate_template(&params.inner)?;
        Ok(PyWaveform { inner: waveform })
    }

    #[pyo3(signature = (template, data, polarization=0.0, snr_threshold=5.0))]
    fn match_filter(
        &self,
        template: &PyWaveform,
        data: Bound<'_, PyArray1<f64>>,
        polarization: f64,
        snr_threshold: f64,
    ) -> PyResult<PySnrResult> {
        let data_slice = unsafe { data.as_slice().unwrap() };
        let result = self.inner.match_filter(
            &template.inner, data_slice, polarization, snr_threshold,
        )?;

        Ok(PySnrResult {
            snr: result.snr_series,
            times: result.times,
            peak_snr: result.peak_snr,
            peak_time: result.peak_time,
            template_params: PyBinaryParameters { inner: result.template_params },
            detected: result.detection.detected,
            confidence: result.detection.confidence,
        })
    }

    #[pyo3(signature = (templates, data, mass_grid, polarization=0.0, snr_threshold=5.0, min_peak_distance=100))]
    fn batch_match_filter(
        &self,
        templates: Vec<&PyWaveform>,
        data: Bound<'_, PyArray1<f64>>,
        mass_grid: Bound<'_, PyArray2<f64>>,
        polarization: f64,
        snr_threshold: f64,
        min_peak_distance: usize,
    ) -> PyResult<(Bound<'_, PyArray2<f64>>, Vec<PyEventCandidate>)> {
        let data_slice = unsafe { data.as_slice().unwrap() };
        let templates_ref: Vec<&Waveform> = templates.iter().map(|t| &t.inner).collect();
        let mass_grid_array = mass_grid.to_owned_array();

        let (snr_matrix, candidates) = self.inner.batch_match_filter(
            &templates_ref, data_slice, &mass_grid_array,
            polarization, snr_threshold, min_peak_distance,
        )?;

        let py_candidates: Vec<PyEventCandidate> = candidates
            .into_iter()
            .map(|c| PyEventCandidate {
                peak_snr: c.peak_snr,
                peak_time: c.peak_time,
                template_index: c.template_index,
                m1: c.m1,
                m2: c.m2,
                significance: c.significance,
                snr_series: c.snr_series,
            })
            .collect();

        Python::with_gil(|py| {
            Ok((snr_matrix.to_pyarray_bound(py), py_candidates))
        })
    }
}

#[pyclass(name = "SnrResult")]
struct PySnrResult {
    snr: Array1<f64>,
    times: Array1<f64>,
    peak_snr: f64,
    peak_time: f64,
    template_params: PyBinaryParameters,
    detected: bool,
    confidence: f64,
}

#[pymethods]
impl PySnrResult {
    #[getter]
    fn snr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.snr.to_pyarray_bound(py)
    }

    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.times.to_pyarray_bound(py)
    }

    #[getter]
    fn peak_snr(&self) -> f64 { self.peak_snr }

    #[getter]
    fn peak_time(&self) -> f64 { self.peak_time }

    #[getter]
    fn template_params(&self) -> &PyBinaryParameters { &self.template_params }

    #[getter]
    fn detected(&self) -> bool { self.detected }

    #[getter]
    fn confidence(&self) -> f64 { self.confidence }

    fn __repr__(&self) -> String {
        format!(
            "SnrResult(peak_snr={:.2}, peak_time={:.3}s, detected={})",
            self.peak_snr, self.peak_time, self.detected
        )
    }
}

#[pyclass(name = "EventCandidate")]
struct PyEventCandidate {
    peak_snr: f64,
    peak_time: f64,
    template_index: usize,
    m1: f64,
    m2: f64,
    significance: f64,
    snr_series: Array1<f64>,
}

#[pymethods]
impl PyEventCandidate {
    #[getter]
    fn peak_snr(&self) -> f64 { self.peak_snr }

    #[getter]
    fn peak_time(&self) -> f64 { self.peak_time }

    #[getter]
    fn template_index(&self) -> usize { self.template_index }

    #[getter]
    fn m1(&self) -> f64 { self.m1 }

    #[getter]
    fn m2(&self) -> f64 { self.m2 }

    #[getter]
    fn significance(&self) -> f64 { self.significance }

    #[getter]
    fn snr_series<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.snr_series.to_pyarray_bound(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "EventCandidate(peak_snr={:.2}, peak_time={:.3}s, m1={:.2}M⊙, m2={:.2}M⊙)",
            self.peak_snr, self.peak_time, self.m1, self.m2
        )
    }
}

#[pyclass(name = "PhenomDParameters")]
#[derive(Clone)]
struct PyPhenomDParameters {
    inner: PhenomDParameters,
}

#[pymethods]
impl PyPhenomDParameters {
    #[new]
    #[pyo3(signature = (m1_msun, m2_msun, chi1=0.0, chi2=0.0, distance_mpc=100.0, inclination=1.5708, coalescence_phase=0.0))]
    fn new(
        m1_msun: f64,
        m2_msun: f64,
        chi1: f64,
        chi2: f64,
        distance_mpc: f64,
        inclination: f64,
        coalescence_phase: f64,
    ) -> PyResult<Self> {
        let params = PhenomDParameters::new(
            m1_msun, m2_msun, chi1, chi2, distance_mpc, inclination, coalescence_phase,
        ).map_err(PipeikuError::from)?;
        Ok(Self { inner: params })
    }

    #[getter]
    fn m1_msun(&self) -> f64 { self.inner.m1_msun }

    #[getter]
    fn m2_msun(&self) -> f64 { self.inner.m2_msun }

    #[getter]
    fn chi1(&self) -> f64 { self.inner.chi1 }

    #[getter]
    fn chi2(&self) -> f64 { self.inner.chi2 }

    #[getter]
    fn distance_mpc(&self) -> f64 { self.inner.distance_mpc }

    #[getter]
    fn inclination(&self) -> f64 { self.inner.inclination }

    #[getter]
    fn coalescence_phase(&self) -> f64 { self.inner.coalescence_phase }

    fn total_mass(&self) -> f64 { self.inner.total_mass() }

    fn symmetric_mass_ratio(&self) -> f64 { self.inner.symmetric_mass_ratio() }

    fn chirp_mass(&self) -> f64 { self.inner.chirp_mass() }

    fn chi_eff(&self) -> f64 { self.inner.chi_eff() }

    fn __repr__(&self) -> String {
        format!(
            "PhenomDParameters(m1={:.2}M⊙, m2={:.2}M⊙, chi1={:.2}, chi2={:.2})",
            self.inner.m1_msun, self.inner.m2_msun, self.inner.chi1, self.inner.chi2
        )
    }
}

#[pyclass(name = "IMRPhenomD")]
struct PyIMRPhenomD {
    inner: IMRPhenomD,
}

#[pymethods]
impl PyIMRPhenomD {
    #[new]
    #[pyo3(signature = (sample_rate, f_low, f_high=None))]
    fn new(sample_rate: f64, f_low: f64, f_high: Option<f64>) -> PyResult<Self> {
        let phenomd = IMRPhenomD::new(sample_rate, f_low, f_high)
            .map_err(PipeikuError::from)?;
        Ok(Self { inner: phenomd })
    }

    fn generate(&self, params: &PyPhenomDParameters, duration: f64) -> PyResult<PyWaveform> {
        let waveform = self.inner.generate(&params.inner, duration)
            .map_err(PipeikuError::from)?;
        Ok(PyWaveform { inner: waveform })
    }

    fn log_likelihood(
        &self,
        params: &PyPhenomDParameters,
        data_f: Bound<'_, PyArray1<Complex64>>,
        psd: Bound<'_, PyArray1<f64>>,
        f_low: f64,
        f_high: f64,
        df: f64,
        duration: f64,
    ) -> f64 {
        let data_f_vec: Vec<Complex64> = data_f.to_owned_array().to_vec();
        let psd_vec: Vec<f64> = psd.to_owned_array().to_vec();
        self.inner.log_likelihood(
            &params.inner, &data_f_vec, &psd_vec, f_low, f_high, df, duration
        )
    }
}

#[pyclass(name = "ParameterBounds")]
#[derive(Clone)]
struct PyParameterBounds {
    inner: ParameterBounds,
}

#[pymethods]
impl PyParameterBounds {
    #[new]
    fn new(
        m1_min: f64, m1_max: f64,
        m2_min: f64, m2_max: f64,
        chi1_min: f64, chi1_max: f64,
        chi2_min: f64, chi2_max: f64,
        distance_min: f64, distance_max: f64,
        inclination_min: f64, inclination_max: f64,
        phase_min: f64, phase_max: f64,
    ) -> Self {
        Self {
            inner: ParameterBounds {
                m1_min, m1_max,
                m2_min, m2_max,
                chi1_min, chi1_max,
                chi2_min, chi2_max,
                distance_min, distance_max,
                inclination_min, inclination_max,
                phase_min, phase_max,
            }
        }
    }

    #[staticmethod]
    fn default_for_stellar_mass() -> Self {
        Self { inner: ParameterBounds::default_for_stellar_mass() }
    }

    #[staticmethod]
    fn default_for_imbh() -> Self {
        Self { inner: ParameterBounds::default_for_imbh() }
    }

    #[getter]
    fn m1_min(&self) -> f64 { self.inner.m1_min }
    #[getter]
    fn m1_max(&self) -> f64 { self.inner.m1_max }
    #[getter]
    fn m2_min(&self) -> f64 { self.inner.m2_min }
    #[getter]
    fn m2_max(&self) -> f64 { self.inner.m2_max }
    #[getter]
    fn chi1_min(&self) -> f64 { self.inner.chi1_min }
    #[getter]
    fn chi1_max(&self) -> f64 { self.inner.chi1_max }
    #[getter]
    fn chi2_min(&self) -> f64 { self.inner.chi2_min }
    #[getter]
    fn chi2_max(&self) -> f64 { self.inner.chi2_max }
    #[getter]
    fn distance_min(&self) -> f64 { self.inner.distance_min }
    #[getter]
    fn distance_max(&self) -> f64 { self.inner.distance_max }
    #[getter]
    fn inclination_min(&self) -> f64 { self.inner.inclination_min }
    #[getter]
    fn inclination_max(&self) -> f64 { self.inner.inclination_max }
    #[getter]
    fn phase_min(&self) -> f64 { self.inner.phase_min }
    #[getter]
    fn phase_max(&self) -> f64 { self.inner.phase_max }

    fn __repr__(&self) -> String {
        format!(
            "ParameterBounds(mass: [{:.1}, {:.1}]M⊙, distance: [{:.1}, {:.1}]Mpc)",
            self.inner.m1_min, self.inner.m1_max,
            self.inner.distance_min, self.inner.distance_max
        )
    }
}

#[pyclass(name = "MCMCConfig")]
#[derive(Clone)]
struct PyMCMCConfig {
    inner: MCMCConfig,
}

#[pymethods]
impl PyMCMCConfig {
    #[new]
    #[pyo3(signature = (n_walkers, n_steps, burn_in=None, thin=1, seed=None, proposal_scale=0.01))]
    fn new(
        n_walkers: usize,
        n_steps: usize,
        burn_in: Option<usize>,
        thin: usize,
        seed: Option<u64>,
        proposal_scale: f64,
    ) -> Self {
        let mut config = MCMCConfig::new(n_walkers, n_steps)
            .with_thin(thin)
            .with_proposal_scale(proposal_scale);
        if let Some(bi) = burn_in {
            config = config.with_burn_in(bi);
        }
        if let Some(s) = seed {
            config = config.with_seed(s);
        }
        Self { inner: config }
    }

    fn with_bounds(&self, bounds: &PyParameterBounds) -> Self {
        Self {
            inner: self.inner.clone().with_bounds(bounds.inner.clone())
        }
    }

    #[getter]
    fn n_walkers(&self) -> usize { self.inner.n_walkers }
    #[getter]
    fn n_steps(&self) -> usize { self.inner.n_steps }
    #[getter]
    fn burn_in(&self) -> usize { self.inner.burn_in }
    #[getter]
    fn thin(&self) -> usize { self.inner.thin }
    #[getter]
    fn proposal_scale(&self) -> f64 { self.inner.proposal_scale }

    fn __repr__(&self) -> String {
        format!(
            "MCMCConfig(n_walkers={}, n_steps={}, burn_in={})",
            self.inner.n_walkers, self.inner.n_steps, self.inner.burn_in
        )
    }
}

#[pyclass(name = "MCMCSample")]
#[derive(Clone)]
struct PyMCMCSample {
    inner: MCMCSample,
}

#[pymethods]
impl PyMCMCSample {
    #[getter]
    fn m1(&self) -> f64 { self.inner.m1 }
    #[getter]
    fn m2(&self) -> f64 { self.inner.m2 }
    #[getter]
    fn chi1(&self) -> f64 { self.inner.chi1 }
    #[getter]
    fn chi2(&self) -> f64 { self.inner.chi2 }
    #[getter]
    fn distance(&self) -> f64 { self.inner.distance }
    #[getter]
    fn inclination(&self) -> f64 { self.inner.inclination }
    #[getter]
    fn phase(&self) -> f64 { self.inner.phase }
    #[getter]
    fn log_likelihood(&self) -> f64 { self.inner.log_likelihood }
    #[getter]
    fn log_prior(&self) -> f64 { self.inner.log_prior }

    fn to_params(&self) -> PyResult<PyPhenomDParameters> {
        let params = self.inner.to_params().map_err(PipeikuError::from)?;
        Ok(PyPhenomDParameters { inner: params })
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCSample(m1={:.2}, m2={:.2}, logL={:.2e})",
            self.inner.m1, self.inner.m2, self.inner.log_likelihood
        )
    }
}

#[pyclass(name = "MCMCResult")]
struct PyMCMCResult {
    samples: Vec<MCMCSample>,
    chain: Array2<f64>,
    log_likelihoods: Array1<f64>,
    acceptance_rate: f64,
    n_walkers: usize,
    n_steps: usize,
    param_names: Vec<String>,
    max_log_likelihood: f64,
    best_sample: MCMCSample,
}

#[pymethods]
impl PyMCMCResult {
    #[getter]
    fn samples(&self) -> Vec<PyMCMCSample> {
        self.samples.iter().map(|s| PyMCMCSample { inner: s.clone() }).collect()
    }

    #[getter]
    fn chain<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.chain.to_pyarray_bound(py)
    }

    #[getter]
    fn log_likelihoods<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.log_likelihoods.to_pyarray_bound(py)
    }

    #[getter]
    fn acceptance_rate(&self) -> f64 { self.acceptance_rate }

    #[getter]
    fn n_walkers(&self) -> usize { self.n_walkers }

    #[getter]
    fn n_steps(&self) -> usize { self.n_steps }

    #[getter]
    fn param_names(&self) -> Vec<String> { self.param_names.clone() }

    #[getter]
    fn max_log_likelihood(&self) -> f64 { self.max_log_likelihood }

    #[getter]
    fn best_sample(&self) -> PyMCMCSample {
        PyMCMCSample { inner: self.best_sample.clone() }
    }

    fn n_samples(&self) -> usize { self.samples.len() }

    fn get_param_samples<'py>(&self, param_name: &str, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let idx = self.param_names.iter().position(|n| n == param_name)
            .ok_or_else(|| PyException::new_err(format!("Parameter {} not found", param_name)))?;
        let samples: Vec<f64> = self.samples.iter().map(|s| match idx {
            0 => s.m1, 1 => s.m2, 2 => s.chi1, 3 => s.chi2,
            4 => s.distance, 5 => s.inclination, 6 => s.phase,
            _ => 0.0,
        }).collect();
        Ok(Array1::from(samples).to_pyarray_bound(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCResult(n_samples={}, acceptance_rate={:.2}%, max_logL={:.2e})",
            self.samples.len(), self.acceptance_rate * 100.0, self.max_log_likelihood
        )
    }
}

#[pyclass(name = "MCMCSampler")]
struct PyMCMCSampler {
    config: MCMCConfig,
    phenomd: IMRPhenomD,
    sample_rate: f64,
    f_low: f64,
    duration: f64,
    data_set: bool,
    data_f: Vec<Complex64>,
    psd_values: Vec<f64>,
}

#[pymethods]
impl PyMCMCSampler {
    #[new]
    fn new(config: &PyMCMCConfig, sample_rate: f64, f_low: f64, duration: f64) -> PyResult<Self> {
        let phenomd = IMRPhenomD::new(sample_rate, f_low, Some(sample_rate / 2.0))
            .map_err(PipeikuError::from)?;
        Ok(Self {
            config: config.inner.clone(),
            phenomd,
            sample_rate,
            f_low,
            duration,
            data_set: false,
            data_f: Vec::new(),
            psd_values: Vec::new(),
        })
    }

    fn set_data(&mut self, data: Bound<'_, PyArray1<f64>>, psd: &PyPowerSpectrum) -> PyResult<()> {
        let n_fft = crate::fft::next_power_of_two(data.len() * 2);
        let engine = crate::fft::FftEngine::new(n_fft)
            .map_err(|e| PipeikuError::from(crate::fft::FftError::FFTFailed(e.to_string())))?;
        let data_slice = unsafe { data.as_slice().unwrap() };
        let data_f = engine.rfft(data_slice)
            .map_err(|e| PipeikuError::from(crate::fft::FftError::FFTFailed(e.to_string())))?;

        let df = self.sample_rate / n_fft as f64;
        let n_freq = n_fft / 2 + 1;
        let psd_values: Vec<f64> = (0..n_freq)
            .map(|i| psd.inner.interpolate(i as f64 * df))
            .collect();

        self.data_f = data_f.to_vec();
        self.psd_values = psd_values;
        self.data_set = true;
        Ok(())
    }

    fn run(&self) -> PyResult<PyMCMCResult> {
        if !self.data_set {
            return Err(PyException::new_err("Data not set. Call set_data() first.".to_string()));
        }

        let mut sampler = mcmc::MCMCSampler::new(
            self.config.clone(), self.sample_rate, self.f_low, self.duration
        ).map_err(PipeikuError::from)?;

        sampler.data_f = self.data_f.clone();
        sampler.psd_values = self.psd_values.clone();

        let result = sampler.run().map_err(PipeikuError::from)?;

        Ok(PyMCMCResult {
            samples: result.samples,
            chain: result.chain,
            log_likelihoods: result.log_likelihoods,
            acceptance_rate: result.acceptance_rate,
            n_walkers: result.n_walkers,
            n_steps: result.n_steps,
            param_names: result.param_names,
            max_log_likelihood: result.max_log_likelihood,
            best_sample: result.best_sample,
        })
    }
}

#[pyfunction]
#[pyo3(signature = (data, psd, sample_rate, f_low, duration, config))]
fn mcmc_parameter_estimation_py(
    data: Bound<'_, PyArray1<f64>>,
    psd: &PyPowerSpectrum,
    sample_rate: f64,
    f_low: f64,
    duration: f64,
    config: &PyMCMCConfig,
    py: Python<'_>,
) -> PyResult<PyMCMCResult> {
    let data_slice = unsafe { data.as_slice().unwrap() };

    py.allow_threads(move || {
        let result = mcmc::mcmc_parameter_estimation(
            data_slice, &psd.inner, sample_rate, f_low, duration, config.inner.clone()
        ).map_err(PipeikuError::from)?;

        Ok(PyMCMCResult {
            samples: result.samples,
            chain: result.chain,
            log_likelihoods: result.log_likelihoods,
            acceptance_rate: result.acceptance_rate,
            n_walkers: result.n_walkers,
            n_steps: result.n_steps,
            param_names: result.param_names,
            max_log_likelihood: result.max_log_likelihood,
            best_sample: result.best_sample,
        })
    })
}

#[pyfunction]
#[pyo3(signature = (sample_rate, fft_size, asd_amplitude=1e-23, f_low=10.0))]
fn create_standard_psd_py(
    sample_rate: f64,
    fft_size: usize,
    asd_amplitude: f64,
    f_low: f64,
) -> PyPowerSpectrum {
    let psd = create_standard_psd(sample_rate, fft_size, asd_amplitude, f_low);
    PyPowerSpectrum { inner: psd }
}

#[pyfunction]
#[pyo3(signature = (params, sample_rate, duration, f_low, noise_std=1e-23, seed=None))]
fn simulate_data_py(
    params: &PyBinaryParameters,
    sample_rate: f64,
    duration: f64,
    f_low: f64,
    noise_std: f64,
    seed: Option<u64>,
    py: Python<'_>,
) -> PyResult<(Bound<'_, PyArray1<f64>>, PyWaveform)> {
    let (data, waveform) = crate::simulate_data(
        &params.inner, sample_rate, duration, f_low, noise_std, seed,
    )?;
    Ok((data.to_pyarray_bound(py), PyWaveform { inner: waveform }))
}

#[pyfunction]
fn mean_py(data: Bound<'_, PyArray1<f64>>) -> PyResult<f64> {
    let data_slice = unsafe { data.as_slice().unwrap() };
    Ok(statistics::mean(data_slice).map_err(PipeikuError::from)?)
}

#[pyfunction]
fn std_py(data: Bound<'_, PyArray1<f64>>) -> PyResult<f64> {
    let data_slice = unsafe { data.as_slice().unwrap() };
    Ok(statistics::std(data_slice).map_err(PipeikuError::from)?)
}

#[pyfunction]
fn median_py(data: Bound<'_, PyArray1<f64>>) -> PyResult<f64> {
    let data_slice = unsafe { data.as_slice().unwrap() };
    Ok(statistics::median(data_slice).map_err(PipeikuError::from)?)
}

#[pyfunction]
#[pyo3(signature = (data, times))]
fn snr_time_series_py(
    snr: Bound<'_, PyArray1<f64>>,
    times: Bound<'_, PyArray1<f64>>,
) -> PyResult<PySnrResult> {
    let snr_array = snr.to_owned_array();
    let times_array = times.to_owned_array();
    let result = statistics::snr_time_series(&snr_array, &times_array).map_err(PipeikuError::from)?;

    Ok(PySnrResult {
        snr: result.snr,
        times: result.times,
        peak_snr: result.peak_snr,
        peak_time: result.peak_time,
        template_params: PyBinaryParameters {
            inner: BinaryParameters::new(1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap()
        },
        detected: false,
        confidence: 0.0,
    })
}

#[pyfunction]
#[pyo3(signature = (m1_min, m1_max, m2_min, m2_max, n_m1, n_m2, distance, sample_rate, f_low, duration))]
fn generate_mass_aligned_templates_py(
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
    py: Python<'_>,
) -> PyResult<(Vec<PyWaveform>, Bound<'_, PyArray2<f64>>)> {
    let (templates, mass_grid) = waveform::generate_mass_aligned_templates(
        m1_min, m1_max, m2_min, m2_max, n_m1, n_m2,
        distance, sample_rate, f_low, duration,
    ).map_err(PipeikuError::from)?;

    let py_templates: Vec<PyWaveform> = templates
        .into_iter()
        .map(|w| PyWaveform { inner: w })
        .collect();

    Ok((py_templates, mass_grid.to_pyarray_bound(py)))
}

#[pyfunction]
fn gaussian_false_alarm_probability_py(snr: f64) -> f64 {
    statistics::gaussian_false_alarm_probability(snr)
}

#[pyfunction]
fn false_alarm_rate_py(snr: f64, sample_rate: f64, n_samples: usize) -> f64 {
    statistics::false_alarm_rate(snr, sample_rate, n_samples)
}

#[pyfunction]
#[pyo3(signature = (n_samples, mean=0.0, std=1.0, seed=None))]
fn generate_gaussian_noise_py(
    n_samples: usize,
    mean: f64,
    std: f64,
    seed: Option<u64>,
    py: Python<'_>,
) -> PyResult<Bound<'_, PyArray1<f64>>> {
    let noise = statistics::generate_gaussian_noise(n_samples, mean, std, seed)
        .map_err(PipeikuError::from)?;
    Ok(noise.to_pyarray_bound(py))
}

#[pymodule]
fn pipeiku(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBinaryParameters>()?;
    m.add_class::<PyWaveform>()?;
    m.add_class::<PyPowerSpectrum>()?;
    m.add_class::<PyMatchedFilterPipeline>()?;
    m.add_class::<PySnrResult>()?;
    m.add_class::<PyEventCandidate>()?;

    m.add_class::<PyPhenomDParameters>()?;
    m.add_class::<PyIMRPhenomD>()?;
    m.add_class::<PyParameterBounds>()?;
    m.add_class::<PyMCMCConfig>()?;
    m.add_class::<PyMCMCSample>()?;
    m.add_class::<PyMCMCResult>()?;
    m.add_class::<PyMCMCSampler>()?;

    m.add_function(wrap_pyfunction!(create_standard_psd_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_data_py, m)?)?;
    m.add_function(wrap_pyfunction!(mean_py, m)?)?;
    m.add_function(wrap_pyfunction!(std_py, m)?)?;
    m.add_function(wrap_pyfunction!(median_py, m)?)?;
    m.add_function(wrap_pyfunction!(snr_time_series_py, m)?)?;
    m.add_function(wrap_pyfunction!(generate_mass_aligned_templates_py, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_false_alarm_probability_py, m)?)?;
    m.add_function(wrap_pyfunction!(false_alarm_rate_py, m)?)?;
    m.add_function(wrap_pyfunction!(generate_gaussian_noise_py, m)?)?;
    m.add_function(wrap_pyfunction!(mcmc_parameter_estimation_py, m)?)?;

    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("__doc__", "Pipeiku - High-performance gravitational wave template matching library")?;

    Ok(())
}
