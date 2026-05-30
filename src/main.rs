use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::time::Instant;
use std::fmt;

use pipeiku::*;
use pipeiku::statistics::{mean, std};

#[derive(Parser)]
#[command(name = "pipeiku", version, about = "High-performance gravitational wave template matching tool", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    #[command(about = "Generate CBC gravitational wave template waveform")]
    Generate {
        #[arg(short, long, default_value_t = 10.0)]
        m1: f64,
        #[arg(short, long, default_value_t = 10.0)]
        m2: f64,
        #[arg(short, long, default_value_t = 100.0)]
        distance: f64,
        #[arg(long, default_value_t = 1.5708)]
        inclination: f64,
        #[arg(long, default_value_t = 0.5)]
        coalescence_time: f64,
        #[arg(short, long, default_value_t = 4096.0)]
        sample_rate: f64,
        #[arg(short, long, default_value_t = 10.0)]
        f_low: f64,
        #[arg(short, long, default_value_t = 1.0)]
        duration: f64,
        #[arg(short, long, default_value_t = 3)]
        pn_order: u32,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    #[command(about = "Perform matched filtering on data stream, output SNR time series")]
    MatchFilter {
        #[arg(short, long, default_value_t = 10.0)]
        m1: f64,
        #[arg(short, long, default_value_t = 10.0)]
        m2: f64,
        #[arg(short, long, default_value_t = 100.0)]
        distance: f64,
        #[arg(long, default_value_t = 1.5708)]
        inclination: f64,
        #[arg(long, default_value_t = 0.5)]
        coalescence_time: f64,
        #[arg(short, long, default_value_t = 4096.0)]
        sample_rate: f64,
        #[arg(short, long, default_value_t = 10.0)]
        f_low: f64,
        #[arg(short, long, default_value_t = 1.0)]
        duration: f64,
        #[arg(short, long, default_value_t = 3)]
        pn_order: u32,
        #[arg(long, default_value_t = 0.0)]
        polarization: f64,
        #[arg(short, long, default_value_t = 5.0)]
        snr_threshold: f64,
        #[arg(long)]
        noise_std: Option<f64>,
        #[arg(long)]
        asd_amplitude: Option<f64>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(short, long)]
        input: Option<PathBuf>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = OutputFormat::Csv)]
        format: OutputFormat,
        #[arg(long)]
        verbose: bool,
    },

    #[command(about = "Generate simulated data (signal + noise)")]
    Simulate {
        #[arg(short, long, default_value_t = 10.0)]
        m1: f64,
        #[arg(short, long, default_value_t = 10.0)]
        m2: f64,
        #[arg(short, long, default_value_t = 100.0)]
        distance: f64,
        #[arg(long, default_value_t = 1.5708)]
        inclination: f64,
        #[arg(long, default_value_t = 0.5)]
        coalescence_time: f64,
        #[arg(short, long, default_value_t = 4096.0)]
        sample_rate: f64,
        #[arg(short, long, default_value_t = 10.0)]
        f_low: f64,
        #[arg(short, long, default_value_t = 1.0)]
        duration: f64,
        #[arg(long, default_value_t = 1e-23)]
        noise_std: f64,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    #[command(about = "Batch matched filtering, search data with template bank")]
    BatchSearch {
        #[arg(long, default_value_t = 5.0)]
        m1_min: f64,
        #[arg(long, default_value_t = 20.0)]
        m1_max: f64,
        #[arg(long, default_value_t = 5.0)]
        m2_min: f64,
        #[arg(long, default_value_t = 20.0)]
        m2_max: f64,
        #[arg(long, default_value_t = 5)]
        n_m1: usize,
        #[arg(long, default_value_t = 5)]
        n_m2: usize,
        #[arg(short, long, default_value_t = 100.0)]
        distance: f64,
        #[arg(short, long, default_value_t = 4096.0)]
        sample_rate: f64,
        #[arg(short, long, default_value_t = 10.0)]
        f_low: f64,
        #[arg(short, long, default_value_t = 1.0)]
        duration: f64,
        #[arg(long, default_value_t = 0.0)]
        polarization: f64,
        #[arg(short, long, default_value_t = 5.0)]
        snr_threshold: f64,
        #[arg(long, default_value_t = 100)]
        min_peak_distance: usize,
        #[arg(long, default_value_t = 1e-23)]
        asd_amplitude: f64,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(short, long)]
        input: Option<PathBuf>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        verbose: bool,
    },

    #[command(about = "Show system information and usage")]
    Info,
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Csv,
    Json,
    Text,
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutputFormat::Csv => write!(f, "csv"),
            OutputFormat::Json => write!(f, "json"),
            OutputFormat::Text => write!(f, "text"),
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Generate {
            m1, m2, distance, inclination, coalescence_time,
            sample_rate, f_low, duration, pn_order, output,
        } => {
            cmd_generate_waveform(m1, m2, distance, inclination, coalescence_time,
                sample_rate, f_low, duration, pn_order, output)
        }

        Commands::MatchFilter {
            m1, m2, distance, inclination, coalescence_time,
            sample_rate, f_low, duration, pn_order, polarization,
            snr_threshold, noise_std, asd_amplitude, seed,
            input, output, format, verbose,
        } => {
            cmd_match_filter(m1, m2, distance, inclination, coalescence_time,
                sample_rate, f_low, duration, pn_order, polarization,
                snr_threshold, noise_std, asd_amplitude, seed,
                input, output, format, verbose)
        }

        Commands::Simulate {
            m1, m2, distance, inclination, coalescence_time,
            sample_rate, f_low, duration, noise_std, seed, output,
        } => {
            cmd_simulate_data(m1, m2, distance, inclination, coalescence_time,
                sample_rate, f_low, duration, noise_std, seed, output)
        }

        Commands::BatchSearch {
            m1_min, m1_max, m2_min, m2_max, n_m1, n_m2, distance,
            sample_rate, f_low, duration, polarization,
            snr_threshold, min_peak_distance, asd_amplitude, seed,
            input, output, verbose,
        } => {
            cmd_batch_search(m1_min, m1_max, m2_min, m2_max, n_m1, n_m2, distance,
                sample_rate, f_low, duration, polarization,
                snr_threshold, min_peak_distance, asd_amplitude, seed,
                input, output, verbose)
        }

        Commands::Info => {
            show_info();
            Ok(())
        }
    }
}

fn cmd_generate_waveform(
    m1: f64, m2: f64, distance: f64, inclination: f64, coalescence_time: f64,
    sample_rate: f64, f_low: f64, duration: f64, pn_order: u32,
    output: Option<PathBuf>,
) -> Result<()> {
    println!("=== Generating CBC Gravitational Wave Template ===");
    println!("Parameters: m1={:.2} Msun, m2={:.2} Msun, distance={:.1} Mpc", m1, m2, distance);
    println!("Sample rate: {:.0} Hz, Low frequency cutoff: {:.1} Hz, Duration: {:.2} s",
        sample_rate, f_low, duration);

    let start = Instant::now();

    let params = BinaryParameters::new(
        m1, m2, distance, inclination, coalescence_time, 0.0, 0.0, 0.0,
    )?;

    let generator = CBCWaveformGenerator::new(sample_rate, f_low, None, pn_order)?;
    let waveform = generator.generate(&params, duration)?;

    let elapsed = start.elapsed();
    println!("Waveform generation completed in: {:?}", elapsed);
    println!("Chirp mass: {:.3} Msun", params.chirp_mass());
    println!("Total mass: {:.3} Msun", params.total_mass());
    println!("Symmetric mass ratio: {:.6}", params.symmetric_mass_ratio());
    println!("Waveform length: {} samples", waveform.len());

    if let Some(output_path) = output {
        save_waveform(&waveform, output_path.to_str().unwrap())?;
        println!("Waveform saved to: {:?}", output_path);
    }

    Ok(())
}

fn cmd_match_filter(
    m1: f64, m2: f64, distance: f64, inclination: f64, coalescence_time: f64,
    sample_rate: f64, f_low: f64, duration: f64, pn_order: u32, polarization: f64,
    snr_threshold: f64, noise_std: Option<f64>, asd_amplitude: Option<f64>, seed: Option<u64>,
    input: Option<PathBuf>, output: Option<PathBuf>, format: OutputFormat, verbose: bool,
) -> Result<()> {
    println!("=== Matched Filter Analysis ===");
    println!("Template parameters: m1={:.2} Msun, m2={:.2} Msun", m1, m2);
    println!("Sample rate: {:.0} Hz, Duration: {:.2} s", sample_rate, duration);
    println!("SNR threshold: {:.1} sigma", snr_threshold);

    let start = Instant::now();

    let params = BinaryParameters::new(
        m1, m2, distance, inclination, coalescence_time, 0.0, 0.0, 0.0,
    )?;

    let mut pipeline = MatchedFilterPipeline::new(
        sample_rate, f_low, None, pn_order, duration,
    )?;

    let (data, _true_waveform) = if let Some(input_path) = input {
        let content = std::fs::read_to_string(&input_path)?;
        let data_values: Vec<f64> = content.lines()
            .filter(|line| !line.trim().starts_with('#'))
            .filter_map(|line| {
                line.split(',')
                    .nth(1)
                    .and_then(|val| val.trim().parse::<f64>().ok())
            })
            .collect();
        let data_array = ndarray::Array1::from(data_values);
        let generator = CBCWaveformGenerator::new(sample_rate, f_low, None, pn_order)?;
        let waveform = generator.generate(&params, duration)?;
        (data_array, waveform)
    } else {
        let noise = noise_std.unwrap_or(1e-23);
        println!("Generating simulated data, noise std: {:.2e}", noise);
        pipeiku::simulate_data(&params, sample_rate, duration, f_low, noise, seed)?
    };

    if verbose {
        println!();
        println!("Data statistics:");
        println!("  Mean: {:.6e}", mean(data.as_slice().unwrap())?);
        println!("  Std: {:.6e}", std(data.as_slice().unwrap())?);
        println!("  Min: {:.6e}", data.iter().fold(f64::INFINITY, |a, &b| a.min(b)));
        println!("  Max: {:.6e}", data.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)));
    }

    let psd = create_standard_psd(
        sample_rate,
        next_power_of_two((duration * sample_rate * 2.0) as usize),
        asd_amplitude.unwrap_or(1e-23),
        f_low,
    );

    if verbose {
        println!();
        println!("PSD information:");
        println!("  Frequency bins: {}", psd.frequencies.len());
        println!("  Frequency range: {:.2} - {:.2} Hz",
            psd.frequencies[0], psd.frequencies[psd.frequencies.len() - 1]);
    }

    pipeline.set_psd(psd.clone());

    let template = pipeline.generate_template(&params)?;

    let result = pipeline.match_filter(
        &template, data.as_slice().unwrap(), polarization, snr_threshold,
    )?;

    let elapsed = start.elapsed();
    println!();
    println!("Matched filtering completed in: {:?}", elapsed);

    println!();
    println!("=== Results ===");
    println!("Peak SNR: {:.3} sigma", result.peak_snr);
    println!("Peak time: {:.6} s", result.peak_time);
    println!("Detection status: {}", if result.detection.detected { "YES" } else { "NO" });
    println!("Confidence: {:.3}%", result.detection.confidence * 100.0);
    println!("False alarm rate: {:.3e}", result.detection.false_alarm_rate);
    println!("Significance: {:.3} sigma", result.detection.significance);

    if let Some(output_path) = output {
        match format {
            OutputFormat::Csv => {
                save_snr_timeseries(&result.times, &result.snr_series,
                    output_path.to_str().unwrap())?;
                println!();
                println!("SNR time series saved to: {:?}", output_path);
            }
            OutputFormat::Json => {
                let json_result = serde_json::json!({
                    "peak_snr": result.peak_snr,
                    "peak_time": result.peak_time,
                    "detected": result.detection.detected,
                    "confidence": result.detection.confidence,
                    "false_alarm_rate": result.detection.false_alarm_rate,
                    "significance": result.detection.significance,
                    "snr_threshold": result.detection.snr_threshold,
                    "times": result.times.to_vec(),
                    "snr": result.snr_series.to_vec(),
                });
                std::fs::write(&output_path, serde_json::to_string_pretty(&json_result)?)?;
                println!();
                println!("Results saved to: {:?}", output_path);
            }
            OutputFormat::Text => {
                let mut text = String::new();
                text.push_str("# Pipeiku Matched Filter Results\n");
                text.push_str(&format!("# Peak SNR: {:.3} sigma\n", result.peak_snr));
                text.push_str(&format!("# Peak time: {:.6} s\n", result.peak_time));
                text.push_str(&format!("# Detection: {}\n", if result.detection.detected { "YES" } else { "NO" }));
                text.push_str("# time(s), snr\n");
                for i in 0..result.times.len() {
                    text.push_str(&format!("{:.9e}, {:.9e}\n", result.times[i], result.snr_series[i]));
                }
                std::fs::write(&output_path, text)?;
                println!();
                println!("Results saved to: {:?}", output_path);
            }
        }
    } else {
        println!();
        println!("=== SNR Time Series (first 20 points) ===");
        println!("{:>12}  {:>12}", "time(s)", "SNR");
        let n_show = 20.min(result.times.len());
        for i in 0..n_show {
            println!("{:>12.6}  {:>12.3}", result.times[i], result.snr_series[i]);
        }
        if result.times.len() > n_show {
            println!("... {} total points, use --output to save full series", result.times.len());
        }
    }

    Ok(())
}

fn cmd_simulate_data(
    m1: f64, m2: f64, distance: f64, inclination: f64, coalescence_time: f64,
    sample_rate: f64, f_low: f64, duration: f64, noise_std: f64, seed: Option<u64>,
    output: Option<PathBuf>,
) -> Result<()> {
    println!("=== Generating Simulated Gravitational Wave Data ===");
    println!("Signal parameters: m1={:.2} Msun, m2={:.2} Msun, distance={:.1} Mpc", m1, m2, distance);
    println!("Noise std: {:.2e}", noise_std);
    println!("Sample rate: {:.0} Hz, Duration: {:.2} s", sample_rate, duration);

    let start = Instant::now();

    let params = BinaryParameters::new(
        m1, m2, distance, inclination, coalescence_time, 0.0, 0.0, 0.0,
    )?;

    let (data, _waveform) = pipeiku::simulate_data(
        &params, sample_rate, duration, f_low, noise_std, seed,
    )?;

    let elapsed = start.elapsed();
    println!("Data generation completed in: {:?}", elapsed);
    println!("Data points: {}", data.len());
    println!("Data mean: {:.6e}", mean(data.as_slice().unwrap())?);
    println!("Data std: {:.6e}", std(data.as_slice().unwrap())?);

    if let Some(output_path) = output {
        let mut text = String::new();
        text.push_str("# Simulated gravitational wave data\n");
        text.push_str(&format!("# m1={:.2} Msun, m2={:.2} Msun, distance={:.1} Mpc\n", m1, m2, distance));
        text.push_str(&format!("# Sample rate: {:.0} Hz, Duration: {:.2} s\n", sample_rate, duration));
        text.push_str(&format!("# Noise std: {:.2e}\n", noise_std));
        text.push_str("# time(s), strain\n");

        let dt = 1.0 / sample_rate;
        for i in 0..data.len() {
            text.push_str(&format!("{:.9e}, {:.9e}\n", i as f64 * dt, data[i]));
        }

        std::fs::write(&output_path, text)?;
        println!("Data saved to: {:?}", output_path);
    }

    Ok(())
}

fn cmd_batch_search(
    m1_min: f64, m1_max: f64, m2_min: f64, m2_max: f64, n_m1: usize, n_m2: usize,
    distance: f64, sample_rate: f64, f_low: f64, duration: f64, polarization: f64,
    snr_threshold: f64, min_peak_distance: usize, asd_amplitude: f64, seed: Option<u64>,
    input: Option<PathBuf>, output: Option<PathBuf>, _verbose: bool,
) -> Result<()> {
    println!("=== Batch Template Match Search ===");
    println!("Mass range: m1={:.1}-{:.1} Msun, m2={:.1}-{:.1} Msun", m1_min, m1_max, m2_min, m2_max);
    println!("Number of templates: {} x {} = {}", n_m1, n_m2, n_m1 * n_m2);
    println!("Sample rate: {:.0} Hz, Duration: {:.2} s", sample_rate, duration);
    println!("SNR threshold: {:.1} sigma", snr_threshold);

    let start = Instant::now();

    let (templates, mass_grid) = generate_mass_aligned_templates(
        m1_min, m1_max, m2_min, m2_max, n_m1, n_m2,
        distance, sample_rate, f_low, duration,
    )?;

    println!("Template generation completed in: {:?}", start.elapsed());

    let mut pipeline = MatchedFilterPipeline::new(
        sample_rate, f_low, None, 3, duration,
    )?;

    let data = if let Some(input_path) = input {
        let content = std::fs::read_to_string(&input_path)?;
        let data_values: Vec<f64> = content.lines()
            .filter(|line| !line.trim().starts_with('#'))
            .filter_map(|line| {
                line.split(',')
                    .nth(1)
                    .and_then(|val| val.trim().parse::<f64>().ok())
            })
            .collect();
        ndarray::Array1::from(data_values)
    } else {
        let true_params = BinaryParameters::new(
            (m1_min + m1_max) / 2.0,
            (m2_min + m2_max) / 2.0,
            distance,
            std::f64::consts::PI / 2.0,
            duration / 2.0,
            0.0, 0.0, 0.0,
        )?;
        let (d, _) = pipeiku::simulate_data(&true_params, sample_rate, duration, f_low, 1e-23, seed)?;
        println!();
        println!("Searching with simulated data, injected signal:");
        println!("  m1={:.2} Msun, m2={:.2} Msun",
            true_params.m1, true_params.m2);
        d
    };

    let psd = create_standard_psd(
        sample_rate,
        next_power_of_two((duration * sample_rate * 2.0) as usize),
        asd_amplitude,
        f_low,
    );
    pipeline.set_psd(psd);

    let search_start = Instant::now();
    let (_snr_matrix, candidates) = pipeline.batch_match_filter(
        &templates, data.as_slice().unwrap(), &mass_grid,
        polarization, snr_threshold, min_peak_distance,
    )?;
    let search_elapsed = search_start.elapsed();

    println!();
    println!("Search completed in: {:?}", search_elapsed);
    println!("Total time: {:?}", start.elapsed());

    println!();
    println!("=== Event Candidates ({}) ===", candidates.len());
    if candidates.is_empty() {
        println!("  No candidates found above threshold");
    } else {
        println!("  {:>4}  {:>10}  {:>10}  {:>10}  {:>12}  {:>10}",
            "#", "Peak SNR", "Time(s)", "m1(Msun)", "m2(Msun)", "Significance");
        for (i, c) in candidates.iter().take(10).enumerate() {
            println!("  {:>4}  {:>10.3}  {:>10.6}  {:>10.2}  {:>10.2}  {:>10.3}",
                i + 1, c.peak_snr, c.peak_time, c.m1, c.m2, c.significance);
        }
        if candidates.len() > 10 {
            println!("  ... {} total candidates", candidates.len());
        }
    }

    if let Some(output_path) = output {
        let mass_grid_vec: Vec<Vec<f64>> = mass_grid
            .rows()
            .into_iter()
            .map(|row| row.to_vec())
            .collect();
        let json_result = serde_json::json!({
            "n_templates": templates.len(),
            "mass_grid": mass_grid_vec,
            "snr_threshold": snr_threshold,
            "n_candidates": candidates.len(),
            "candidates": candidates.iter().map(|c| {
                serde_json::json!({
                    "peak_snr": c.peak_snr,
                    "peak_time": c.peak_time,
                    "template_index": c.template_index,
                    "m1": c.m1,
                    "m2": c.m2,
                    "significance": c.significance,
                })
            }).collect::<Vec<_>>(),
            "search_time_s": search_elapsed.as_secs_f64(),
        });
        std::fs::write(&output_path, serde_json::to_string_pretty(&json_result)?)?;
        println!();
        println!("Search results saved to: {:?}", output_path);
    }

    Ok(())
}

fn show_info() {
    println!("=== Pipeiku - Gravitational Wave Template Matching Library ===");
    println!();
    println!("Version: {}", env!("CARGO_PKG_VERSION"));
    println!("Description: {}", env!("CARGO_PKG_DESCRIPTION"));
    println!();
    println!("Available subcommands:");
    println!("  generate     - Generate CBC gravitational wave template waveform");
    println!("  match-filter - Perform matched filtering on data stream");
    println!("  simulate     - Generate simulated data (signal + noise)");
    println!("  batch-search - Search data with template bank");
    println!("  info         - Show this information");
    println!();
    println!("Examples:");
    println!("  pipeiku generate --m1 10 --m2 10 --output template.json");
    println!("  pipeiku match-filter --m1 10 --m2 10 --verbose --output snr.csv");
    println!("  pipeiku simulate --m1 15 --m2 15 --noise-std 1e-23 --output data.txt");
    println!("  pipeiku batch-search --m1-min 5 --m1-max 20 --n-m1 10 --n-m2 10");
    println!();
    println!("Use -h or --help for detailed parameters of each subcommand");
}
