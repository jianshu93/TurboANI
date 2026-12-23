use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result, ensure};
use clap::{Arg, ArgAction, ArgGroup, Command};
use indicatif::{ProgressBar, ProgressStyle};
use turboani::anib::{
    AniConfig, PairComparison, compare_pair, write_alignment_rows, write_blast_tabular,
    write_legacy_tab, write_results,
};
use turboani::read_path_list;

fn cli_command() -> Command {
    let command = Command::new("anib")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Alignment-based ANI with in-process LOSAT (BLASTN task)")
        .arg(
            Arg::new("query")
                .short('q')
                .visible_short_alias('1')
                .long("query")
                .visible_alias("seq1")
                .help("Single query genome FASTA path")
                .value_name("QUERY")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("query-list")
                .long("ql")
                .alias("queryList")
                .help("Text file containing one query genome path per line; alone, it is reused as the reference list and upper-triangle mode is automatic")
                .value_name("QUERY_LIST")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .group(
            ArgGroup::new("query-input")
                .args(["query", "query-list"])
                .multiple(false),
        )
        .arg(
            Arg::new("reference")
                .short('r')
                .visible_short_alias('2')
                .long("ref")
                .visible_alias("seq2")
                .help("Single reference genome FASTA path")
                .value_name("REFERENCE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("reference-list")
                .long("rl")
                .alias("refList")
                .help("Text file containing one reference genome path per line; alone, it is reused as the query list and upper-triangle mode is automatic")
                .value_name("REFERENCE_LIST")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .group(
            ArgGroup::new("reference-input")
                .args(["reference", "reference-list"])
                .multiple(false),
        )
        .arg(
            Arg::new("output")
                .short('o')
                .long("output")
                .help("Output ANI table")
                .value_name("OUTPUT")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("legacy-tab")
                .short('T')
                .long("tab")
                .help("Write the four-column ANIb result (single-pair mode only)")
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("triangle")
                .long("triangle")
                .help("For identical ordered --ql and --rl lists, compute only query-index < reference-index pairs; automatic when only one list is supplied")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("window")
                .short('w')
                .long("win")
                .help("Query fragment window length")
                .value_name("BASES")
                .default_value("1000")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("step")
                .short('s')
                .long("step")
                .help("Step between query fragment starts")
                .value_name("BASES")
                .default_value("200")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("min-alignment-length")
                .short('l')
                .long("len")
                .help("Minimum LOSAT alignment length")
                .value_name("BASES")
                .default_value("700")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("min-identity")
                .short('i')
                .long("id")
                .help("Minimum LOSAT alignment identity percentage")
                .value_name("PERCENT")
                .default_value("70")
                .value_parser(clap::value_parser!(f64)),
        )
        .arg(
            Arg::new("min-hits")
                .short('n')
                .long("hits")
                .help("Minimum reciprocal fragment hits required for ANI")
                .value_name("HITS")
                .default_value("50")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("no-correction")
                .short('N')
                .long("nocorrection")
                .help("Disable the Enveomics identity correction")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("min-actg")
                .long("min-actg")
                .help("Minimum A/C/T/G/N fraction in each input genome")
                .value_name("FRACTION")
                .default_value("0.95")
                .value_parser(clap::value_parser!(f64)),
        )
        .arg(
            Arg::new("threads")
                .short('t')
                .long("threads")
                .help("Number of threads. Defaults to all logical CPU cores")
                .value_name("THREADS")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("decimals")
                .short('d')
                .long("dec")
                .help("Decimal places in ANI output")
                .value_name("DECIMALS")
                .default_value("2")
                .value_parser(clap::value_parser!(usize)),
        )
        .arg(
            Arg::new("alignments-out")
                .long("alignments-out")
                .help("Write reciprocal alignment rows (single-pair mode only)")
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("blast-out")
                .long("blast-out")
                .help("Write reciprocal forward BLAST tabular rows (single-pair mode only)")
                .value_name("FILE")
                .value_parser(clap::value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("no-progress")
                .long("no-progress")
                .help("Disable progress bars")
                .action(ArgAction::SetTrue),
        );

    add_visualize_arg(command)
}

#[cfg(feature = "visual")]
fn add_visualize_arg(command: Command) -> Command {
    command.arg(
        Arg::new("visualize")
            .long("visualize")
            .visible_alias("visualization")
            .help("Write TurboANI-style single-pair homology-map plots")
            .value_name("PDF")
            .value_parser(clap::value_parser!(PathBuf)),
    )
}

#[cfg(not(feature = "visual"))]
fn add_visualize_arg(command: Command) -> Command {
    command
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SingleListSource {
    Query,
    Reference,
}

fn single_list_source(
    query: Option<&PathBuf>,
    query_list: Option<&PathBuf>,
    reference: Option<&PathBuf>,
    reference_list: Option<&PathBuf>,
) -> Result<Option<SingleListSource>> {
    let has_query = query.is_some() || query_list.is_some();
    let has_reference = reference.is_some() || reference_list.is_some();
    match (has_query, has_reference) {
        (true, true) => Ok(None),
        (false, false) => anyhow::bail!("provide at least one query or reference input"),
        (true, false) if query_list.is_some() => Ok(Some(SingleListSource::Query)),
        (false, true) if reference_list.is_some() => Ok(Some(SingleListSource::Reference)),
        (true, false) => anyhow::bail!(
            "a single -q/--query genome requires -r/--ref or --rl; use --ql for automatic all-versus-all triangle mode"
        ),
        (false, true) => anyhow::bail!(
            "a single -r/--ref genome requires -q/--query or --ql; use --rl for automatic all-versus-all triangle mode"
        ),
    }
}

fn input_paths(single: Option<&PathBuf>, list: Option<&PathBuf>) -> Result<Vec<PathBuf>> {
    if let Some(path) = single {
        Ok(vec![path.clone()])
    } else if let Some(path) = list {
        read_path_list(path)
    } else {
        anyhow::bail!("missing genome input")
    }
}

fn progress_bar(enabled: bool, length: usize) -> ProgressBar {
    if !enabled {
        return ProgressBar::hidden();
    }
    let progress = ProgressBar::new(length as u64);
    progress.set_style(
        ProgressStyle::with_template("[{elapsed_precise}] {wide_bar} {pos}/{len}")
            .expect("valid progress template")
            .progress_chars("##-"),
    );
    progress
}

fn print_single_pair(comparison: &PairComparison, decimals: usize, min_hits: usize) {
    for (index, summary) in comparison.one_way.iter().enumerate() {
        if let Some(summary) = summary.filter(|summary| summary.fragments >= min_hits) {
            println!(
                "! One-way ANI {}: {:.*}% (SD: {:.*}%), from {} fragments.",
                index + 1,
                decimals,
                summary.ani,
                decimals,
                summary.standard_deviation,
                summary.fragments
            );
        } else {
            println!(
                "Insufficient hits to estimate one-way ANI: {}.",
                summary.map_or(0, |summary| summary.fragments)
            );
        }
    }
    if let Some(result) = &comparison.result {
        println!(
            "! Two-way ANI  : {:.*}% (SD: {:.*}%), from {} fragments.",
            decimals, result.ani, decimals, result.standard_deviation, result.reciprocal_fragments
        );
    } else {
        println!(
            "Insufficient hits to estimate two-way ANI: {}",
            comparison.reciprocal_fragments
        );
    }
}

fn compare_pairs(
    pair_indices: &[(usize, usize)],
    query_paths: &[PathBuf],
    reference_paths: &[PathBuf],
    config: &AniConfig,
    threads: usize,
    progress: &ProgressBar,
) -> Result<Vec<PairComparison>> {
    if pair_indices.len() == 1 {
        let (query_index, reference_index) = pair_indices[0];
        let comparison = compare_pair(
            &query_paths[query_index],
            &reference_paths[reference_index],
            config,
            threads,
        )?;
        progress.inc(1);
        return Ok(vec![comparison]);
    }

    let next = AtomicUsize::new(0);
    let worker_count = threads.min(pair_indices.len());
    let (sender, receiver) = mpsc::channel::<(usize, Result<PairComparison>)>();

    thread::scope(|scope| -> Result<Vec<PairComparison>> {
        for _ in 0..worker_count {
            let sender = sender.clone();
            let next = &next;
            scope.spawn(move || {
                loop {
                    let pair_index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(query_index, reference_index)) = pair_indices.get(pair_index) else {
                        break;
                    };
                    let result = compare_pair(
                        &query_paths[query_index],
                        &reference_paths[reference_index],
                        config,
                        1,
                    );
                    let result = result.map(|mut comparison| {
                        if let Some(result) = &mut comparison.result {
                            result.mappings = Vec::new();
                            result.reciprocal_rows = Vec::new();
                        }
                        comparison
                    });
                    if sender.send((pair_index, result)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);

        let mut ordered = (0..pair_indices.len()).map(|_| None).collect::<Vec<_>>();
        for _ in 0..pair_indices.len() {
            let (pair_index, comparison) = receiver
                .recv()
                .context("a list-comparison worker stopped unexpectedly")?;
            ordered[pair_index] = Some(comparison?);
            progress.inc(1);
        }
        ordered
            .into_iter()
            .map(|comparison| comparison.context("missing pair-comparison result"))
            .collect()
    })
}

fn main() -> Result<()> {
    let m = cli_command().get_matches();
    let query = m.get_one::<PathBuf>("query").cloned();
    let query_list = m.get_one::<PathBuf>("query-list").cloned();
    let reference = m.get_one::<PathBuf>("reference").cloned();
    let reference_list = m.get_one::<PathBuf>("reference-list").cloned();
    let output = m.get_one::<PathBuf>("output").cloned();
    let legacy_tab = m.get_one::<PathBuf>("legacy-tab").cloned();
    let triangle_requested = m.get_flag("triangle");
    let window = *m.get_one::<usize>("window").unwrap();
    let step = *m.get_one::<usize>("step").unwrap();
    let min_alignment_length = *m.get_one::<usize>("min-alignment-length").unwrap();
    let min_identity = *m.get_one::<f64>("min-identity").unwrap();
    let min_hits = *m.get_one::<usize>("min-hits").unwrap();
    let no_correction = m.get_flag("no-correction");
    let min_actg = *m.get_one::<f64>("min-actg").unwrap();
    let threads = m
        .get_one::<usize>("threads")
        .copied()
        .unwrap_or_else(num_cpus::get)
        .max(1);
    let decimals = *m.get_one::<usize>("decimals").unwrap();
    let alignments_out = m.get_one::<PathBuf>("alignments-out").cloned();
    let blast_out = m.get_one::<PathBuf>("blast-out").cloned();
    let no_progress = m.get_flag("no-progress");
    #[cfg(feature = "visual")]
    let visualize = m.get_one::<PathBuf>("visualize").cloned();

    let config = AniConfig {
        window,
        step,
        min_alignment_length,
        min_identity,
        min_hits,
        correct_identity: !no_correction,
        min_actg,
    };
    config.validate()?;

    let single_list = single_list_source(
        query.as_ref(),
        query_list.as_ref(),
        reference.as_ref(),
        reference_list.as_ref(),
    )?;
    let triangle = triangle_requested || single_list.is_some();
    let (query_paths, reference_paths) = match single_list {
        Some(SingleListSource::Query) => {
            let paths = read_path_list(query_list.as_ref().unwrap())?;
            (paths.clone(), paths)
        }
        Some(SingleListSource::Reference) => {
            let paths = read_path_list(reference_list.as_ref().unwrap())?;
            (paths.clone(), paths)
        }
        None => (
            input_paths(query.as_ref(), query_list.as_ref())?,
            input_paths(reference.as_ref(), reference_list.as_ref())?,
        ),
    };

    if triangle {
        ensure!(
            single_list.is_some() || (query_list.is_some() && reference_list.is_some()),
            "--triangle requires list input"
        );
        ensure!(
            query_paths == reference_paths,
            "--triangle requires identical query and reference lists in the same order"
        );
    }

    let pair_indices = if triangle {
        (0..query_paths.len())
            .flat_map(|query| {
                (query + 1..reference_paths.len()).map(move |reference| (query, reference))
            })
            .collect::<Vec<_>>()
    } else {
        (0..query_paths.len())
            .flat_map(|query| (0..reference_paths.len()).map(move |reference| (query, reference)))
            .collect::<Vec<_>>()
    };
    ensure!(!pair_indices.is_empty(), "no genome pairs were selected");

    let single_pair = pair_indices.len() == 1;
    ensure!(
        output.is_some() || legacy_tab.is_some(),
        "provide -o/--output or, in single-pair mode, -T/--tab"
    );
    if !single_pair {
        ensure!(
            alignments_out.is_none() && blast_out.is_none() && legacy_tab.is_none(),
            "-T/--tab, --alignments-out, and --blast-out only support single-pair mode"
        );
        ensure!(output.is_some(), "list mode requires -o/--output");
    }
    #[cfg(feature = "visual")]
    if visualize.is_some() {
        ensure!(single_pair, "--visualize only supports single-pair mode");
    }

    let progress = progress_bar(!no_progress, pair_indices.len());
    let comparisons = compare_pairs(
        &pair_indices,
        &query_paths,
        &reference_paths,
        &config,
        threads,
        &progress,
    )?;
    progress.finish_and_clear();

    if single_pair {
        print_single_pair(&comparisons[0], decimals, min_hits);
    }
    let results = comparisons
        .into_iter()
        .filter_map(|comparison| comparison.result)
        .collect::<Vec<_>>();
    if let Some(path) = &output {
        write_results(path, &results, decimals)?;
    }

    if let Some(result) = results.first() {
        if let Some(path) = &legacy_tab {
            write_legacy_tab(path, result, decimals)?;
        }
        if let Some(path) = &alignments_out {
            write_alignment_rows(path, result)?;
        }
        if let Some(path) = &blast_out {
            write_blast_tabular(path, result)?;
        }
        #[cfg(feature = "visual")]
        if let Some(path) = &visualize {
            turboani::plot::write_anib_visualization_pdf(result, path)?;
        }
    } else {
        #[cfg(feature = "visual")]
        ensure!(
            visualize.is_none(),
            "cannot visualize a pair with insufficient reciprocal hits"
        );
    }

    Ok(())
}
