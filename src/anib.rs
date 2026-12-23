//! Reciprocal-fragment ANIb, adapted from https://github.com/jianshu93/ANIb.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use flate2::read::GzDecoder;
use losat::api::{Inputs, Program, Role, read_fasta, run_collect, validate};

#[derive(Debug, Clone)]
pub struct AniConfig {
    pub window: usize,
    pub step: usize,
    pub min_alignment_length: usize,
    pub min_identity: f64,
    pub min_hits: usize,
    pub correct_identity: bool,
    pub min_actg: f64,
}

impl Default for AniConfig {
    fn default() -> Self {
        Self {
            window: 1000,
            step: 200,
            min_alignment_length: 700,
            min_identity: 70.0,
            min_hits: 50,
            correct_identity: true,
            min_actg: 0.95,
        }
    }
}

impl AniConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.window > 0, "window size must be positive");
        ensure!(self.step > 0, "step size must be positive");
        ensure!(
            self.step <= self.window,
            "step size must be smaller than window size"
        );
        ensure!(
            self.min_alignment_length > 0,
            "minimum alignment length must be positive"
        );
        ensure!(
            (0.0..=100.0).contains(&self.min_identity),
            "minimum identity must be between 0 and 100"
        );
        ensure!(
            (0.0..=1.0).contains(&self.min_actg),
            "minimum ACTGN fraction must be between 0 and 1"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DirectionSummary {
    pub ani: f64,
    pub standard_deviation: f64,
    pub fragments: usize,
}

#[derive(Debug, Clone)]
pub struct AlignmentRow {
    pub corrected_identity: f64,
    pub length: String,
    pub mismatch: String,
    pub gap_open: String,
    pub evalue: String,
    pub bit_score: String,
}

#[derive(Debug, Clone)]
pub struct Mapping {
    pub query_fragment: usize,
    pub reference_fragment: usize,
    pub query_contig: String,
    pub reference_contig: String,
    pub query_contig_start: usize,
    pub query_contig_end: usize,
    pub reference_contig_start: usize,
    pub reference_contig_end: usize,
    pub query_start: usize,
    pub query_end: usize,
    pub reference_start: usize,
    pub reference_end: usize,
    pub identity: f64,
    pub blast_tabular_row: String,
}

#[derive(Debug, Clone)]
pub struct AniResult {
    pub query: PathBuf,
    pub reference: PathBuf,
    pub ani: f64,
    pub standard_deviation: f64,
    pub reciprocal_fragments: usize,
    pub smallest_fragment_count: usize,
    pub query_fragment_count: usize,
    pub query_genome_length: usize,
    pub reference_genome_length: usize,
    pub mappings: Vec<Mapping>,
    pub reciprocal_rows: Vec<AlignmentRow>,
}

#[derive(Debug, Clone)]
pub struct PairComparison {
    pub query: PathBuf,
    pub reference: PathBuf,
    pub one_way: [Option<DirectionSummary>; 2],
    pub reciprocal_fragments: usize,
    pub smallest_fragment_count: usize,
    pub result: Option<AniResult>,
}

#[derive(Debug, Clone)]
struct FragmentMeta {
    contig: String,
    contig_start: usize,
    global_start: usize,
}

struct Fragments {
    fasta: Vec<u8>,
    metadata: Vec<FragmentMeta>,
    genome_length: usize,
}

impl Fragments {
    fn count(&self) -> usize {
        self.metadata.len()
    }
}

#[derive(Debug, Clone)]
struct AcceptedHit {
    query: usize,
    subject: usize,
    corrected_identity: f64,
    query_start: usize,
    query_end: usize,
    subject_start: usize,
    subject_end: usize,
    length: String,
    mismatch: String,
    gap_open: String,
    evalue: String,
    bit_score: String,
    tabular_row: String,
}

#[derive(Default)]
struct Direction {
    hits: Vec<AcceptedHit>,
    identity_sum: f64,
    identity_square_sum: f64,
}

impl Direction {
    fn summary(&self) -> Option<DirectionSummary> {
        let fragments = self.hits.len();
        if fragments == 0 {
            return None;
        }
        let ani = self.identity_sum / fragments as f64;
        let variance = self.identity_square_sum / fragments as f64 - ani * ani;
        Some(DirectionSummary {
            ani,
            standard_deviation: variance.max(0.0).sqrt(),
            fragments,
        })
    }
}

fn read_sequence_file(path: &Path) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if path.extension().is_some_and(|extension| extension == "gz") {
        let mut decoded = Vec::new();
        GzDecoder::new(bytes.as_slice())
            .read_to_end(&mut decoded)
            .with_context(|| format!("failed to decompress {}", path.display()))?;
        Ok(decoded)
    } else {
        Ok(bytes)
    }
}

fn fasta_header_name(line: &[u8], fallback: usize) -> String {
    let name = line
        .get(1..)
        .unwrap_or_default()
        .split(|byte| byte.is_ascii_whitespace())
        .next()
        .unwrap_or_default();
    if name.is_empty() {
        format!("contig_{fallback}")
    } else {
        String::from_utf8_lossy(name).into_owned()
    }
}

fn emit_contig_windows(
    sequence: &[u8],
    contig: &str,
    global_offset: usize,
    config: &AniConfig,
    fasta: &mut Vec<u8>,
    metadata: &mut Vec<FragmentMeta>,
) {
    let mut start = 0usize;
    while sequence.len().saturating_sub(start) > config.window {
        let fragment = &sequence[start..start + config.window];
        if !fragment.iter().all(|base| *base == b'N') {
            let fragment_id = metadata.len() + 1;
            writeln!(fasta, ">{fragment_id}").expect("writing to Vec cannot fail");
            fasta.extend_from_slice(fragment);
            fasta.push(b'\n');
            metadata.push(FragmentMeta {
                contig: contig.to_owned(),
                contig_start: start,
                global_start: global_offset + start,
            });
        }
        start += config.step;
    }
}

fn fragment_fasta(input: &[u8], config: &AniConfig) -> Result<Fragments> {
    let mut fasta = Vec::new();
    let mut metadata = Vec::new();
    let mut sequence = Vec::new();
    let mut contig = "contig_1".to_owned();
    let mut contig_index = 0usize;
    let mut global_offset = 0usize;
    let mut sequence_length = 0usize;
    let mut actgn_count = 0usize;

    for line in input.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.starts_with(b">") {
            emit_contig_windows(
                &sequence,
                &contig,
                global_offset,
                config,
                &mut fasta,
                &mut metadata,
            );
            global_offset += sequence.len();
            sequence.clear();
            contig_index += 1;
            contig = fasta_header_name(line, contig_index);
            continue;
        }
        for &byte in line {
            if byte.is_ascii_alphabetic() {
                sequence.push(byte);
                sequence_length += 1;
                if matches!(
                    byte,
                    b'A' | b'C' | b'T' | b'G' | b'N' | b'a' | b'c' | b't' | b'g' | b'n'
                ) {
                    actgn_count += 1;
                }
            }
        }
    }
    emit_contig_windows(
        &sequence,
        &contig,
        global_offset,
        config,
        &mut fasta,
        &mut metadata,
    );

    ensure!(
        sequence_length > 0,
        "input FASTA contains no sequence letters"
    );
    let actgn_fraction = actgn_count as f64 / sequence_length as f64;
    ensure!(
        actgn_fraction >= config.min_actg,
        "input sequences appear to be proteins (ACTGN fraction: {:.2}%)",
        actgn_fraction * 100.0
    );

    Ok(Fragments {
        fasta,
        metadata,
        genome_length: sequence_length,
    })
}

fn parse_direction(report: &[u8], query_count: usize, config: &AniConfig) -> Result<Direction> {
    let mut seen = vec![false; query_count + 1];
    let mut direction = Direction::default();

    for line in report.split(|byte| *byte == b'\n') {
        if line.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(line)?;
        let fields = text.split('\t').collect::<Vec<_>>();
        ensure!(fields.len() >= 12, "malformed BLAST tabular row: {text}");
        let query: usize = fields[0].parse()?;
        let subject: usize = fields[1].parse()?;
        let raw_identity: f64 = fields[2].parse()?;
        let alignment_length: usize = fields[3].parse()?;
        if query == 0
            || query >= seen.len()
            || seen[query]
            || alignment_length < config.min_alignment_length
            || raw_identity < config.min_identity
        {
            continue;
        }

        seen[query] = true;
        let corrected_identity =
            100.0 - (100.0 - raw_identity) / if config.correct_identity { 0.8621 } else { 1.0 };
        direction.identity_sum += corrected_identity;
        direction.identity_square_sum += corrected_identity * corrected_identity;
        direction.hits.push(AcceptedHit {
            query,
            subject,
            corrected_identity,
            query_start: fields[6].parse()?,
            query_end: fields[7].parse()?,
            subject_start: fields[8].parse()?,
            subject_end: fields[9].parse()?,
            length: fields[3].to_owned(),
            mismatch: fields[4].to_owned(),
            gap_open: fields[5].to_owned(),
            evalue: fields[10].to_owned(),
            bit_score: fields[11].to_owned(),
            tabular_row: text.to_owned(),
        });
    }

    Ok(direction)
}

fn run_search(
    query_fasta: &[u8],
    subject_fasta: &[u8],
    threads: usize,
    query_name: &str,
    subject_name: &str,
) -> Result<Vec<u8>> {
    let query = read_fasta(Program::Blastn, Role::Query, query_fasta)?;
    let subject = read_fasta(Program::Blastn, Role::Subject, subject_fasta)?;
    let threads = threads.to_string();
    let options = search_options(threads.as_str());
    let search = validate(Program::Blastn, &options)?;
    let inputs = Inputs::new(&query, &subject).named(query_name, subject_name);
    let outcome = run_collect(&search, inputs, &["6"])?;
    if !outcome.diagnostics.is_empty() {
        std::io::stderr().write_all(&outcome.diagnostics)?;
    }
    Ok(outcome.reports[0].bytes.clone())
}

fn search_options(threads: &str) -> [&str; 8] {
    [
        "-task",
        "blastn",
        "-dust",
        "no",
        "-max_target_seqs",
        "1",
        "-num_threads",
        threads,
    ]
}

fn alignment_interval(fragment: &FragmentMeta, start: usize, end: usize) -> (usize, usize) {
    if start <= end {
        (
            fragment.global_start + start.saturating_sub(1),
            fragment.global_start + end,
        )
    } else {
        (
            fragment.global_start + start,
            fragment.global_start + end.saturating_sub(1),
        )
    }
}

fn contig_interval(start: usize, end: usize) -> (usize, usize) {
    if start <= end {
        (start.saturating_sub(1), end)
    } else {
        (start, end.saturating_sub(1))
    }
}

fn mapping_from_hit(
    hit: &AcceptedHit,
    query_fragments: &Fragments,
    reference_fragments: &Fragments,
) -> Result<Mapping> {
    let query_fragment = query_fragments
        .metadata
        .get(hit.query.saturating_sub(1))
        .ok_or_else(|| anyhow!("query fragment {} is out of range", hit.query))?;
    let reference_fragment = reference_fragments
        .metadata
        .get(hit.subject.saturating_sub(1))
        .ok_or_else(|| anyhow!("reference fragment {} is out of range", hit.subject))?;
    let (query_start, query_end) =
        alignment_interval(query_fragment, hit.query_start, hit.query_end);
    let (reference_start, reference_end) =
        alignment_interval(reference_fragment, hit.subject_start, hit.subject_end);
    let (query_local_start, query_local_end) = contig_interval(hit.query_start, hit.query_end);
    let (reference_local_start, reference_local_end) =
        contig_interval(hit.subject_start, hit.subject_end);

    Ok(Mapping {
        query_fragment: hit.query,
        reference_fragment: hit.subject,
        query_contig: query_fragment.contig.clone(),
        reference_contig: reference_fragment.contig.clone(),
        query_contig_start: query_fragment.contig_start + query_local_start,
        query_contig_end: query_fragment.contig_start + query_local_end,
        reference_contig_start: reference_fragment.contig_start + reference_local_start,
        reference_contig_end: reference_fragment.contig_start + reference_local_end,
        query_start,
        query_end,
        reference_start,
        reference_end,
        identity: hit.corrected_identity,
        blast_tabular_row: hit.tabular_row.clone(),
    })
}

pub fn compare_pair(
    query_path: impl AsRef<Path>,
    reference_path: impl AsRef<Path>,
    config: &AniConfig,
    threads: usize,
) -> Result<PairComparison> {
    config.validate()?;
    ensure!(threads > 0, "threads must be at least 1");
    let query_path = query_path.as_ref();
    let reference_path = reference_path.as_ref();
    let query_fragments = fragment_fasta(&read_sequence_file(query_path)?, config)
        .with_context(|| format!("failed to fragment {}", query_path.display()))?;
    let reference_fragments = fragment_fasta(&read_sequence_file(reference_path)?, config)
        .with_context(|| format!("failed to fragment {}", reference_path.display()))?;
    let smallest_fragment_count = query_fragments.count().min(reference_fragments.count());

    let query_name = query_path.to_string_lossy();
    let reference_name = reference_path.to_string_lossy();
    let report1 = run_search(
        &query_fragments.fasta,
        &reference_fragments.fasta,
        threads,
        &query_name,
        &reference_name,
    )?;
    let direction1 = parse_direction(&report1, query_fragments.count(), config)?;
    let report2 = run_search(
        &reference_fragments.fasta,
        &query_fragments.fasta,
        threads,
        &reference_name,
        &query_name,
    )?;
    let direction2 = parse_direction(&report2, reference_fragments.count(), config)?;

    let mut first_hits = vec![None; query_fragments.count() + 1];
    let mut reciprocal = vec![None; query_fragments.count() + 1];
    for (index, hit) in direction1.hits.iter().enumerate() {
        first_hits[hit.query] = Some(index);
        reciprocal[hit.query] = Some(hit.subject);
    }

    let mut identity_sum = 0.0;
    let mut identity_square_sum = 0.0;
    let mut mappings = Vec::new();
    let mut reciprocal_rows = Vec::new();
    for reverse_hit in &direction2.hits {
        if reciprocal.get(reverse_hit.subject).copied().flatten() != Some(reverse_hit.query) {
            continue;
        }
        identity_sum += reverse_hit.corrected_identity;
        identity_square_sum += reverse_hit.corrected_identity * reverse_hit.corrected_identity;
        reciprocal_rows.push(AlignmentRow {
            corrected_identity: reverse_hit.corrected_identity,
            length: reverse_hit.length.clone(),
            mismatch: reverse_hit.mismatch.clone(),
            gap_open: reverse_hit.gap_open.clone(),
            evalue: reverse_hit.evalue.clone(),
            bit_score: reverse_hit.bit_score.clone(),
        });
        if let Some(forward_index) = first_hits.get(reverse_hit.subject).copied().flatten() {
            mappings.push(mapping_from_hit(
                &direction1.hits[forward_index],
                &query_fragments,
                &reference_fragments,
            )?);
        }
    }

    let reciprocal_fragments = reciprocal_rows.len();
    let result = if reciprocal_fragments == 0 || reciprocal_fragments < config.min_hits {
        None
    } else {
        let ani = identity_sum / reciprocal_fragments as f64;
        let variance = identity_square_sum / reciprocal_fragments as f64 - ani * ani;
        Some(AniResult {
            query: query_path.to_path_buf(),
            reference: reference_path.to_path_buf(),
            ani,
            standard_deviation: variance.max(0.0).sqrt(),
            reciprocal_fragments,
            smallest_fragment_count,
            query_fragment_count: query_fragments.count(),
            query_genome_length: query_fragments.genome_length,
            reference_genome_length: reference_fragments.genome_length,
            mappings,
            reciprocal_rows,
        })
    };

    Ok(PairComparison {
        query: query_path.to_path_buf(),
        reference: reference_path.to_path_buf(),
        one_way: [direction1.summary(), direction2.summary()],
        reciprocal_fragments,
        smallest_fragment_count,
        result,
    })
}

pub fn write_results(path: impl AsRef<Path>, results: &[AniResult], decimals: usize) -> Result<()> {
    let path = path.as_ref();
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut output = std::io::BufWriter::new(file);
    for result in results {
        writeln!(
            output,
            "{}\t{}\t{:.*}\t{:.*}\t{}\t{}",
            result.query.display(),
            result.reference.display(),
            decimals,
            result.ani,
            decimals,
            result.standard_deviation,
            result.reciprocal_fragments,
            result.smallest_fragment_count
        )?;
    }
    Ok(())
}

pub fn write_legacy_tab(path: impl AsRef<Path>, result: &AniResult, decimals: usize) -> Result<()> {
    let path = path.as_ref();
    let mut output =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    writeln!(
        output,
        "{:.*}\t{:.*}\t{}\t{}",
        decimals,
        result.ani,
        decimals,
        result.standard_deviation,
        result.reciprocal_fragments,
        result.smallest_fragment_count
    )?;
    Ok(())
}

pub fn write_alignment_rows(path: impl AsRef<Path>, result: &AniResult) -> Result<()> {
    let path = path.as_ref();
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut output = std::io::BufWriter::new(file);
    writeln!(
        output,
        "identity\taln.len\tmismatch\tgap.open\tevalue\tbitscore"
    )?;
    for row in &result.reciprocal_rows {
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}",
            ruby_float_string(row.corrected_identity),
            row.length,
            row.mismatch,
            row.gap_open,
            row.evalue,
            row.bit_score
        )?;
    }
    Ok(())
}

fn ruby_float_string(value: f64) -> String {
    let mut text = value.to_string();
    if value.is_finite() && !text.contains(['.', 'e', 'E']) {
        text.push_str(".0");
    }
    text
}

pub fn write_mapping_data(path: impl AsRef<Path>, result: &AniResult) -> Result<()> {
    let path = path.as_ref();
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut output = std::io::BufWriter::new(file);
    writeln!(
        output,
        "query\treference\tquery_fragment\treference_fragment\tquery_contig\tquery_contig_start\tquery_contig_end\treference_contig\treference_contig_start\treference_contig_end\tquery_start\tquery_end\treference_start\treference_end\tidentity"
    )?;
    for mapping in &result.mappings {
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}",
            result.query.display(),
            result.reference.display(),
            mapping.query_fragment,
            mapping.reference_fragment,
            mapping.query_contig,
            mapping.query_contig_start,
            mapping.query_contig_end,
            mapping.reference_contig,
            mapping.reference_contig_start,
            mapping.reference_contig_end,
            mapping.query_start,
            mapping.query_end,
            mapping.reference_start,
            mapping.reference_end,
            mapping.identity
        )?;
    }
    Ok(())
}

pub fn write_blast_tabular(path: impl AsRef<Path>, result: &AniResult) -> Result<()> {
    let path = path.as_ref();
    let file =
        fs::File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut output = std::io::BufWriter::new(file);
    writeln!(
        output,
        "qseqid\tsseqid\tpident\tlength\tmismatch\tgapopen\tqstart\tqend\tsstart\tsend\tevalue\tbitscore"
    )?;
    for mapping in &result.mappings {
        writeln!(output, "{}", mapping.blast_tabular_row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_count_matches_enveomics_strict_window_end_rule() -> Result<()> {
        let input = b">a\nACGTACGTACGT\n";
        let config = AniConfig {
            window: 4,
            step: 2,
            min_alignment_length: 1,
            min_hits: 1,
            ..AniConfig::default()
        };
        let fragments = fragment_fasta(input, &config)?;
        assert_eq!(fragments.count(), 4);
        assert_eq!(fragments.metadata[3].contig_start, 6);
        Ok(())
    }

    #[test]
    fn reverse_alignment_preserves_plot_orientation() {
        let fragment = FragmentMeta {
            contig: "x".to_owned(),
            contig_start: 0,
            global_start: 100,
        };
        assert_eq!(alignment_interval(&fragment, 900, 101), (1000, 200));
    }

    #[test]
    fn search_always_uses_traditional_blastn_task() {
        let options = search_options("4");
        assert_eq!(&options[..2], &["-task", "blastn"]);
        assert_eq!(&options[6..], &["-num_threads", "4"]);
    }
}
