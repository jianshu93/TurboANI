use std::time::Instant;

use anyhow::Result;

use crate::candidate_window::L1Candidate;
use crate::simd_minimizer::{Minimizer, MinimizerMode};
use crate::{AniConfig, HashValue, Offset, QuerySketch, ReferenceIndex, SeqId};

#[derive(Debug, Clone)]
pub(crate) struct MappingResult {
    pub(crate) query_seq_id: usize,
    pub(crate) query_len: usize,
    pub(crate) ref_seq_id: SeqId,
    pub(crate) ref_start: Offset,
    pub(crate) ref_end: Offset,
    pub(crate) identity: f64,
    pub(crate) identity_upper_bound: f64,
    pub(crate) conserved_sketches: usize,
    pub(crate) sketch_size: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct L2Stats {
    pub(crate) windows: u64,
    pub(crate) ref_sketches: u64,
    pub(crate) coord_count: usize,
    pub(crate) reference_minimizers: usize,
    pub(crate) ref_hash_ns: u128,
    pub(crate) ref_sketch_ns: u128,
    pub(crate) distance_ns: u128,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedMinimizer {
    pub(crate) wpos: Offset,
    pub(crate) coord_idx: usize,
}

/// Reusable buffers for one L2 candidate.
///
/// Nothing in here carries across candidates, so one instance is threaded down
/// from `map_fragment` and reset per candidate rather than rebuilt.
#[derive(Debug, Default)]
pub(crate) struct L2Scratch {
    rank_indexed: Vec<RankIndexedMinimizer>,
    local_keys: Vec<HashValue>,
    local_groups: Vec<u32>,
    local_stamps: Vec<u32>,
    local_epoch: u32,
    group_gaps: Vec<u32>,
    rank_mapper: QueryRankSlideMapper,
}

impl L2Scratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

const QUERY_TOKEN: u32 = 1 << 31;
const TOKEN_INDEX_MASK: u32 = QUERY_TOKEN - 1;
const GROUP_INDEX_BITS: u32 = 16;
const GROUP_INDEX_MASK: u32 = (1 << GROUP_INDEX_BITS) - 1;

#[derive(Debug, Clone, Copy)]
struct RankIndexedMinimizer {
    wpos: Offset,
    token: u32,
}

#[inline]
fn group_index(token: u32) -> usize {
    (token & GROUP_INDEX_MASK) as usize
}

#[inline]
fn group_gap(token: u32) -> usize {
    (token >> GROUP_INDEX_BITS) as usize
}

/// Exact bottom-s maintenance after partitioning reference-only hashes into
/// the gaps between sorted query hashes.
///
/// If `g[b]` is the number of active distinct reference-only hashes in gap b,
/// then the number p of query hashes in bottom-s is the smallest p satisfying
/// `p + sum(g[0..=p]) >= s`. One unique insertion or deletion moves p by at
/// most one, so every slide event remains O(1).
#[derive(Debug, Default)]
struct QueryRankSlideMapper {
    query_ref_count: Vec<u32>,
    group_ref_count: Vec<u32>,
    gap_count: Vec<u32>,
    included_queries: usize,
    prefix_gap_count: usize,
    shared: usize,
}

impl QueryRankSlideMapper {
    fn reset(&mut self, query_len: usize, group_len: usize) {
        self.query_ref_count.clear();
        self.query_ref_count.resize(query_len, 0);
        self.group_ref_count.clear();
        self.group_ref_count.resize(group_len, 0);
        self.gap_count.clear();
        self.gap_count.resize(query_len + 1, 0);
        self.included_queries = query_len;
        self.prefix_gap_count = 0;
        self.shared = 0;
    }

    #[inline]
    fn shared(&self) -> usize {
        self.shared
    }

    fn initialize_refs<I>(&mut self, query_len: usize, group_len: usize, tokens: I)
    where
        I: IntoIterator<Item = u32>,
    {
        self.reset(query_len, group_len);

        // Build multiplicities first, then derive the initial bottom-s boundary
        // once instead of moving it after every initial-window insertion.
        for token in tokens {
            if token & QUERY_TOKEN != 0 {
                let query_idx = (token & TOKEN_INDEX_MASK) as usize;
                self.query_ref_count[query_idx] += 1;
            } else {
                let group_idx = group_index(token);
                if self.group_ref_count[group_idx] == 0 {
                    self.gap_count[group_gap(token)] += 1;
                }
                self.group_ref_count[group_idx] += 1;
            }
        }

        let (included_queries, prefix_gap_count) = initial_boundary(&self.gap_count, query_len);
        self.included_queries = included_queries;
        self.prefix_gap_count = prefix_gap_count;
        self.shared = self.query_ref_count[..included_queries]
            .iter()
            .filter(|&&count| count != 0)
            .count();
    }

    #[inline]
    fn insert_ref(&mut self, token: u32, _group_gaps: &[u32]) {
        if token & QUERY_TOKEN != 0 {
            let query_idx = (token & TOKEN_INDEX_MASK) as usize;
            let count = &mut self.query_ref_count[query_idx];
            self.shared += (*count == 0 && query_idx < self.included_queries) as usize;
            *count += 1;
            return;
        }

        let group_idx = group_index(token);
        let count = &mut self.group_ref_count[group_idx];
        if *count != 0 {
            *count += 1;
            return;
        }
        *count = 1;
        self.insert_gap(group_gap(token));
    }

    #[inline]
    fn insert_gap(&mut self, gap: usize) {
        self.gap_count[gap] += 1;
        self.prefix_gap_count += (gap <= self.included_queries) as usize;

        let p = self.included_queries;
        if p != 0 {
            let preceding_gap_count = self.prefix_gap_count - self.gap_count[p] as usize;
            if (p - 1) + preceding_gap_count >= self.query_ref_count.len() {
                let removed_query = p - 1;
                if self.query_ref_count[removed_query] != 0 {
                    self.shared -= 1;
                }
                self.included_queries = removed_query;
                self.prefix_gap_count = preceding_gap_count;
            }
        }
    }

    #[inline]
    fn delete_ref(&mut self, token: u32, _group_gaps: &[u32]) {
        if token & QUERY_TOKEN != 0 {
            let query_idx = (token & TOKEN_INDEX_MASK) as usize;
            let count = &mut self.query_ref_count[query_idx];
            if *count == 0 {
                return;
            }
            *count -= 1;
            self.shared -= (*count == 0 && query_idx < self.included_queries) as usize;
            return;
        }

        let group_idx = group_index(token);
        let count = &mut self.group_ref_count[group_idx];
        if *count == 0 {
            return;
        }
        *count -= 1;
        if *count != 0 {
            return;
        }
        self.delete_gap(group_gap(token));
    }

    #[inline]
    fn delete_gap(&mut self, gap: usize) {
        self.gap_count[gap] -= 1;
        self.prefix_gap_count -= (gap <= self.included_queries) as usize;

        let p = self.included_queries;
        if p < self.query_ref_count.len() && p + self.prefix_gap_count < self.query_ref_count.len()
        {
            if self.query_ref_count[p] != 0 {
                self.shared += 1;
            }
            self.included_queries = p + 1;
            self.prefix_gap_count += self.gap_count[p + 1] as usize;
        }
    }

    fn initialize_linked_refs(
        &mut self,
        query_len: usize,
        tokens: &[RankIndexedMinimizer],
        links: &[[u16; 2]],
    ) {
        self.reset(query_len, 0);
        for (i, minimizer) in tokens.iter().enumerate() {
            if links[i][0] as usize <= i {
                continue;
            }
            let token = minimizer.token;
            if token & QUERY_TOKEN != 0 {
                self.query_ref_count[(token & TOKEN_INDEX_MASK) as usize] = 1;
            } else {
                self.gap_count[token as usize] += 1;
            }
        }
        (self.included_queries, self.prefix_gap_count) = initial_boundary(&self.gap_count, query_len);
        self.shared = self.query_ref_count[..self.included_queries]
            .iter()
            .map(|&count| count as usize)
            .sum();
    }

    #[inline]
    fn linked_insert(&mut self, token: u32) {
        if token & QUERY_TOKEN != 0 {
            let q = (token & TOKEN_INDEX_MASK) as usize;
            debug_assert_eq!(self.query_ref_count[q], 0);
            self.query_ref_count[q] = 1;
            self.shared += (q < self.included_queries) as usize;
        } else {
            self.insert_gap(token as usize);
        }
    }

    #[inline]
    fn linked_delete(&mut self, token: u32) {
        if token & QUERY_TOKEN != 0 {
            let q = (token & TOKEN_INDEX_MASK) as usize;
            debug_assert_eq!(self.query_ref_count[q], 1);
            self.query_ref_count[q] = 0;
            self.shared -= (q < self.included_queries) as usize;
        } else {
            self.delete_gap(token as usize);
        }
    }

    #[inline]
    fn replace_ref(&mut self, outgoing: u32, incoming: u32, group_gaps: &[u32]) {
        if outgoing == incoming {
            return;
        }

        let outgoing_is_query = outgoing & QUERY_TOKEN != 0;
        let incoming_is_query = incoming & QUERY_TOKEN != 0;

        if outgoing_is_query && incoming_is_query {
            let outgoing_idx = (outgoing & TOKEN_INDEX_MASK) as usize;
            let incoming_idx = (incoming & TOKEN_INDEX_MASK) as usize;
            debug_assert!(self.query_ref_count[outgoing_idx] != 0);

            self.query_ref_count[outgoing_idx] -= 1;
            if self.query_ref_count[outgoing_idx] == 0 && outgoing_idx < self.included_queries {
                self.shared -= 1;
            }
            if self.query_ref_count[incoming_idx] == 0 && incoming_idx < self.included_queries {
                self.shared += 1;
            }
            self.query_ref_count[incoming_idx] += 1;
            return;
        }

        if !outgoing_is_query && !incoming_is_query {
            let outgoing_idx = group_index(outgoing);
            let incoming_idx = group_index(incoming);
            let outgoing_deactivates = self.group_ref_count[outgoing_idx] == 1;
            let incoming_activates = self.group_ref_count[incoming_idx] == 0;
            if outgoing_deactivates
                && incoming_activates
                && group_gap(outgoing) == group_gap(incoming)
            {
                self.group_ref_count[outgoing_idx] = 0;
                self.group_ref_count[incoming_idx] = 1;
                return;
            }
        }

        self.delete_ref(outgoing, group_gaps);
        self.insert_ref(incoming, group_gaps);
    }
}

#[inline]
fn initial_boundary(gap_count: &[u32], sketch_size: usize) -> (usize, usize) {
    let mut prefix = 0usize;
    for (p, &count) in gap_count.iter().enumerate() {
        prefix += count as usize;
        if p + prefix >= sketch_size {
            return (p, prefix);
        }
    }
    unreachable!("gap_count includes the terminal query gap")
}

// Retained as the differential-test oracle for the query-ranked mapper.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct BitsetBottomSketchSlideMapper {
    query_present: Vec<u8>,
    ref_count: Vec<u32>,
    union_bits: SummaryBitSet,
    pivot_idx: usize,
    shared: usize,
}

#[cfg(test)]
impl BitsetBottomSketchSlideMapper {
    /// Point the mapper at a new coordinate universe, reusing the existing
    /// allocations. `query_slots` holds the coordinate index of each query
    /// hash, as produced by [`build_indexed_minimizers_into`]; it must be
    /// non-empty and ascending. Every element in use is overwritten, so no
    /// state leaks between candidates.
    pub(crate) fn reset(&mut self, coord_len: usize, query_slots: &[u32]) {
        debug_assert!(!query_slots.is_empty());
        debug_assert!(query_slots.windows(2).all(|w| w[0] < w[1]));

        self.query_present.clear();
        self.query_present.resize(coord_len, 0);
        self.ref_count.clear();
        self.ref_count.resize(coord_len, 0);
        self.union_bits.reset(coord_len);
        self.shared = 0;

        for &slot in query_slots {
            self.query_present[slot as usize] = 1;
            self.union_bits.set(slot as usize);
        }

        // The pivot starts at the largest query hash, i.e. the last slot.
        self.pivot_idx = query_slots[query_slots.len() - 1] as usize;
    }

    /// Construct a mapper for a single universe. Test-facing convenience; the
    /// mapping pipeline reuses one mapper via [`Self::reset`].
    #[cfg(test)]
    pub(crate) fn for_universe(query_hashes: &[HashValue], coords: &[HashValue]) -> Self {
        let slots = query_hashes
            .iter()
            .map(|hash| {
                coords
                    .binary_search(hash)
                    .expect("query hash must be in coordinate universe") as u32
            })
            .collect::<Vec<_>>();
        let mut mapper = Self::default();
        mapper.reset(coords.len(), &slots);
        mapper
    }

    #[inline]
    pub(crate) fn shared(&self) -> usize {
        self.shared
    }

    #[inline]
    pub(crate) fn insert_ref(&mut self, idx: usize) {
        if self.ref_count[idx] > 0 {
            self.ref_count[idx] += 1;
            return;
        }

        self.ref_count[idx] = 1;
        if self.query_present[idx] != 0 {
            if idx <= self.pivot_idx {
                self.shared += 1;
            }
        } else {
            self.union_bits.set(idx);
            if idx <= self.pivot_idx {
                if self.is_shared_index(self.pivot_idx) {
                    self.shared = self.shared.saturating_sub(1);
                }
                self.pivot_idx = self
                    .union_bits
                    .prev_set_before(self.pivot_idx)
                    .expect("bottom-k pivot must have a predecessor after insert");
            }
        }
    }

    #[inline]
    pub(crate) fn delete_ref(&mut self, idx: usize) {
        let Some(next_count) = self.ref_count[idx].checked_sub(1) else {
            return;
        };
        self.ref_count[idx] = next_count;
        if next_count > 0 {
            return;
        }

        if self.query_present[idx] != 0 {
            if idx <= self.pivot_idx {
                self.shared = self.shared.saturating_sub(1);
            }
        } else {
            self.union_bits.clear(idx);
            if idx <= self.pivot_idx {
                self.pivot_idx = self
                    .union_bits
                    .next_set_after(self.pivot_idx)
                    .expect("bottom-k pivot must have a successor after delete");
                if self.is_shared_index(self.pivot_idx) {
                    self.shared += 1;
                }
            }
        }
    }

    #[inline]
    fn is_shared_index(&self, idx: usize) -> bool {
        self.query_present[idx] != 0 && self.ref_count[idx] > 0
    }
}

#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct SummaryBitSet {
    words: Vec<u64>,
    summary: Vec<u64>,
}

#[cfg(test)]
impl SummaryBitSet {
    #[cfg(test)]
    pub(crate) fn new(len: usize) -> Self {
        let mut bits = Self::default();
        bits.reset(len);
        bits
    }

    /// Resize to `len` bits, all clear, reusing the existing allocation.
    pub(crate) fn reset(&mut self, len: usize) {
        let word_count = len.div_ceil(64);
        let summary_count = word_count.div_ceil(64);
        self.words.clear();
        self.words.resize(word_count, 0);
        self.summary.clear();
        self.summary.resize(summary_count, 0);
    }

    #[inline]
    pub(crate) fn set(&mut self, index: usize) {
        let word_idx = index >> 6;
        let mask = 1u64 << (index & 63);
        let old = self.words[word_idx];
        self.words[word_idx] = old | mask;
        if old == 0 {
            self.summary[word_idx >> 6] |= 1u64 << (word_idx & 63);
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self, index: usize) {
        let word_idx = index >> 6;
        let mask = 1u64 << (index & 63);
        self.words[word_idx] &= !mask;
        if self.words[word_idx] == 0 {
            self.summary[word_idx >> 6] &= !(1u64 << (word_idx & 63));
        }
    }

    #[inline]
    pub(crate) fn prev_set_before(&self, index: usize) -> Option<usize> {
        if index == 0 {
            return None;
        }

        let target = index - 1;
        let mut word_idx = target >> 6;
        let bit = target & 63;
        let mask = if bit == 63 {
            u64::MAX
        } else {
            (1u64 << (bit + 1)) - 1
        };
        let word = self.words[word_idx] & mask;
        if word != 0 {
            return Some((word_idx << 6) + highest_set_bit(word));
        }

        if word_idx == 0 {
            return None;
        }
        word_idx -= 1;
        let mut summary_idx = word_idx >> 6;
        let summary_bit = word_idx & 63;
        let summary_mask = if summary_bit == 63 {
            u64::MAX
        } else {
            (1u64 << (summary_bit + 1)) - 1
        };
        let mut summary_word = self.summary[summary_idx] & summary_mask;

        loop {
            if summary_word != 0 {
                let nonzero_word_idx = (summary_idx << 6) + highest_set_bit(summary_word);
                let word = self.words[nonzero_word_idx];
                return Some((nonzero_word_idx << 6) + highest_set_bit(word));
            }
            if summary_idx == 0 {
                return None;
            }
            summary_idx -= 1;
            summary_word = self.summary[summary_idx];
        }
    }

    #[inline]
    pub(crate) fn next_set_after(&self, index: usize) -> Option<usize> {
        let target = index + 1;
        let mut word_idx = target >> 6;
        if word_idx >= self.words.len() {
            return None;
        }

        let bit = target & 63;
        let word = self.words[word_idx] & (u64::MAX << bit);
        if word != 0 {
            return Some((word_idx << 6) + word.trailing_zeros() as usize);
        }

        word_idx += 1;
        if word_idx >= self.words.len() {
            return None;
        }

        let mut summary_idx = word_idx >> 6;
        let summary_bit = word_idx & 63;
        let mut summary_word = self.summary[summary_idx] & (u64::MAX << summary_bit);

        loop {
            if summary_word != 0 {
                let nonzero_word_idx = (summary_idx << 6) + summary_word.trailing_zeros() as usize;
                let word = self.words[nonzero_word_idx];
                return Some((nonzero_word_idx << 6) + word.trailing_zeros() as usize);
            }
            summary_idx += 1;
            if summary_idx >= self.summary.len() {
                return None;
            }
            summary_word = self.summary[summary_idx];
        }
    }
}

#[inline]
#[cfg(test)]
fn highest_set_bit(word: u64) -> usize {
    63 - word.leading_zeros() as usize
}

/// Build the local coordinate universe and index the reference minimizers into
/// it, writing into caller-owned buffers so allocations are reused across
/// candidates. Every buffer is fully overwritten.
///
/// `query_hashes` must already be sorted and deduplicated — `map_fragment`
/// guarantees this. That lets the universe be produced by a merge rather than
/// a sort of everything, and lets each element's final index be handed out
/// during that merge. The previous version sorted the combined universe and
/// then binary-searched it once per reference minimizer and once per query
/// hash; profiling showed those ~710 searches per candidate were the dominant
/// cost of L2 setup.
///
/// `query_slots` receives the coordinate index of each query hash in
/// `query_hashes` order, so the slide mapper need not search for them either.
///
/// `coords` is identical to sorting the union directly: both are the ascending
/// unique union of the same multiset.
#[cfg(test)]
pub(crate) fn build_indexed_minimizers_into(
    query_hashes: &[HashValue],
    reference_universe: &[Minimizer],
    coords: &mut Vec<HashValue>,
    indexed: &mut Vec<IndexedMinimizer>,
    ref_by_hash: &mut Vec<(HashValue, u32)>,
    query_slots: &mut Vec<u32>,
) {
    debug_assert!(
        query_hashes.windows(2).all(|w| w[0] < w[1]),
        "query hashes must be sorted and deduplicated"
    );

    ref_by_hash.clear();
    ref_by_hash.reserve(reference_universe.len());
    ref_by_hash.extend(
        reference_universe
            .iter()
            .enumerate()
            .map(|(i, m)| (m.hash, i as u32)),
    );
    ref_by_hash.sort_unstable();

    indexed.clear();
    indexed.resize(
        reference_universe.len(),
        IndexedMinimizer {
            wpos: 0,
            coord_idx: 0,
        },
    );
    for (slot, minimizer) in indexed.iter_mut().zip(reference_universe) {
        slot.wpos = minimizer.wpos;
    }

    coords.clear();
    coords.reserve(query_hashes.len() + reference_universe.len());
    query_slots.clear();
    query_slots.reserve(query_hashes.len());

    let mut qi = 0usize;
    let mut ri = 0usize;
    while qi < query_hashes.len() || ri < ref_by_hash.len() {
        let take_query = ri >= ref_by_hash.len()
            || (qi < query_hashes.len() && query_hashes[qi] <= ref_by_hash[ri].0);
        let hash = if take_query {
            query_hashes[qi]
        } else {
            ref_by_hash[ri].0
        };

        let coord_idx = coords.len();
        coords.push(hash);
        if take_query {
            query_slots.push(coord_idx as u32);
            qi += 1;
        }
        // Every reference minimizer carrying this hash maps to the same slot.
        while ri < ref_by_hash.len() && ref_by_hash[ri].0 == hash {
            indexed[ref_by_hash[ri].1 as usize].coord_idx = coord_idx;
            ri += 1;
        }
    }
}

#[cfg(test)]
pub(crate) fn build_indexed_minimizers(
    query_hashes: &[HashValue],
    reference_universe: &[Minimizer],
) -> (Vec<HashValue>, Vec<IndexedMinimizer>) {
    let mut coords = Vec::new();
    let mut indexed = Vec::new();
    let mut ref_by_hash = Vec::new();
    let mut query_slots = Vec::new();
    build_indexed_minimizers_into(
        query_hashes,
        reference_universe,
        &mut coords,
        &mut indexed,
        &mut ref_by_hash,
        &mut query_slots,
    );
    (coords, indexed)
}

impl L2Scratch {
    fn begin_local_groups(&mut self, expected_items: usize) {
        let capacity = expected_items.saturating_mul(2).max(8).next_power_of_two();
        if self.local_keys.len() < capacity {
            self.local_keys.resize(capacity, 0);
            self.local_groups.resize(capacity, 0);
            self.local_stamps.resize(capacity, 0);
            self.local_stamps.fill(0);
            self.local_epoch = 1;
        } else {
            self.local_epoch = self.local_epoch.wrapping_add(1);
            if self.local_epoch == 0 {
                self.local_stamps.fill(0);
                self.local_epoch = 1;
            }
        }
        self.group_gaps.clear();
    }

    #[inline]
    fn query_rank(
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        hash: HashValue,
    ) -> (usize, bool) {
        let bucket = (hash >> 56) as usize;
        let lo = hash_prefix[bucket] as usize;
        let hi = hash_prefix[bucket + 1] as usize;
        let rank = lo + query_hashes[lo..hi].partition_point(|&query_hash| query_hash < hash);
        (rank, rank < hi && query_hashes[rank] == hash)
    }

    #[inline]
    fn local_group_for(&mut self, hash: HashValue, gap: usize) -> u32 {
        let mask = self.local_keys.len() - 1;
        let mut slot = hash as usize & mask;
        loop {
            if self.local_stamps[slot] != self.local_epoch {
                let group = self.group_gaps.len() as u32;
                debug_assert!(group <= GROUP_INDEX_MASK);
                debug_assert!(gap < (1usize << (31 - GROUP_INDEX_BITS)));
                let token = group | ((gap as u32) << GROUP_INDEX_BITS);
                self.local_stamps[slot] = self.local_epoch;
                self.local_keys[slot] = hash;
                self.local_groups[slot] = token;
                self.group_gaps.push(gap as u32);
                return token;
            }
            if self.local_keys[slot] == hash {
                return self.local_groups[slot];
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn rank_token(
        &mut self,
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        hash: HashValue,
    ) -> u32 {
        let (query_rank, is_query_hash) = Self::query_rank(query_hashes, hash_prefix, hash);
        if is_query_hash {
            debug_assert!(query_rank < QUERY_TOKEN as usize);
            QUERY_TOKEN | query_rank as u32
        } else {
            self.local_group_for(hash, query_rank)
        }
    }

    fn build_rank_indexed(
        &mut self,
        query_hashes: &[HashValue],
        hash_prefix: &[u32; 257],
        reference_universe: &[Minimizer],
    ) {
        self.begin_local_groups(reference_universe.len());
        self.rank_indexed.clear();
        self.rank_indexed.reserve(reference_universe.len());

        for minimizer in reference_universe {
            let token = self.rank_token(query_hashes, hash_prefix, minimizer.hash);
            self.rank_indexed.push(RankIndexedMinimizer {
                wpos: minimizer.wpos,
                token,
            });
        }
    }
}

pub(crate) fn do_l2_mapping(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    if config.minimizer_mode == MinimizerMode::ScalarMinmer {
        return do_l2_mapping_minmer_intervals(query, candidate, reference, config, scratch);
    }
    if reference.occurrence_links.is_empty() {
        do_l2_mapping_query_rank_exact::<false>(
            query, candidate, reference, config, window_size, scratch,
        )
    } else {
        do_l2_mapping_query_rank_exact::<true>(
            query, candidate, reference, config, window_size, scratch,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MinmerL2Event {
    pos: Offset,
    is_start: bool,
    token: u32,
}

fn do_l2_mapping_minmer_intervals(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    let mut stats = L2Stats::default();
    let Some(window_kmers) = query.len.checked_sub(config.kmer_size).map(|v| v + 1) else {
        return Ok((None, stats));
    };
    if window_kmers == 0
        || query.unique_hashes.is_empty()
        || candidate.range_end < candidate.range_start
    {
        return Ok((None, stats));
    }

    let contig_range = reference.contig_minmer_bounds(candidate.seq_id);
    if contig_range.is_empty() {
        return Ok((None, stats));
    }

    let intervals = &reference.minmer_intervals[contig_range];
    let candidate_start = candidate.range_start;
    let candidate_end_exclusive = candidate.range_end.saturating_add(1);
    let lower_start = candidate_start.saturating_sub(window_kmers);
    let scan_start = intervals.partition_point(|iv| iv.start < lower_start);

    let mut overlapping = Vec::new();
    for interval in &intervals[scan_start..] {
        if interval.start >= candidate_end_exclusive {
            break;
        }
        if interval.end <= candidate_start {
            continue;
        }
        overlapping.push(*interval);
    }

    if overlapping.is_empty() {
        return Ok((None, stats));
    }

    stats.reference_minimizers = overlapping.len();
    stats.windows = (candidate_end_exclusive - candidate_start) as u64;

    scratch.begin_local_groups(overlapping.len());
    let mut initial_tokens = Vec::new();
    let mut events = Vec::new();
    for interval in overlapping {
        let token = scratch.rank_token(&query.unique_hashes, &query.hash_prefix, interval.hash);
        if interval.start <= candidate_start && interval.end > candidate_start {
            initial_tokens.push(token);
        } else if interval.start > candidate_start && interval.start < candidate_end_exclusive {
            events.push(MinmerL2Event {
                pos: interval.start,
                is_start: true,
                token,
            });
        }
        if interval.end > candidate_start && interval.end < candidate_end_exclusive {
            events.push(MinmerL2Event {
                pos: interval.end,
                is_start: false,
                token,
            });
        }
    }
    events.sort_unstable();

    let L2Scratch {
        group_gaps,
        rank_mapper: slide_map,
        ..
    } = scratch;
    stats.coord_count = query.unique_hashes.len() + group_gaps.len();
    slide_map.reset(query.unique_hashes.len(), group_gaps.len());
    for token in initial_tokens {
        slide_map.insert_ref(token, group_gaps);
    }

    let mut best_shared = 0usize;
    let mut first_best_pos: Option<Offset> = None;
    let mut last_best_pos: Option<Offset> = None;
    update_minmer_best(
        slide_map.shared(),
        candidate_start,
        next_event_or_end(&events, 0, candidate_end_exclusive).saturating_sub(1),
        &mut best_shared,
        &mut first_best_pos,
        &mut last_best_pos,
    );

    let mut idx = 0usize;
    while idx < events.len() {
        let pos = events[idx].pos;
        while idx < events.len() && events[idx].pos == pos {
            if events[idx].is_start {
                slide_map.insert_ref(events[idx].token, group_gaps);
            } else {
                slide_map.delete_ref(events[idx].token, group_gaps);
            }
            idx += 1;
        }
        let span_end = next_event_or_end(&events, idx, candidate_end_exclusive).saturating_sub(1);
        update_minmer_best(
            slide_map.shared(),
            pos,
            span_end,
            &mut best_shared,
            &mut first_best_pos,
            &mut last_best_pos,
        );
    }

    if first_best_pos.is_none() {
        return Ok((None, stats));
    }

    let distance_start = Instant::now();
    let distance = query
        .distance_table
        .get(best_shared)
        .expect("best shared count must fit query distance table");
    let identity = distance.identity;
    let identity_upper_bound = distance.identity_upper_bound;
    stats.distance_ns += distance_start.elapsed().as_nanos();

    if identity_upper_bound < config.min_identity {
        return Ok((None, stats));
    }

    let first = first_best_pos.unwrap();
    let last = last_best_pos.unwrap_or(first);
    let mean_start = (first + last) / 2;

    Ok((
        Some(MappingResult {
            query_seq_id: query.fragment_id,
            query_len: query.len,
            ref_seq_id: candidate.seq_id,
            ref_start: mean_start,
            ref_end: mean_start + query.len - 1,
            identity,
            identity_upper_bound,
            conserved_sketches: best_shared,
            sketch_size: query.unique_hashes.len(),
        }),
        stats,
    ))
}

fn next_event_or_end(events: &[MinmerL2Event], idx: usize, end: Offset) -> Offset {
    events.get(idx).map(|event| event.pos).unwrap_or(end)
}

fn update_minmer_best(
    shared: usize,
    span_start: Offset,
    span_end: Offset,
    best_shared: &mut usize,
    first_best_pos: &mut Option<Offset>,
    last_best_pos: &mut Option<Offset>,
) {
    if span_end < span_start {
        return;
    }
    if shared > *best_shared {
        *best_shared = shared;
        *first_best_pos = Some(span_start);
        *last_best_pos = Some(span_end);
    } else if shared == *best_shared {
        if first_best_pos.is_none() {
            *first_best_pos = Some(span_start);
        }
        *last_best_pos = Some(span_end);
    }
}

fn do_l2_mapping_query_rank_exact<const LINKS: bool>(
    query: &QuerySketch,
    candidate: L1Candidate,
    reference: &ReferenceIndex,
    config: &AniConfig,
    window_size: usize,
    scratch: &mut L2Scratch,
) -> Result<(Option<MappingResult>, L2Stats)> {
    let mut stats = L2Stats::default();
    let count_minimizer_windows = query
        .len
        .checked_sub(window_size.saturating_sub(1))
        .and_then(|v| v.checked_sub(config.kmer_size.saturating_sub(1)));
    let Some(count_minimizer_windows) = count_minimizer_windows else {
        return Ok((None, stats));
    };
    if count_minimizer_windows == 0 || query.unique_hashes.is_empty() {
        return Ok((None, stats));
    }

    let contig_range = reference.contig_minimizer_bounds(candidate.seq_id);
    if contig_range.is_empty() {
        return Ok((None, stats));
    }

    let sw_beg_abs = reference.lower_bound(candidate.seq_id, candidate.range_start);
    if sw_beg_abs >= contig_range.end {
        return Ok((None, stats));
    }

    let sw_pos_abs = reference.minimizers[sw_beg_abs].wpos;
    let sw_end_abs = reference.lower_bound(
        candidate.seq_id,
        sw_pos_abs.saturating_add(count_minimizer_windows),
    );
    let last_end_abs = reference.lower_bound(
        candidate.seq_id,
        candidate.range_end.saturating_add(query.len),
    );
    let coord_end_abs = last_end_abs.min(contig_range.end);
    if coord_end_abs <= sw_beg_abs {
        return Ok((None, stats));
    }

    let universe = &reference.minimizers[sw_beg_abs..coord_end_abs];
    let mut links = &[][..];
    if LINKS {
        if universe.len() > u16::MAX as usize {
            return do_l2_mapping_query_rank_exact::<false>(
                query, candidate, reference, config, window_size, scratch,
            );
        }
        links = &reference.occurrence_links[sw_beg_abs..coord_end_abs];
        scratch.rank_indexed.clear();
        scratch.rank_indexed.reserve(universe.len());
        let mut unique_reference_only = 0;
        for (i, minimizer) in universe.iter().enumerate() {
            let (rank, shared) = L2Scratch::query_rank(
                &query.unique_hashes, &query.hash_prefix, minimizer.hash,
            );
            unique_reference_only += (!shared && links[i][0] as usize > i) as usize;
            scratch.rank_indexed.push(RankIndexedMinimizer {
                wpos: minimizer.wpos,
                token: if shared { QUERY_TOKEN | rank as u32 } else { rank as u32 },
            });
        }
        stats.coord_count = query.unique_hashes.len() + unique_reference_only;
    } else {
        scratch.build_rank_indexed(&query.unique_hashes, &query.hash_prefix, universe);
        stats.coord_count = query.unique_hashes.len() + scratch.group_gaps.len();
    }
    let L2Scratch {
        rank_indexed: local_minimizers,
        group_gaps,
        rank_mapper: slide_map,
        ..
    } = scratch;
    stats.reference_minimizers = local_minimizers.len();

    let mut sw_beg = 0usize;
    let mut sw_end = sw_end_abs
        .saturating_sub(sw_beg_abs)
        .min(local_minimizers.len());
    let last_end = last_end_abs
        .saturating_sub(sw_beg_abs)
        .min(local_minimizers.len());
    let mut sw_pos = local_minimizers[sw_beg].wpos;

    if LINKS {
        slide_map.initialize_linked_refs(
            query.unique_hashes.len(),
            &local_minimizers[..sw_end],
            links,
        );
    } else {
        slide_map.initialize_refs(
            query.unique_hashes.len(),
            group_gaps.len(),
            local_minimizers[sw_beg..sw_end].iter().map(|minimizer| minimizer.token),
        );
    }
    let mut prev_beg = sw_beg;
    let mut prev_end = sw_end;

    let mut best_shared = 0usize;
    let mut first_best_pos: Option<Offset> = None;
    let mut last_best_pos: Option<Offset> = None;

    while sw_end < last_end && sw_beg < local_minimizers.len() && sw_pos <= candidate.range_end {
        let has_delete = prev_beg != sw_beg;
        let has_insert = prev_end != sw_end;
        if LINKS {
            // Test the outgoing token against the old right edge, then the
            // incoming token against the new left edge (after any departure).
            let loses = has_delete && links[prev_beg][1] as usize >= prev_end - prev_beg;
            let gains = has_insert && links[prev_end][0] as usize > prev_end - sw_beg;
            // Equal reference-only tokens represent the same rank gap.
            if !(loses
                && gains
                && local_minimizers[prev_beg].token == local_minimizers[prev_end].token)
            {
                if loses {
                    slide_map.linked_delete(local_minimizers[prev_beg].token);
                }
                if gains {
                    slide_map.linked_insert(local_minimizers[prev_end].token);
                }
            }
        } else if has_delete && has_insert {
            slide_map.replace_ref(
                local_minimizers[prev_beg].token,
                local_minimizers[prev_end].token,
                group_gaps,
            );
        } else if has_delete {
            slide_map.delete_ref(local_minimizers[prev_beg].token, group_gaps);
        } else if has_insert {
            slide_map.insert_ref(local_minimizers[prev_end].token, group_gaps);
        }

        stats.windows += 1;
        sw_end = sw_end.min(local_minimizers.len());
        let shared = slide_map.shared();

        if shared > best_shared {
            best_shared = shared;
            first_best_pos = Some(local_minimizers[sw_beg].wpos);
            last_best_pos = first_best_pos;
        } else if shared == best_shared {
            last_best_pos = Some(local_minimizers[sw_beg].wpos);
        }

        let begin_pos = sw_pos;
        let last_pos = sw_pos + count_minimizer_windows - 1;
        let next_beg_delta = if sw_beg + 1 < local_minimizers.len() {
            local_minimizers[sw_beg + 1].wpos.saturating_sub(begin_pos)
        } else {
            usize::MAX
        };
        let next_end_delta = if sw_end < local_minimizers.len() {
            local_minimizers[sw_end].wpos.saturating_sub(last_pos)
        } else {
            usize::MAX
        };
        let advance_by = next_beg_delta.min(next_end_delta);
        if advance_by == 0 || advance_by == usize::MAX {
            break;
        }

        prev_beg = sw_beg;
        prev_end = sw_end;
        if advance_by == next_beg_delta {
            sw_beg += 1;
        }
        if advance_by == next_end_delta {
            sw_end += 1;
        }
        sw_pos += advance_by;
    }

    if first_best_pos.is_none() {
        return Ok((None, stats));
    }

    let distance_start = Instant::now();
    let sketch_size = query.unique_hashes.len();
    let distance = query
        .distance_table
        .get(best_shared)
        .expect("best shared count must fit query distance table");
    let identity = distance.identity;
    let identity_upper_bound = distance.identity_upper_bound;
    stats.distance_ns += distance_start.elapsed().as_nanos();

    if identity_upper_bound < config.min_identity {
        return Ok((None, stats));
    }

    let first = first_best_pos.unwrap();
    let last = last_best_pos.unwrap_or(first);
    let mean_start = (first + last) / 2;

    Ok((
        Some(MappingResult {
            query_seq_id: query.fragment_id,
            query_len: query.len,
            ref_seq_id: candidate.seq_id,
            ref_start: mean_start,
            ref_end: mean_start + query.len - 1,
            identity,
            identity_upper_bound,
            conserved_sketches: best_shared,
            sketch_size,
        }),
        stats,
    ))
}

#[cfg(test)]
mod query_rank_tests {
    use super::*;

    fn next_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn hash_prefix(hashes: &[HashValue]) -> [u32; 257] {
        let mut prefix = [0u32; 257];
        for &hash in hashes {
            prefix[((hash >> 56) as usize) + 1] += 1;
        }
        for index in 1..prefix.len() {
            prefix[index] += prefix[index - 1];
        }
        prefix
    }

    #[test]
    fn query_rank_mapper_matches_bitset_for_random_multiset_updates() {
        let mut random = 0x1234_5678_9abc_def0u64;
        for _ in 0..100 {
            let mut query_hashes = (0..24)
                .map(|_| next_random(&mut random))
                .collect::<Vec<_>>();
            query_hashes.sort_unstable();
            query_hashes.dedup();

            let mut reference = Vec::new();
            for index in 0..96 {
                let choose_query = next_random(&mut random) % 4 == 0;
                let hash = if choose_query {
                    query_hashes[next_random(&mut random) as usize % query_hashes.len()]
                } else {
                    next_random(&mut random)
                };
                reference.push(Minimizer {
                    hash,
                    seq_id: 0,
                    wpos: index,
                });
            }

            let (coords, indexed) = build_indexed_minimizers(&query_hashes, &reference);
            let mut bitset = BitsetBottomSketchSlideMapper::for_universe(&query_hashes, &coords);

            let mut scratch = L2Scratch::new();
            scratch.build_rank_indexed(&query_hashes, &hash_prefix(&query_hashes), &reference);
            scratch
                .rank_mapper
                .reset(query_hashes.len(), scratch.group_gaps.len());

            let mut active = vec![false; reference.len()];
            for _ in 0..2_000 {
                let index = next_random(&mut random) as usize % reference.len();
                if active[index] {
                    bitset.delete_ref(indexed[index].coord_idx);
                    scratch
                        .rank_mapper
                        .delete_ref(scratch.rank_indexed[index].token, &scratch.group_gaps);
                } else {
                    bitset.insert_ref(indexed[index].coord_idx);
                    scratch
                        .rank_mapper
                        .insert_ref(scratch.rank_indexed[index].token, &scratch.group_gaps);
                }
                active[index] = !active[index];
                assert_eq!(
                    scratch.rank_mapper.shared(),
                    bitset.shared(),
                    "query-rank score diverged after a multiset update"
                );
            }
        }
    }

    #[test]
    fn bulk_initialization_matches_incremental_initialization() {
        let mut random = 0x5a17_d00d_1234_9876u64;
        for _ in 0..1_000 {
            let query_len = 1 + next_random(&mut random) as usize % 320;
            let group_len = next_random(&mut random) as usize % 640;
            let group_gaps = (0..group_len)
                .map(|_| (next_random(&mut random) as usize % (query_len + 1)) as u32)
                .collect::<Vec<_>>();
            let token_len = next_random(&mut random) as usize % 1_000;
            let tokens = (0..token_len)
                .map(|_| {
                    let choose_query = group_len == 0 || next_random(&mut random) % 3 == 0;
                    if choose_query {
                        QUERY_TOKEN | (next_random(&mut random) as usize % query_len) as u32
                    } else {
                        let group = (next_random(&mut random) as usize % group_len) as u32;
                        group | (group_gaps[group as usize] << GROUP_INDEX_BITS)
                    }
                })
                .collect::<Vec<_>>();

            let mut incremental = QueryRankSlideMapper::default();
            incremental.reset(query_len, group_len);
            for &token in &tokens {
                incremental.insert_ref(token, &group_gaps);
            }

            let mut bulk = QueryRankSlideMapper::default();
            bulk.initialize_refs(query_len, group_len, tokens.iter().copied());

            assert_eq!(bulk.query_ref_count, incremental.query_ref_count);
            assert_eq!(bulk.group_ref_count, incremental.group_ref_count);
            assert_eq!(bulk.gap_count, incremental.gap_count);
            assert_eq!(bulk.included_queries, incremental.included_queries);
            assert_eq!(bulk.prefix_gap_count, incremental.prefix_gap_count);
            assert_eq!(bulk.shared, incremental.shared);
        }
    }

    #[test]
    fn query_rank_mapper_matches_bitset_for_minmer_interval_events() {
        let query_hashes = vec![10, 30, 50, 70];
        let intervals = [
            (5, 0, 4),
            (20, 0, 2),
            (20, 2, 5),
            (30, 1, 5),
            (60, 2, 6),
            (80, 3, 7),
            (5, 4, 7),
        ];

        let mut coords = query_hashes.clone();
        coords.extend(intervals.iter().map(|&(hash, _, _)| hash));
        coords.sort_unstable();
        coords.dedup();
        let mut bitset = BitsetBottomSketchSlideMapper::for_universe(&query_hashes, &coords);

        let mut scratch = L2Scratch::new();
        scratch.begin_local_groups(intervals.len());
        let prefix = hash_prefix(&query_hashes);
        let tokens = intervals
            .iter()
            .map(|&(hash, _, _)| scratch.rank_token(&query_hashes, &prefix, hash))
            .collect::<Vec<_>>();
        scratch
            .rank_mapper
            .reset(query_hashes.len(), scratch.group_gaps.len());

        let mut events = Vec::new();
        for (index, &(hash, start, end)) in intervals.iter().enumerate() {
            let coord = coords.binary_search(&hash).unwrap();
            if start == 0 {
                bitset.insert_ref(coord);
                scratch
                    .rank_mapper
                    .insert_ref(tokens[index], &scratch.group_gaps);
            } else {
                events.push((start, true, coord, tokens[index]));
            }
            events.push((end, false, coord, tokens[index]));
        }
        events.sort_unstable();
        assert_eq!(scratch.rank_mapper.shared(), bitset.shared());

        let mut event_index = 0usize;
        while event_index < events.len() {
            let pos = events[event_index].0;
            while event_index < events.len() && events[event_index].0 == pos {
                let (_, is_start, coord, token) = events[event_index];
                if is_start {
                    bitset.insert_ref(coord);
                    scratch.rank_mapper.insert_ref(token, &scratch.group_gaps);
                } else {
                    bitset.delete_ref(coord);
                    scratch.rank_mapper.delete_ref(token, &scratch.group_gaps);
                }
                event_index += 1;
            }
            assert_eq!(
                scratch.rank_mapper.shared(),
                bitset.shared(),
                "query-rank score diverged after minmer interval events at {pos}"
            );
        }
    }
}
