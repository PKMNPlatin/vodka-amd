//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], for the write
//! guards).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section bytes, one 64 KiB block at a time (section, offset): the
    /// addresses of the views' blocks that show them. The title maps the
    /// same physical pages at more than one address (Bink's video planes:
    /// once for the GPU, once 0x600000000 lower for its decoder), and the
    /// write guards must guard every address a block shows at
    /// ([`aliases_of_block`]).
    by_bytes: BTreeMap<(usize, u64), BTreeSet<usize>>,
    /// The runs of views that follow one another without a gap, by start:
    /// their ends ([`shown`]'s answer without the lock). Kept only while
    /// [`Views::odd`] is 0 and not [`Views::stale`].
    spans: BTreeMap<usize, usize>,
    /// Neighbouring views that overlap, plus views empty or past the end of
    /// the address space: while any, [`shown`] walks [`Views::views`] under
    /// the lock, as it always did, so its answers stay the same.
    odd: usize,
    /// [`Views::spans`] no longer follows [`Views::views`] (it went
    /// [`Views::odd`]); rebuilt at the next [`Views::publish`] that finds
    /// none odd.
    stale: bool,
}

static VIEWS: Mutex<Views> = Mutex::new(Views {
    views: BTreeMap::new(),
    by_bytes: BTreeMap::new(),
    spans: BTreeMap::new(),
    odd: 0,
    stale: false,
});

/// [`Views::spans`] as [`shown`] reads it without the lock.
static SHOWN: ShownCache = ShownCache::new();

/// The most runs [`SHOWN`] holds; with more, [`shown`] takes the lock.
const SHOWN_INLINE: usize = 64;

/// A seqlock copy of up to [`SHOWN_INLINE`] runs (start, end), sorted by
/// start. Written only under [`VIEWS`]' lock; read with no lock and no
/// atomic read-modify-write, falling back to the lock while it is being
/// written or holds too many runs. Adapted from Mae McConigly's
/// larpcity/larp #1260 (d1393cc2, GPL-3.0-or-later).
struct ShownCache {
    seq: AtomicUsize,
    /// Runs held, or `usize::MAX`: none usable (too many, or odd views).
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); SHOWN_INLINE],
}

impl ShownCache {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; SHOWN_INLINE],
        }
    }

    /// Publishes `spans`, or with `None` that there is nothing usable.
    /// Callers are serialized (under [`VIEWS`]' lock).
    fn publish(&self, spans: Option<&BTreeMap<usize, usize>>) {
        let n = spans.map_or(usize::MAX, |s| s.len());
        let n = if n > SHOWN_INLINE { usize::MAX } else { n };
        if n == usize::MAX && self.count.load(Relaxed) == usize::MAX {
            return;
        }
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        if let Some(spans) = spans.filter(|_| n != usize::MAX) {
            for (slot, (&start, &end)) in self.slots.iter().zip(spans) {
                slot.0.store(start, Relaxed);
                slot.1.store(end, Relaxed);
            }
        }
        self.count.store(n, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// `f` of a consistent snapshot of the runs, or `None` while being
    /// written or unusable.
    #[inline]
    fn read<R>(&self, f: impl FnOnce(&[(AtomicUsize, AtomicUsize)]) -> R) -> Option<R> {
        let s1 = self.seq.load(Acquire);
        let count = self.count.load(Relaxed);
        if s1 & 1 != 0 || count > SHOWN_INLINE {
            return None;
        }
        let r = f(&self.slots[..count]);
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(r)
    }

    /// Whether one run holds `[at, end)`, if known without the lock.
    #[inline]
    fn try_contains(&self, at: usize, end: usize) -> Option<bool> {
        self.read(|slots| {
            let i = slots.partition_point(|slot| slot.0.load(Relaxed) <= at);
            i > 0 && end <= slots[i - 1].1.load(Relaxed)
        })
    }
}

/// Whether views `a` then `b` (base, bytes; by base) overlap.
fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0.saturating_add(a.1) > b.0
}

/// Whether a view is empty or runs past the end of the address space.
fn odd_view(at: usize, len: usize) -> bool {
    len == 0 || at.checked_add(len).is_none()
}

/// The unit of [`Views::by_bytes`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

impl Views {
    /// The view (base, bytes) before `at` and after it.
    fn neighbours(&self, at: usize) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
        (
            self.views.range(..at).next_back().map(|(&b, w)| (b, w.0)),
            self.views.range(at.saturating_add(1)..).next().map(|(&b, w)| (b, w.0)),
        )
    }

    /// How many of [`Views::odd`] the view (base, bytes) `x` between
    /// `prev` and `next` makes, less those of `prev` and `next` alone.
    fn odd_of(prev: Option<(usize, usize)>, x: (usize, usize), next: Option<(usize, usize)>) -> (usize, usize) {
        let pair = prev.zip(next).is_some_and(|(p, n)| overlap(p, n));
        let with = usize::from(odd_view(x.0, x.1))
            + usize::from(prev.is_some_and(|p| overlap(p, x)))
            + usize::from(next.is_some_and(|n| overlap(x, n)));
        (with, usize::from(pair))
    }

    /// Inserts the view at `at` (replacing one at the same base), keeping
    /// [`Views::by_bytes`], [`Views::spans`] and [`Views::odd`].
    fn put(&mut self, at: usize, view: (usize, usize, u64)) {
        self.take(at);
        let fresh = self.odd == 0 && !self.stale;
        let (prev, next) = self.neighbours(at);
        let (with, without) = Self::odd_of(prev, (at, view.0), next);
        self.odd = self.odd + with - without;
        self.views.insert(at, view);
        self.index(at, view, true);
        if fresh && self.odd == 0 {
            let (mut start, mut end) = (at, at + view.0);
            if let Some((&s, _)) = self.spans.range(..at).next_back().filter(|(_, e)| **e == at) {
                self.spans.remove(&s);
                start = s;
            }
            if let Some(e) = self.spans.remove(&end) {
                end = e;
            }
            self.spans.insert(start, end);
        } else {
            self.stale = true;
        }
    }

    /// Removes the view at `at`, keeping what [`Views::put`] keeps.
    fn take(&mut self, at: usize) -> Option<(usize, usize, u64)> {
        let view = *self.views.get(&at)?;
        let fresh = self.odd == 0 && !self.stale;
        let (prev, next) = self.neighbours(at);
        let (with, without) = Self::odd_of(prev, (at, view.0), next);
        self.odd = self.odd + without - with;
        self.views.remove(&at);
        self.index(at, view, false);
        if fresh {
            // Not odd before: the view lies whole in one run.
            if let Some((&s, &e)) = self.spans.range(..=at).next_back() {
                self.spans.remove(&s);
                if s < at {
                    self.spans.insert(s, at);
                }
                if at + view.0 < e {
                    self.spans.insert(at + view.0, e);
                }
            }
        } else {
            self.stale = true;
        }
        Some(view)
    }

    /// Tells [`SHOWN`] the runs, rebuilding them if they went stale.
    fn publish(&mut self, cache: &ShownCache) {
        if self.odd != 0 {
            cache.publish(None);
            return;
        }
        if self.stale {
            self.spans.clear();
            let mut run: Option<(usize, usize)> = None;
            for (&base, &(bytes, ..)) in &self.views {
                match &mut run {
                    Some((_, end)) if *end == base => *end += bytes,
                    _ => {
                        if let Some((s, e)) = run {
                            self.spans.insert(s, e);
                        }
                        run = Some((base, base + bytes));
                    }
                }
            }
            if let Some((s, e)) = run {
                self.spans.insert(s, e);
            }
            self.stale = false;
        }
        cache.publish(Some(&self.spans));
    }

    /// [`shown`] under the lock: the views from the one `at` lies in, each
    /// starting where the last ended, reach `end`.
    fn shown(&self, at: usize, end: usize) -> bool {
        let Some((&base, &(bytes, ..))) =
            self.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at)
        else {
            return false;
        };
        let mut reached = base + bytes;
        while reached < end {
            let Some(&(bytes, ..)) = self.views.get(&reached) else {
                return false;
            };
            reached += bytes;
        }
        true
    }

    /// Adds (or, with `add` false, removes) the blocks of the view at `at`
    /// to [`Views::by_bytes`]. Views not aligned to blocks are left out.
    fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
        if at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 {
            return;
        }
        for i in 0..len / ALIAS_BLOCK {
            let key = (section, offset + (i * ALIAS_BLOCK) as u64);
            let address = at + i * ALIAS_BLOCK;
            if add {
                self.by_bytes.entry(key).or_default().insert(address);
            } else if let Some(set) = self.by_bytes.get_mut(&key) {
                set.remove(&address);
                if set.is_empty() {
                    self.by_bytes.remove(&key);
                }
            }
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(_, section, offset))) = v.views.range(..=block).next_back().filter(|(b, w)| **b + w.0 > block)
    else {
        return Vec::new();
    };
    let key = (section, offset + (block - base) as u64);
    v.by_bytes
        .get(&key)
        .map(|set| set.iter().copied().filter(|&a| a != block).collect())
        .unwrap_or_default()
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range: a view's blocks
/// follow one another, so the view a block lies in is looked up again only
/// past the end of the last one.
pub(crate) fn aliases_of_range(
    at: usize,
    len: usize,
    fewer_than: usize,
    mut each: impl FnMut(usize),
) {
    if len == 0 {
        return;
    }
    let v = views();
    let first = at / ALIAS_BLOCK;
    let end = at.saturating_add(len).div_ceil(ALIAS_BLOCK);
    // The view the last block lay in: its base and (bytes, section, offset).
    let mut view: Option<(usize, (usize, usize, u64))> = None;
    for block in (first..end).map(|b| b * ALIAS_BLOCK) {
        if !view.is_some_and(|(base, w)| base <= block && base + w.0 > block) {
            view = v
                .views
                .range(..=block)
                .next_back()
                .filter(|(b, w)| **b + w.0 > block)
                .map(|(&b, &w)| (b, w));
        }
        let Some((base, (_, section, offset))) = view else {
            continue;
        };
        let Some(set) = v.by_bytes.get(&(section, offset + (block - base) as u64)) else {
            continue;
        };
        if set.len() - usize::from(set.contains(&block)) < fewer_than {
            set.iter()
                .copied()
                .filter(|&a| a != block)
                .for_each(&mut each);
        }
    }
}

fn views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views();
        v.put(at, (len, section, offset));
        v.publish(&SHOWN);
    }
    // Writable from now on: guarded blocks at other addresses of these
    // bytes are noted written (`crate::watch`; not under our lock, which
    // the guards take after their own).
    crate::watch::views_mapped(at, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    if gone.is_empty() {
        return;
    }
    for base in gone {
        v.take(base);
    }
    v.publish(&SHOWN);
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let end = at + len.max(1);
    SHOWN.try_contains(at, end).unwrap_or_else(|| views().shown(at, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Maps `[at, at + len)` as a view of `section` from `offset`, as
    /// [`title_memory_view`] does, without telling the write guards.
    fn map(at: usize, len: usize, section: usize, offset: u64) {
        let mut v = views();
        v.put(at, (len, section, offset));
        v.publish(&SHOWN);
    }

    /// What [`aliases_of_range`] gives, as the blocks' own answers would.
    fn by_block(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        (at / ALIAS_BLOCK..(at + len).div_ceil(ALIAS_BLOCK))
            .flat_map(|b| {
                let aliases = aliases_of_block(b * ALIAS_BLOCK);
                if aliases.len() < fewer_than {
                    aliases
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    fn by_range(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        let mut out = Vec::new();
        aliases_of_range(at, len, fewer_than, |a| out.push(a));
        out
    }

    #[test]
    fn a_range_gives_what_its_blocks_give() {
        let (section, base) = (0x5ec7_1001, 0x7400_0000_0000);
        let b = ALIAS_BLOCK;
        // Two views of 8 blocks, the second an alias of the first's last 4
        // and 4 blocks of their own; a third view at an unaligned address;
        // and a hole between the views.
        map(base, 8 * b, section, 0);
        map(base + 16 * b, 8 * b, section, 4 * b as u64);
        map(base + 30 * b + 0x1000, 2 * b, section, 0);
        // A block shown at 5 other addresses: listed under 6, not under 5.
        for i in 0..5 {
            map(base + (40 + i) * b, b, section, 2 * b as u64);
        }
        for (at, len) in [
            (base, 8 * b),
            (base + 16 * b, 8 * b),
            (base + 4 * b + 0x10, 20 * b),
            (base, 46 * b),
            (base + 29 * b, 3 * b),
        ] {
            for fewer_than in [5, 6, 64] {
                assert_eq!(
                    by_range(at, len, fewer_than),
                    by_block(at, len, fewer_than),
                    "at {at:#x} len {len:#x} under {fewer_than}"
                );
            }
        }
        // The second view's first 4 blocks show the first view's last 4.
        assert_eq!(
            by_range(base + 16 * b, 4 * b, 64),
            (4..8).map(|i| base + i * b).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_range_no_view_holds_has_no_aliases() {
        assert!(by_range(0x7500_0000_0000, 8 * ALIAS_BLOCK, 64).is_empty());
    }

    #[test]
    fn cuts_joins_and_address_reuse_match_a_page_grid() {
        use std::ops::Range;

        const BASE: usize = 0x7700_0000_0000;
        const BLOCKS: usize = 32;
        let (a, b) = (0x5ec7_1003, 0x5ec7_1004);
        let address = |i: usize| BASE + i * ALIAS_BLOCK;
        let mut mapped: Vec<(Range<usize>, usize, usize)> = Vec::new();
        let mut step = 0;
        let mut update = |range: Range<usize>, source: Option<(usize, usize)>| {
            step += 1;
            let at = address(range.start);
            let len = range.len() * ALIAS_BLOCK;
            if let Some((section, offset)) = source {
                map(at, len, section, (offset * ALIAS_BLOCK) as u64);
                mapped.retain(|(r, ..)| r.start != range.start);
                mapped.push((range, section, offset));
            } else {
                views_gone(at, len);
                // Even a partial cut retires the whole view until xmem
                // announces the surviving pieces separately.
                mapped.retain(|(r, ..)| r.end <= range.start || r.start >= range.end);
            }

            // Rebuild from scratch, without either of the two indexes.
            let mut pages = [None; BLOCKS];
            for (r, section, offset) in &mapped {
                for (delta, i) in r.clone().enumerate() {
                    assert!(pages[i].replace((*section, *offset + delta)).is_none());
                }
            }
            let mut expected = Vec::new();
            for (i, &key) in pages.iter().enumerate() {
                let mut covered = true;
                for (j, page) in pages.iter().enumerate().skip(i) {
                    covered &= page.is_some();
                    assert_eq!(
                        shown(address(i), address(j + 1) - address(i)),
                        covered,
                        "step {step}, blocks {i}..={j}"
                    );
                }
                let aliases: Vec<_> = (0..BLOCKS)
                    .filter(|&j| j != i && key.is_some() && pages[j] == key)
                    .map(address)
                    .collect();
                assert_eq!(aliases_of_block(address(i)), aliases, "step {step}, block {i}");
                expected.extend(aliases);
            }
            assert_eq!(by_range(BASE, BLOCKS * ALIAS_BLOCK, BLOCKS), expected, "step {step}");
        };

        // Keep both sources visible so stale reverse entries are observable
        // even when the middle is empty. Insert enough scattered views to
        // exercise more than one tree node, then retire them in one sweep.
        update(0..8, Some((a, 0)));
        update(24..32, Some((b, 0)));
        for i in 0..16 {
            let start = 8 + (i * 5) % 16;
            update(start..start + 1, Some((if i < 8 { a } else { b }, i % 8)));
        }
        update(8..24, None);
        update(8..16, Some((a, 0)));
        for source in [(a, 2), (b, 2), (a, 3), (b, 3)] {
            update(10..13, None);
            update(8..10, Some((a, 0)));
            update(13..16, Some((a, 5)));
            update(10..13, Some(source));
            update(10..13, None);
            update(10..13, None);
            // xmem lifts both neighbours before publishing the joined view.
            update(8..10, None);
            update(13..16, None);
            update(8..16, Some((a, 0)));
        }
        // A shorter replacement at the same base must drop the old tail.
        update(8..11, Some((b, 4)));
        update(0..BLOCKS, None);
    }

    fn fresh_views() -> Views {
        Views { views: BTreeMap::new(), by_bytes: BTreeMap::new(), spans: BTreeMap::new(), odd: 0, stale: false }
    }

    /// The runs a snapshot of `cache` holds.
    fn snapshot(cache: &ShownCache) -> Option<Vec<(usize, usize)>> {
        cache.read(|slots| slots.iter().map(|s| (s.0.load(Relaxed), s.1.load(Relaxed))).collect())
    }

    /// The lock-free answer matches the walk under the lock through random
    /// maps, replacements, cuts, gaps, overlaps and empty views.
    #[test]
    fn shown_without_the_lock_matches_the_walk() {
        const UNIT: usize = 0x1000;
        const BASE: usize = 0x10_0000;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let (mut v, cache) = (fresh_views(), ShownCache::new());
        for step in 0..4000 {
            let at = BASE + next(48) * UNIT;
            match next(8) {
                0..=3 => v.put(at, (next(6) * UNIT, 1, 0)),
                4 => v.put(at, (1 + next(3 * UNIT), 1, 0)),
                _ => {
                    let len = (1 + next(8)) * UNIT;
                    let end = at + len;
                    let first = v.views.range(..=at).next_back().filter(|(b, w)| **b + w.0 > at).map(|(b, _)| *b);
                    let gone: Vec<usize> =
                        first.into_iter().chain(v.views.range(at + 1..end).map(|(b, _)| *b)).collect();
                    for base in gone {
                        v.take(base);
                    }
                }
            }
            v.publish(&cache);
            for _ in 0..16 {
                let (at, len) = (BASE - UNIT + next(56) * UNIT + next(3) * 0x10, next(10) * UNIT);
                let end = at + len.max(1);
                let walk = v.shown(at, end);
                if let Some(fast) = cache.try_contains(at, end) {
                    assert_eq!(fast, walk, "step {step}, {at:#x}..{end:#x}");
                }
            }
        }
    }

    /// Readers racing a writer that keeps replacing the runs see whole
    /// snapshots only, never a mix of two.
    #[test]
    fn shown_snapshots_are_never_torn() {
        use std::sync::atomic::AtomicBool;
        let a: BTreeMap<usize, usize> = (0..SHOWN_INLINE).map(|i| (i * 100, i * 100 + 10)).collect();
        let b: BTreeMap<usize, usize> = (0..SHOWN_INLINE / 2).map(|i| (i * 200 + 50, i * 200 + 90)).collect();
        let (a_v, b_v): (Vec<_>, Vec<_>) =
            (a.iter().map(|(&s, &e)| (s, e)).collect(), b.iter().map(|(&s, &e)| (s, e)).collect());
        let cache = ShownCache::new();
        cache.publish(Some(&a));
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let mut seen = 0usize;
                    while !done.load(Relaxed) {
                        if let Some(runs) = snapshot(&cache) {
                            assert!(runs == a_v || runs == b_v, "torn snapshot of {} runs", runs.len());
                            seen += 1;
                        }
                    }
                    assert!(seen > 0);
                });
            }
            for i in 0..200_000 {
                cache.publish(Some(if i % 2 == 0 { &b } else { &a }));
                if i % 1000 == 0 {
                    cache.publish(None);
                }
            }
            cache.publish(Some(&a));
            // Give each reader a chance at a settled snapshot.
            std::thread::sleep(std::time::Duration::from_millis(5));
            done.store(true, Relaxed);
        });
    }

    /// Not a check: how long the views of a frame reset take to look up, by
    /// block and by range (`cargo test --release -p larp-gpu -- --ignored
    /// --nocapture titleviews`). The shape measured in game: about 28,000
    /// views, most of 5 to 33 or more blocks, most blocks shown at a few
    /// other addresses.
    #[test]
    #[ignore]
    fn time_a_frame_reset_of_views() {
        let (section, base) = (0x5ec7_1002, 0x7600_0000_0000);
        let b = ALIAS_BLOCK;
        let (views_n, blocks, shown_at) = (28_000usize, 24usize, 4usize);
        let mut ranges = Vec::new();
        for i in 0..views_n {
            let at = base + i * (blocks + 1) * b;
            // Every `shown_at` views show the same bytes.
            map(
                at,
                blocks * b,
                section,
                ((i / shown_at) * blocks * b) as u64,
            );
            ranges.push(at);
        }
        let t = std::time::Instant::now();
        let mut n = 0;
        for &at in &ranges {
            n += by_block(at, blocks * b, 64).len();
        }
        let old = t.elapsed();
        let t = std::time::Instant::now();
        let mut m = 0;
        for &at in &ranges {
            aliases_of_range(at, blocks * b, 64, |_| m += 1);
        }
        let new = t.elapsed();
        assert_eq!(n, m);
        println!(
            "{views_n} views of {blocks} blocks, each shown at {shown_at} addresses: by block {old:?}, by range {new:?} ({n} aliases)"
        );
    }
}
