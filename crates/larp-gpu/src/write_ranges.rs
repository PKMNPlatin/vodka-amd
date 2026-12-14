//! Binary-search prefix index for overlapping submission write-range queries
//! (`plan_card_order`, `late_blocked`, `blocked_by`). Ported from
//! `cgz12345/vodka-legacy` (`4e7fcc0`, GPL-3.0-or-later).

pub(crate) struct OtherWrites<'a> {
    ranges: &'a [(usize, usize, usize)],
    index: Option<Vec<(usize, usize, usize, usize)>>,
    queries: usize,
}

impl<'a> OtherWrites<'a> {
    pub(crate) fn new(ranges: &'a [(usize, usize, usize)]) -> Self {
        Self { ranges, index: None, queries: 0 }
    }

    fn build(ranges: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize, usize)> {
        let mut sorted = ranges.to_vec();
        sorted.sort_unstable_by_key(|r| r.1);
        let mut index = Vec::with_capacity(sorted.len());
        let (mut owner, mut longest, mut second) = (0, 0, 0);
        for (o, start, end) in sorted {
            if o == owner {
                longest = longest.max(end);
            } else if end > longest {
                second = longest;
                owner = o;
                longest = end;
            } else {
                second = second.max(end);
            }
            index.push((start, owner, longest, second));
        }
        index
    }

    fn prefix(&mut self, to: usize) -> Option<(usize, usize, usize)> {
        if self.ranges.len() >= 128 && self.index.is_none() {
            self.queries += 1;
            if self.queries >= 16 {
                self.index = Some(Self::build(self.ranges));
            }
        }
        if let Some(index) = &self.index {
            let n = index.partition_point(|r| r.0 < to);
            return Some(n.checked_sub(1).map_or((0, 0, 0), |i| {
                let (_, owner, longest, second) = index[i];
                (owner, longest, second)
            }));
        }
        None
    }

    pub(crate) fn overlaps(&mut self, excluded: usize, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        if let Some((owner, longest, second)) = self.prefix(to) {
            return (if owner == excluded { second } else { longest }) > from;
        }
        self.ranges.iter().any(|&(owner, a, b)| owner != excluded && a < to && b > from)
    }

    pub(crate) fn unique_owner(&mut self, from: usize, to: usize) -> Option<usize> {
        if from >= to {
            return None;
        }
        if let Some((owner, longest, second)) = self.prefix(to) {
            return (longest > from && second <= from).then_some(owner);
        }
        let mut owners = self.ranges.iter().filter(|&&(_, a, b)| a < to && b > from).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    }
}
