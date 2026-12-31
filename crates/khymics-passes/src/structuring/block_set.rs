//! 块号集合：块号是小整数，用 `FixedBitSet` 按号存位（`HashSet<i32>` 的稠密替代）。
//!
//! 归约器里 `visited` / `absorbed` / `cut_targets` / `jump_labels` / `in_flight_handlers`
//! 每趟都要查很多次、还要整份快照/回滚：位集查一位是移位加按位与，克隆是一段 memcpy。

use fixedbitset::FixedBitSet;

#[derive(Clone, Debug, Default)]
pub struct BlockSet {
    bits: FixedBitSet,
}

impl BlockSet {
    pub fn new() -> Self {
        Self {
            bits: FixedBitSet::new(),
        }
    }

    #[inline]
    pub fn insert(&mut self, id: i32) -> bool {
        if id < 0 {
            return false;
        }
        let index = id as usize;
        if index >= self.bits.len() {
            self.bits.grow(index + 1);
        }
        let had = self.bits.contains(index);
        self.bits.insert(index);
        !had
    }

    #[inline]
    pub fn contains(&self, id: &i32) -> bool {
        *id >= 0 && (*id as usize) < self.bits.len() && self.bits.contains(*id as usize)
    }

    #[inline]
    pub fn remove(&mut self, id: &i32) -> bool {
        if *id < 0 || (*id as usize) >= self.bits.len() {
            return false;
        }
        let index = *id as usize;
        let had = self.bits.contains(index);
        self.bits.set(index, false);
        had
    }

    pub fn clear(&mut self) {
        self.bits.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.bits.is_clear()
    }

    pub fn len(&self) -> usize {
        self.bits.count_ones(..)
    }

    pub fn iter(&self) -> impl Iterator<Item = i32> + '_ {
        self.bits.ones().map(|index| index as i32)
    }
}
