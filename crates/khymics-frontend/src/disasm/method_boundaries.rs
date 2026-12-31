//! Port of `Khymics.Decompiler/Disassembly/MethodBoundaries.cs`.

/// `sealed record MethodBoundary`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodBoundary {
    pub start_address: u64,
    pub end_address: u64,
    pub name: Option<String>,
    pub is_no_return: bool,
    /// AArch32 only: the entry pointer carried the Thumb bit, so the body is
    /// T32 rather than A32.
    pub thumb: bool,
}

impl MethodBoundary {
    pub fn new(start_address: u64, end_address: u64) -> Self {
        Self {
            start_address,
            end_address,
            name: None,
            is_no_return: false,
            thumb: false,
        }
    }

    pub fn with_thumb(mut self, thumb: bool) -> Self {
        self.thumb = thumb;
        self
    }

    pub fn full(
        start_address: u64,
        end_address: u64,
        name: Option<String>,
        is_no_return: bool,
    ) -> Self {
        Self {
            start_address,
            end_address,
            name,
            is_no_return,
            thumb: false,
        }
    }

    /// C# `Size`.
    pub fn size(&self) -> u64 {
        if self.end_address >= self.start_address {
            self.end_address - self.start_address
        } else {
            0
        }
    }

    /// C# `Contains`.
    pub fn contains(&self, address: u64) -> bool {
        address >= self.start_address && address < self.end_address
    }
}

/// `interface IMethodBoundaryProvider`.
pub trait IMethodBoundaryProvider {
    fn try_get_method(&self, address: u64) -> Option<MethodBoundary>;
}

/// `sealed class MethodBoundaryMap`.
pub struct MethodBoundaryMap {
    boundaries: Vec<MethodBoundary>,
}

impl MethodBoundaryMap {
    pub fn new(boundaries: Vec<MethodBoundary>) -> Self {
        let mut boundaries = boundaries;
        boundaries.sort_by(|a, b| {
            a.start_address
                .cmp(&b.start_address)
                .then_with(|| a.end_address.cmp(&b.end_address))
        });

        for index in 0..boundaries.len() {
            let current = &boundaries[index];
            if current.end_address <= current.start_address {
                panic!(
                    "方法边界 0x{:X}-0x{:X} 无效。",
                    current.start_address, current.end_address
                );
            }
            if index > 0 && boundaries[index - 1].end_address > current.start_address {
                panic!("方法边界不得重叠。");
            }
        }

        Self { boundaries }
    }

    pub fn boundaries(&self) -> &[MethodBoundary] {
        &self.boundaries
    }
}

impl IMethodBoundaryProvider for MethodBoundaryMap {
    fn try_get_method(&self, address: u64) -> Option<MethodBoundary> {
        let mut low: i64 = 0;
        let mut high: i64 = self.boundaries.len() as i64 - 1;
        while low <= high {
            let middle = low + (high - low) / 2;
            let candidate = &self.boundaries[middle as usize];
            if address < candidate.start_address {
                high = middle - 1;
            } else if address >= candidate.end_address {
                low = middle + 1;
            } else {
                return Some(candidate.clone());
            }
        }
        None
    }
}
