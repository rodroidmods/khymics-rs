//! Port of `Khymics.Decompiler/Analysis/PointerExtent.cs`.
//!
//! 被调方经某个传参寄存器收到的指针 p 碰到 [p, p + `Bytes`)（按它自己的机器码，见
//! `Pipeline.ElfPointerExtent`）；`InX0` / `InX1`：`ret` 时那颗返回寄存器里可能还是
//! p + 这个位移（调用方用了那颗结果就得另算）。

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PointerExtent {
    pub bytes: i64,
    pub in_x0: Option<i64>,
    pub in_x1: Option<i64>,
}

impl PointerExtent {
    pub fn new(bytes: i64, in_x0: Option<i64>, in_x1: Option<i64>) -> Self {
        Self {
            bytes,
            in_x0,
            in_x1,
        }
    }

    pub fn may_return(&self) -> bool {
        self.in_x0.is_some() || self.in_x1.is_some()
    }
}
