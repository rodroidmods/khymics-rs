//! Port of `Khymics.Decompiler/Structuring/BlockFlatteningPass.cs` (22 lines):
//! 把嵌套的裸语句块摊平。
//!
//! 归约器按区域拼语句，一个区域一个块，所以顺序执行的语句常常分居在几层 `Block` 里。
//! 发射出来看不出差别（C# 的块只是作用域），但对后面几个 pass 差别很大：代入、条件合并、
//! 循环识别都只在**同一层的相邻语句**之间成立，隔着一层块就都不成立了。
//!
//! 摊平只动纯粹的块——带标签的、try 的体、循环体都各有各的边界，由各自的节点持有，不在此列。

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `BlockFlatteningPass`（`IControlFlowRewrite`）。
pub struct BlockFlatteningPass;

impl IStructuredResugaringPass for BlockFlatteningPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(StructuredBlocks::flatten(&body))
    }
}

impl IControlFlowRewrite for BlockFlatteningPass {}
