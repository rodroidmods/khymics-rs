//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.cs` (core partial).
//!
//! SSA → 语义 IR 的降层会话：入口绑定、块降层、φ 边拷贝、返回打包。
//! 其余 partial 在同级文件：expressions / resolution / arrays / coalescing /
//! lane_broadcast / linear_pointers / load_extension / nested_fields。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, ConstValue, ControlFlowEdgeKind, MachineOpcode, MemoryRegion, SemanticBlock,
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, SsaMethod, SsaOperation, SsaValueId, TypeConstraint,
};
use khymics_core::model::{TargetArchitecture, TypeKey};
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::hfa_value_packing::HfaValuePacking;
use super::instance_offset_fields::InstanceOffsetFields;
use super::register_lanes::RegisterLanes;
use super::runtime_operations::HelperAddressBindingTable;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, ISemanticTypeModel, SemanticMethodModel, SemanticParameterModel,
    SemanticResolverSet, is_two_register_aggregate,
};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::ssa_liveness_analysis::SsaLivenessResult;
use crate::semantics::semantic_lowering_session_lane_broadcast::SlotBroadcastEntry;

#[derive(Clone, Debug)]
pub(crate) struct PhiEdgeCopy {
    pub(crate) target: SsaValueId,
    pub(crate) source: SsaValueId,
    pub(crate) temporary_id: i32,
    pub(crate) evidence: EvidenceSet,
}

pub struct SemanticLoweringSession<'a> {
    pub(crate) source: &'a SsaMethod,
    pub(crate) type_model: &'a dyn ISemanticTypeModel,
    pub(crate) resolvers: &'a SemanticResolverSet,
    pub(crate) helper_bindings: &'a HelperAddressBindingTable,
    pub(crate) jump_tables: Option<JumpTableRegistry>,
    pub(crate) method_model: SemanticMethodModel,
    // NOTE(port): C# `_locals` 的唯一存储是下方 `locals_cell`（`&self` 的
    // `value_core` 要写回）；不再保留平铺的 `locals` 死字段与之分脑。
    pub(crate) clobbered: IndexSet<SsaValueId>,
    pub(crate) used_values: IndexSet<SsaValueId>,
    pub(crate) defined_values: IndexSet<SsaValueId>,
    pub(crate) phi_copies: IndexMap<(BlockId, BlockId), Arc<[PhiEdgeCopy]>>,
    pub(crate) phi_edge_blocks: IndexMap<(BlockId, BlockId), i32>,
    pub(crate) exception_edges: IndexSet<(BlockId, BlockId)>,
    pub(crate) inferred: IndexMap<SsaValueId, TypeConstraint>,
    pub(crate) previous_hints: Option<(
        khymics_core::model::MethodKey,
        IndexMap<SsaValueId, TypeConstraint>,
    )>,
    pub(crate) next_synthetic_local: i32,
    pub(crate) lower_op_micros: std::cell::Cell<u128>,
    pub(crate) current_block: Option<BlockId>,
    // Coalescing partial state
    pub(crate) coalesced: IndexMap<SsaValueId, SsaValueId>,
    pub(crate) web_sizes: std::cell::RefCell<Option<IndexMap<SsaValueId, i32>>>,
    pub(crate) operation_positions: std::cell::RefCell<Option<IndexMap<usize, (BlockId, i32)>>>,
    /// 源 SSA 值 → 定义操作 (块序, 操作序)，惰性建表（Arrays/Coalescing 的 `Definition`）。
    pub(crate) definition_positions:
        std::cell::RefCell<Option<std::collections::HashMap<SsaValueId, (usize, usize)>>>,
    /// C# `killers`：值 → 第一条 kill 它的操作（首胜）。
    pub(crate) killers: std::cell::RefCell<Option<IndexMap<SsaValueId, SsaOperation>>>,
    pub(crate) ssa_liveness: Option<SsaLivenessResult>,
    pub(crate) block_ordinals: Option<IndexMap<BlockId, i32>>,
    pub(crate) successor_ordinals: Option<Vec<Vec<i32>>>,
    pub(crate) reach_stack: Option<Vec<i32>>,
    pub(crate) reach_words: i32,
    pub(crate) semantic_types: std::cell::RefCell<IndexMap<usize, Option<TypeConstraint>>>,
    // LaneBroadcast partial state
    pub(crate) known_broadcasts: IndexMap<i32, Arc<SemanticExpression>>,
    pub(crate) wide_field_reads: std::cell::RefCell<IndexMap<i32, SemanticExpression>>,
    pub(crate) broadcast_proved: i32,
    pub(crate) broadcast_missed: i32,
    pub(crate) lane_folded: i32,
    #[allow(dead_code)]
    pub(crate) offset_typed_values: i32,
    pub(crate) memory_facts_stored: i32,
    pub(crate) memory_facts_used: i32,
    pub(crate) phi_targets: Option<IndexSet<i32>>,
    pub(crate) slot_broadcasts: IndexMap<(String, i64), SlotBroadcastEntry>,
    pub(crate) exit_broadcasts: IndexMap<BlockId, IndexMap<(String, i64), SlotBroadcastEntry>>,
    pub(crate) any_stack_address_escaped: bool,
    // Expressions partial state
    pub(crate) shifted_lanes: IndexMap<usize, Option<Arc<SemanticExpression>>>,
    // NOTE(port): `killed_by` 在 `&self` 下无法写回缓存表，现扫源操作（见
    // expressions 的实现注），故不再保留恒为 `None` 的 `killers` 死字段。
    pub(crate) hfa_carriers: std::cell::RefCell<IndexMap<usize, Arc<SemanticExpression>>>,
    pub(crate) read_values_cache: std::cell::RefCell<Option<IndexSet<SsaValueId>>>,
    // Resolution partial state
    pub(crate) consumers: std::cell::RefCell<Option<IndexMap<SsaValueId, Vec<SsaOperation>>>>,
    // Expressions 尾部状态（C# `_droppedFrameStructureReturn` 等）
    pub(crate) dropped_frame_structure_return: std::cell::Cell<bool>,
    pub(crate) dropped_structure_return: Option<Arc<SemanticExpression>>,
    pub(crate) argument_registers: Arc<[Arc<str>]>,
    pub(crate) dropped_float_registers: Arc<[SemanticExpression]>,
    // Core caches
    pub(crate) phis_by_output: Option<IndexMap<SsaValueId, &'a SsaOperation>>,
    pub(crate) defining_operations: Option<IndexMap<SsaValueId, &'a SsaOperation>>,
    // NOTE(port): ValueCore 在 C# 是可变缓存的实例方法；Rust 家族里多处
    // 以 `&self` 调用（core 的 `lower_operation`、Arrays 的 `&self` 方法），
    // 故缓存走 RefCell 以便 `&self` 语义与 C# 一致地写回。
    pub(crate) known_values_cell: std::cell::RefCell<IndexMap<SsaValueId, Arc<SemanticExpression>>>,
    pub(crate) locals_cell: std::cell::RefCell<IndexMap<SsaValueId, Arc<SemanticExpression>>>,
    /// 每条调用指令解析出的调用目标事实：同一操作在降层里被反复查询。
    pub(crate) resolved_calls: std::cell::RefCell<
        std::collections::HashMap<usize, Option<khymics_core::evidence::ProvenFact<super::semantic_resolvers::CallTargetBinding>>>,
    >,
    /// 每条访存指令解析出的字段事实：同一条指令在降层/类型推断里被反复查询。
    pub(crate) resolved_fields: std::cell::RefCell<
        std::collections::HashMap<usize, Option<khymics_core::evidence::ProvenFact<super::semantic_resolvers::FieldOffsetBinding>>>,
    >,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbiRegisterDomain {
    Integer,
    Float,
    SimdVector,
    Flags,
    StackPointer,
}

fn type_key(assembly: &str, namespace: &str, name: &str) -> TypeKey {
    TypeKey::new(assembly, namespace, name)
}

pub(crate) static C_LOWER_BLOCK: crate::prof::Counter = crate::prof::Counter::new("lower.block");
pub(crate) static C_LOWER_OP: crate::prof::Counter = crate::prof::Counter::new("lower.op");
pub(crate) static C_LOWER_OP_CALL: crate::prof::Counter = crate::prof::Counter::new("lower.op.call");
pub(crate) static C_LOWER_OP_LOAD: crate::prof::Counter = crate::prof::Counter::new("lower.op.load");
pub(crate) static C_LOWER_OP_STORE: crate::prof::Counter = crate::prof::Counter::new("lower.op.store");
pub(crate) static C_LOWER_OP_BRANCH: crate::prof::Counter = crate::prof::Counter::new("lower.op.branch");
pub(crate) static C_LOWER_OP_RETURN: crate::prof::Counter = crate::prof::Counter::new("lower.op.return");
pub(crate) static C_LOWER_OP_PHI: crate::prof::Counter = crate::prof::Counter::new("lower.op.phi");
pub(crate) static C_LOWER_OP_COPY: crate::prof::Counter = crate::prof::Counter::new("lower.op.copy");
pub(crate) static C_LOWER_OP_ARITH: crate::prof::Counter = crate::prof::Counter::new("lower.op.arith");
pub(crate) static C_LOWER_OP_OTHER: crate::prof::Counter = crate::prof::Counter::new("lower.op.other");
pub(crate) static C_LD_USAGE: crate::prof::Counter = crate::prof::Counter::new("ld.usage");
pub(crate) static C_LD_FLOATLIT: crate::prof::Counter = crate::prof::Counter::new("ld.floatlit");
pub(crate) static C_LD_RESOLVE_FIELD: crate::prof::Counter = crate::prof::Counter::new("ld.resolve_field");
pub(crate) static C_LD_CREATE_FIELD: crate::prof::Counter = crate::prof::Counter::new("ld.create_field");
pub(crate) static C_LD_ARRAY_LENGTH: crate::prof::Counter = crate::prof::Counter::new("ld.array_length");
pub(crate) static C_LD_ARRAY_ELEM_ADDR: crate::prof::Counter = crate::prof::Counter::new("ld.array_elem_addr");
pub(crate) static C_LD_ARRAY_ELEM_SCALED: crate::prof::Counter = crate::prof::Counter::new("ld.array_elem_scaled");
pub(crate) static C_LD_ARRAY_ALLOC_SLOT: crate::prof::Counter = crate::prof::Counter::new("ld.array_alloc_slot");
pub(crate) static C_LD_TYPED_ARRAY_ELEM: crate::prof::Counter = crate::prof::Counter::new("ld.typed_array_elem");
pub(crate) static C_LD_NESTED_VALUE: crate::prof::Counter = crate::prof::Counter::new("ld.nested_value");

impl<'a> SemanticLoweringSession<'a> {
    pub(crate) fn resolved_field(
        &self,
        operation: &SsaOperation,
    ) -> Option<khymics_core::evidence::ProvenFact<super::semantic_resolvers::FieldOffsetBinding>> {
        let key = operation as *const SsaOperation as usize;
        if let Some(known) = self.resolved_fields.borrow().get(&key) {
            return known.clone();
        }
        let computed = self
            .resolvers
            .fields
            .as_ref()
            .and_then(|fields| fields.resolve_field(self.source, operation));
        self.resolved_fields.borrow_mut().insert(key, computed.clone());
        computed
    }

    pub(crate) fn resolved_call(
        &self,
        operation: &SsaOperation,
    ) -> Option<khymics_core::evidence::ProvenFact<super::semantic_resolvers::CallTargetBinding>> {
        let key = operation as *const SsaOperation as usize;
        if let Some(known) = self.resolved_calls.borrow().get(&key) {
            return known.clone();
        }
        let computed = self
            .resolvers
            .calls
            .as_ref()
            .and_then(|calls| calls.resolve_call(self.source, operation));
        self.resolved_calls.borrow_mut().insert(key, computed.clone());
        computed
    }

    pub(crate) fn pointer_size(&self) -> i32 {
        if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        }
    }

    pub(crate) fn pointer_bits(&self) -> i32 {
        self.pointer_size() * 8
    }

    pub(crate) fn implicit_zero_extend_32_to_64(&self) -> bool {
        khymics_frontend::disasm::call_abi::current_architecture()
            != TargetArchitecture::Arm32
    }

    pub(crate) fn is_stack_pointer_register(&self, register: &str) -> bool {
        let register = register.trim();
        if register.is_empty() {
            return false;
        }
        match khymics_frontend::disasm::call_abi::current_architecture() {
            TargetArchitecture::Arm32 => {
                register.eq_ignore_ascii_case("sp") || register.eq_ignore_ascii_case("r13")
            }
            TargetArchitecture::Arm64 => {
                register.eq_ignore_ascii_case("sp") || register.eq_ignore_ascii_case("wsp")
            }
            TargetArchitecture::X64 => {
                register.eq_ignore_ascii_case("rsp")
                    || register.eq_ignore_ascii_case("esp")
                    || register.eq_ignore_ascii_case("sp")
                    || register.eq_ignore_ascii_case("spl")
            }
        }
    }

    fn classify_register(&self, register: &str) -> Option<(i32, AbiRegisterDomain)> {
        let register = register.trim();
        if register.is_empty() {
            return None;
        }
        let lower = register.to_ascii_lowercase();
        if self.is_stack_pointer_register(&lower) {
            let width = match lower.as_str() {
                "spl" => 8,
                "wsp" | "esp" => 32,
                _ => self.pointer_bits(),
            };
            return Some((width, AbiRegisterDomain::StackPointer));
        }
        match khymics_frontend::disasm::call_abi::current_architecture() {
            TargetArchitecture::Arm64 => {
                if lower == "xzr" || lower == "wzr" {
                    return Some((
                        if lower.starts_with('w') { 32 } else { 64 },
                        AbiRegisterDomain::Integer,
                    ));
                }
                if lower == "lr" || lower == "fp" {
                    return Some((64, AbiRegisterDomain::Integer));
                }
                if let Some(rest) = lower.strip_prefix('x').or_else(|| lower.strip_prefix('w'))
                    && !rest.is_empty()
                    && rest.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(index) = rest.parse::<i32>()
                    && (0..=30).contains(&index)
                {
                    return Some((
                        if lower.starts_with('w') { 32 } else { 64 },
                        AbiRegisterDomain::Integer,
                    ));
                }
                let prefix = lower.as_bytes()[0] as char;
                if matches!(prefix, 'v' | 'q' | 'd' | 's' | 'h' | 'b') {
                    let rest = &lower[1..];
                    if !rest.is_empty()
                        && rest.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = rest.parse::<i32>()
                        && (0..=31).contains(&index)
                    {
                        let width = match prefix {
                            'b' => 8,
                            'h' => 16,
                            's' => 32,
                            'd' => 64,
                            _ => 128,
                        };
                        let domain = if width <= 64 {
                            AbiRegisterDomain::Float
                        } else {
                            AbiRegisterDomain::SimdVector
                        };
                        return Some((width, domain));
                    }
                }
                None
            }
            TargetArchitecture::Arm32 => {
                if matches!(
                    lower.as_str(),
                    "lr" | "r14" | "pc" | "r15" | "fp" | "r11" | "ip" | "r12"
                ) {
                    return Some((32, AbiRegisterDomain::Integer));
                }
                if let Some(rest) = lower.strip_prefix('r')
                    && !rest.is_empty()
                    && rest.bytes().all(|byte| byte.is_ascii_digit())
                    && let Ok(index) = rest.parse::<i32>()
                    && (0..=12).contains(&index)
                {
                    return Some((32, AbiRegisterDomain::Integer));
                }
                let prefix = lower.as_bytes()[0] as char;
                if matches!(prefix, 's' | 'd' | 'q') {
                    let rest = &lower[1..];
                    if !rest.is_empty()
                        && rest.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = rest.parse::<i32>()
                    {
                        let (width, domain, max_index) = match prefix {
                            's' => (32, AbiRegisterDomain::Float, 31),
                            'd' => (64, AbiRegisterDomain::Float, 31),
                            _ => (128, AbiRegisterDomain::SimdVector, 15),
                        };
                        if (0..=max_index).contains(&index) {
                            return Some((width, domain));
                        }
                    }
                }
                None
            }
            TargetArchitecture::X64 => {
                if lower == "rflags" || lower == "eflags" || lower == "flags" {
                    return Some((4, AbiRegisterDomain::Flags));
                }
                for (prefix, width, domain) in [
                    ("xmm", 128, AbiRegisterDomain::Float),
                    ("ymm", 256, AbiRegisterDomain::SimdVector),
                    ("zmm", 512, AbiRegisterDomain::SimdVector),
                ] {
                    if let Some(rest) = lower.strip_prefix(prefix)
                        && !rest.is_empty()
                        && rest.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = rest.parse::<i32>()
                        && (0..=31).contains(&index)
                    {
                        return Some((width, domain));
                    }
                }
                if lower.starts_with("st")
                    && lower.len() == 3
                    && lower.as_bytes()[2].is_ascii_digit()
                    && lower.as_bytes()[2] <= b'7'
                {
                    return Some((80, AbiRegisterDomain::Float));
                }
                let gpr_width = match lower.as_str() {
                    "rax" | "rcx" | "rdx" | "rbx" | "rbp" | "rsi" | "rdi" | "rip" => Some(64),
                    "eax" | "ecx" | "edx" | "ebx" | "ebp" | "esi" | "edi" | "eip" => Some(32),
                    "ax" | "cx" | "dx" | "bx" | "bp" | "si" | "di" => Some(16),
                    "al" | "ah" | "cl" | "ch" | "dl" | "dh" | "bl" | "bh" | "bpl" | "sil"
                    | "dil" => Some(8),
                    _ => None,
                };
                if let Some(width) = gpr_width {
                    return Some((width, AbiRegisterDomain::Integer));
                }
                if let Some(rest) = lower.strip_prefix('r') {
                    let (digits, width) = match rest.as_bytes().last().copied() {
                        Some(b'd') => (&rest[..rest.len() - 1], 32),
                        Some(b'w') => (&rest[..rest.len() - 1], 16),
                        Some(b'b') => (&rest[..rest.len() - 1], 8),
                        _ => (rest, 64),
                    };
                    if !digits.is_empty()
                        && digits.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = digits.parse::<i32>()
                        && (8..=15).contains(&index)
                    {
                        return Some((width, AbiRegisterDomain::Integer));
                    }
                }
                None
            }
        }
    }

    pub(crate) fn try_get_operand_register_width(&self, operand_text: Option<&str>) -> Option<i32> {
        let operand_text = operand_text?;
        if operand_text.trim().is_empty() {
            return None;
        }
        let mut first = operand_text.split(',').next()?.trim();
        if first.is_empty() || first.starts_with('[') || first.starts_with('#') {
            return None;
        }
        if let Some(space) = first.find(' ') {
            first = &first[..space];
        }
        self.classify_register(first).map(|(width, _)| width)
    }

    pub(crate) fn is_general_purpose_register(&self, register: &str) -> bool {
        let register = register.trim();
        if register.is_empty() || self.is_stack_pointer_register(register) {
            return false;
        }
        if let Some((_, domain)) = self.classify_register(register) {
            return domain == AbiRegisterDomain::Integer;
        }
        if khymics_frontend::disasm::call_abi::current_architecture()
            == TargetArchitecture::Arm32
        {
            let lower = register.to_ascii_lowercase();
            if let Some(rest) = lower.strip_prefix('x').or_else(|| lower.strip_prefix('w'))
                && !rest.is_empty()
                && rest.bytes().all(|byte| byte.is_ascii_digit())
                && let Ok(index) = rest.parse::<i32>()
            {
                return (0..=30).contains(&index);
            }
        }
        false
    }

    pub(crate) fn is_vector_or_float_register(&self, register: &str) -> bool {
        let register = register.trim();
        if register.is_empty() {
            return false;
        }
        if let Some((_, domain)) = self.classify_register(register) {
            return matches!(
                domain,
                AbiRegisterDomain::Float | AbiRegisterDomain::SimdVector
            );
        }
        if khymics_frontend::disasm::call_abi::current_architecture()
            == TargetArchitecture::Arm32
        {
            let lower = register.to_ascii_lowercase();
            if let Some(rest) = lower.strip_prefix('v')
                && !rest.is_empty()
                && rest.bytes().all(|byte| byte.is_ascii_digit())
                && let Ok(index) = rest.parse::<i32>()
            {
                return (0..=31).contains(&index);
            }
        }
        false
    }

    pub(crate) fn is_canonical_argument_register(&self, register: &str) -> bool {
        let register = register.trim().to_ascii_lowercase();
        if register.is_empty() {
            return false;
        }
        match khymics_frontend::disasm::call_abi::current_architecture() {
            TargetArchitecture::Arm64 => {
                if let Some(rest) = register.strip_prefix('x').or_else(|| register.strip_prefix('w'))
                    && let Ok(index) = rest.parse::<i32>()
                {
                    return (0..=8).contains(&index);
                }
                let bytes = register.as_bytes();
                if bytes.len() == 2
                    && matches!(bytes[0], b'v' | b'q' | b'd' | b's' | b'h' | b'b')
                {
                    let index = i32::from(bytes[1]) - i32::from(b'0');
                    return (0..=7).contains(&index);
                }
                false
            }
            TargetArchitecture::Arm32 => {
                for (prefix, max_index) in [
                    ('r', 3),
                    ('x', 3),
                    ('w', 3),
                    ('s', 15),
                    ('d', 7),
                    ('v', 7),
                ] {
                    if let Some(rest) = register.strip_prefix(prefix)
                        && !rest.is_empty()
                        && rest.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = rest.parse::<i32>()
                        && (0..=max_index).contains(&index)
                    {
                        return true;
                    }
                }
                false
            }
            TargetArchitecture::X64 => {
                if matches!(
                    register.as_str(),
                    "rdi" | "edi" | "di" | "dil" | "rsi" | "esi" | "si" | "sil" | "rdx"
                        | "edx" | "dx" | "dl" | "dh" | "rcx" | "ecx" | "cx" | "cl" | "ch"
                        | "r8" | "r8d" | "r8w" | "r8b" | "r9" | "r9d" | "r9w" | "r9b"
                ) {
                    return true;
                }
                for prefix in ["xmm", "ymm"] {
                    if let Some(rest) = register.strip_prefix(prefix)
                        && !rest.is_empty()
                        && rest.bytes().all(|byte| byte.is_ascii_digit())
                        && let Ok(index) = rest.parse::<i32>()
                    {
                        return (0..=7).contains(&index);
                    }
                }
                false
            }
        }
    }

    pub fn new(
        source: &'a SsaMethod,
        type_model: &'a dyn ISemanticTypeModel,
        resolvers: &'a SemanticResolverSet,
        helper_bindings: &'a HelperAddressBindingTable,
        jump_tables: Option<JumpTableRegistry>,
    ) -> Self {
        let method_model = FullySharedGenericAbi::with_private_return_buffer(
            source,
            type_model.describe_method(source),
        );
        let mut used_inputs: IndexSet<SsaValueId> = IndexSet::new();
        let mut defined_values: IndexSet<SsaValueId> = IndexSet::new();
        let abi_ref = resolvers.abi.clone();
        let native_lanes = resolvers
            .fact_db_adapters
            .as_ref()
            .and_then(|adapters| adapters.native_return_float_lanes(source.entry_address));
        for block in source.blocks.values() {
            for operation in block.operations.iter() {
                if operation.opcode == MachineOpcode::Return {
                    if !is_void_type(&method_model.return_type)
                        && !method_model.returns_through_shared_buffer()
                    {
                        let accepted = match &method_model.return_type {
                            TypeConstraint::ManagedValue { .. }
                                if !is_void_type(&method_model.return_type) =>
                            {
                                abi_ref.as_deref().and_then(|abi| {
                                    abi.try_classify_value_type_return(&method_model.return_type)
                                })
                            }
                            _ => None,
                        };
                        for index in return_input_indices_with_lanes(
                            &method_model.return_type,
                            accepted.as_ref(),
                            abi_ref.as_deref(),
                            native_lanes,
                        ) {
                            if (index as usize) < operation.inputs.len() {
                                used_inputs.insert(operation.inputs[index as usize]);
                            }
                        }
                    }
                } else {
                    used_inputs.extend(operation.inputs.iter().copied());
                    used_inputs.extend(operation.phi_inputs.iter().map(|input| input.value));
                }
                defined_values.extend(operation.outputs.iter().copied());
            }
        }
        // 调用之后读到的 v1..v3 是它返回值的元素：哪怕 v0 紧接着被覆盖，也得有那颗结果局部好接。
        // KilledBy（Expressions partial 的实例方法）在构造期先以本地 killers 表等价算出。
        let mut killers: IndexMap<SsaValueId, &SsaOperation> = IndexMap::new();
        for block in source.blocks.values() {
            for operation in block.operations.iter() {
                for kill in operation.kills.iter() {
                    killers.entry(*kill).or_insert(operation);
                }
            }
        }
        let killed_by = |id: &SsaValueId| killers.get(id);
        let extra: Vec<SsaValueId> = used_inputs
            .iter()
            .filter(|id| {
                !defined_values.contains(*id)
                    && source.values.get(*id).is_some_and(|value| {
                        matches!(vector_register_number(&value.variable), Some(1..=3))
                    })
            })
            .filter_map(|id| killed_by(id))
            .filter(|call| call.opcode == MachineOpcode::Call)
            .flat_map(|call| {
                call.outputs.iter().copied().filter(|output| {
                    source
                        .values
                        .get(output)
                        .is_some_and(|carried| vector_register_number(&carried.variable) == Some(0))
                })
            })
            .collect();
        let used_values: IndexSet<SsaValueId> = used_inputs.into_iter().chain(extra).collect();

        let next_synthetic_local = source.values.keys().map(|id| id.0).max().unwrap_or(-1) + 1;

        let mut session = Self {
            source,
            type_model,
            resolvers,
            helper_bindings,
            jump_tables,
            method_model,
            clobbered: IndexSet::new(),
            used_values,
            defined_values,
            phi_copies: IndexMap::new(),
            phi_edge_blocks: IndexMap::new(),
            exception_edges: IndexSet::new(),
            inferred: IndexMap::new(),
            previous_hints: None,
            next_synthetic_local,
            lower_op_micros: std::cell::Cell::new(0),
            current_block: None,
            coalesced: IndexMap::new(),
            web_sizes: std::cell::RefCell::new(None),
            operation_positions: std::cell::RefCell::new(None),
            definition_positions: std::cell::RefCell::new(None),
            killers: std::cell::RefCell::new(None),
            ssa_liveness: None,
            block_ordinals: None,
            successor_ordinals: None,
            reach_stack: None,
            reach_words: 0,
            semantic_types: std::cell::RefCell::new(IndexMap::new()),
            known_broadcasts: IndexMap::new(),
            wide_field_reads: std::cell::RefCell::new(IndexMap::new()),
            broadcast_proved: 0,
            broadcast_missed: 0,
            lane_folded: 0,
            offset_typed_values: 0,
            memory_facts_stored: 0,
            memory_facts_used: 0,
            phi_targets: None,
            slot_broadcasts: IndexMap::new(),
            exit_broadcasts: IndexMap::new(),
            any_stack_address_escaped: false,
            shifted_lanes: IndexMap::new(),
            hfa_carriers: std::cell::RefCell::new(IndexMap::new()),
            read_values_cache: std::cell::RefCell::new(None),
            resolved_calls: std::cell::RefCell::new(std::collections::HashMap::new()),
            resolved_fields: std::cell::RefCell::new(std::collections::HashMap::new()),
            consumers: std::cell::RefCell::new(None),
            dropped_frame_structure_return: std::cell::Cell::new(false),
            dropped_structure_return: None,
            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
            dropped_float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            phis_by_output: None,
            defining_operations: None,
            known_values_cell: std::cell::RefCell::new(IndexMap::new()),
            locals_cell: std::cell::RefCell::new(IndexMap::new()),
            // NOTE(port): 合成局部号的唯一存储是平铺的 `next_synthetic_local`
            // （全部使用点都是 `&mut self` 方法）；删掉恒定初值的 `next_synthetic_cell` 死分脑。
        };

        let trace_new = crate::cached_env!("IL2CPP_TRACE_PHASES") == Some("1");
        let new_clock = std::time::Instant::now();
        session.phi_copies = session.build_phi_copies();
        if trace_new {
            eprintln!(
                "[lower-new] phi_copies {}ms",
                new_clock.elapsed().as_millis()
            );
        }
        session.exception_edges = source
            .blocks
            .values()
            .flat_map(|block| {
                block.edges.iter().filter_map(move |edge| {
                    if edge.kind == ControlFlowEdgeKind::Exception {
                        edge.target.map(|target| (block.id, target))
                    } else {
                        None
                    }
                })
            })
            .collect();
        let mut next_block = source.blocks.keys().map(|id| id.0).max().unwrap_or(-1) + 1;
        let mut edges: Vec<(BlockId, BlockId)> = session
            .phi_copies
            .keys()
            .filter(|edge| !session.exception_edges.contains(*edge))
            .copied()
            .collect();
        edges.sort_by_key(|edge| (edge.0.0, edge.1.0));
        for edge in edges {
            session.phi_edge_blocks.insert(edge, next_block);
            next_block += 1;
        }
        let coalesce_clock = std::time::Instant::now();
        session.build_coalescing();
        if trace_new {
            eprintln!(
                "[lower-new] coalescing {}ms",
                coalesce_clock.elapsed().as_millis()
            );
        }

        if let Some(adapter) = &resolvers.value_type_hints {
            session.previous_hints = adapter.snapshot();
        }
        // 字段解析接上整方法的类型传播结果（按栈保存，Lower 结束/异常时恢复）。
        if let Some(adapter) = &resolvers.value_type_hints {
            let adapter = adapter.clone();
            let previous = session.previous_hints.clone();
            let infer_clock = std::time::Instant::now();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                session.infer_managed_types();
            }));
            if trace_new {
                eprintln!(
                    "[lower-new] infer {}ms",
                    infer_clock.elapsed().as_millis()
                );
            }
            if result.is_err() {
                adapter.restore(source, previous.as_ref());
                std::panic::resume_unwind(result.unwrap_err());
            }
            adapter.install(source, &session.inferred);
        } else {
            session.infer_managed_types();
        }
        session
    }

    pub fn lower(mut self) -> SemanticMethod {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.lower_core()));
        if let Some(adapter) = &self.resolvers.value_type_hints {
            let previous = self.previous_hints.clone();
            adapter.restore(self.source, previous.as_ref());
        }
        match result {
            Ok(method) => method,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    fn lower_core(&mut self) -> SemanticMethod {
        let mut parameters: Vec<SemanticParameterModel> = self.method_model.parameters.to_vec();
        parameters.sort_by_key(|parameter| parameter.index);
        let parameter_expressions: Vec<Arc<SemanticExpression>> = parameters
            .iter()
            .map(|parameter| self.create_parameter(parameter))
            .collect();

        self.bind_receiver();
        self.bind_runtime_method();
        self.bind_shared_generic_return();
        self.bind_structure_return();

        let mut result = SemanticMethod::new(
            self.source.method.clone(),
            self.method_model.is_static,
            self.method_model.return_type.clone(),
            Arc::from(
                parameter_expressions
                    .into_iter()
                    .map(|e| (*e).clone())
                    .collect::<Vec<_>>(),
            ),
        );
        result.entry_block_id = self.source.entry_block.0;
        for block in self.source.blocks.values() {
            for edge in block.edges.iter() {
                if edge.kind == ControlFlowEdgeKind::Exception
                    && let Some(target) = edge.target
                {
                    let is_cleanup = edge.is_cleanup_only.unwrap_or(false);
                    let action_offset = edge.exception_action_offset.unwrap_or(0);
                    let replace = match result.landing_pads.get(&target.0) {
                        None => true,
                        Some(existing) => existing.is_cleanup_only && !is_cleanup,
                    };
                    if replace {
                        result.landing_pads.insert(
                            target.0,
                            khymics_core::ir::LandingPadMetadata {
                                is_cleanup_only: is_cleanup,
                                action_offset,
                            },
                        );
                    }
                }
            }
        }

        let trace_phases = crate::cached_env!("IL2CPP_TRACE_PHASES") == Some("1");
        let progress_clock = std::time::Instant::now();
        let mut lowered_blocks = 0;
        let mut sorted_blocks: Vec<&khymics_core::ir::SsaBlock> =
            self.source.blocks.values().collect();
        sorted_blocks.sort_by_key(|block| block.id.0);
        for block in sorted_blocks {
            let lowered = self.lower_block(block);
            result.add_block(lowered);
            lowered_blocks += 1;
            if lowered_blocks % 1000 == 0 && trace_phases {
                eprintln!(
                    "[lower-progress] {} blocks {}ms",
                    lowered_blocks,
                    progress_clock.elapsed().as_millis()
                );
            }
        }
        if trace_phases {
            eprintln!(
                "[lower-phase] blocks-loop {}ms edges={} lower_op={}ms",
                progress_clock.elapsed().as_millis(),
                self.phi_edge_blocks.len(),
                self.lower_op_micros.get() / 1000
            );
        }

        let mut edge_blocks: Vec<((BlockId, BlockId), i32)> = self
            .phi_edge_blocks
            .iter()
            .map(|(edge, id)| (*edge, *id))
            .collect();
        edge_blocks.sort_by_key(|(_, id)| *id);
        for (edge, edge_block_id) in edge_blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            self.emit_phi_copies(edge.0, edge.1, &mut statements, None);
            let mut evidence = EvidenceSet::empty();
            if let Some(copies) = self.phi_copies.get(&edge) {
                for copy in copies.iter() {
                    evidence = evidence.union(&copy.evidence);
                }
            }
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: edge.1.0,
                },
                evidence,
            });
            result.add_block(SemanticBlock::new(edge_block_id, statements));
        }
        if trace_phases {
            eprintln!(
                "[lower-phase] phi-edges {}ms",
                progress_clock.elapsed().as_millis()
            );
        }

        result.diagnostics.extend_from(&self.source.diagnostics);

        let expanded = Self::expand_replicated_vector_stores(result);
        if crate::cached_env!("IL2CPP_TRACE_LANE") == Some("1")
            && (self.broadcast_proved > 0 || self.broadcast_missed > 0)
        {
            eprintln!(
                "[lane-fact] {} 落地事实={} 折 lane={} 内存事实={}/{} 查={}",
                self.source.method,
                self.broadcast_proved,
                self.lane_folded,
                self.memory_facts_stored,
                self.memory_facts_used,
                self.broadcast_missed
            );
        }
        if trace_phases {
            eprintln!(
                "[lower-phase] expand-vector-stores {}ms",
                progress_clock.elapsed().as_millis()
            );
        }

        // 隐藏实参排到了入口栈上（用户实参把 x0–x7 占满）：从那一格读出来的就是 MethodInfo* / il2cppRetVal。
        super::incoming_stack_argument::IncomingStackArgumentFolding::bind_hidden_arguments(
            &expanded,
            self.method_model.runtime_method_stack_offset,
            self.method_model.shared_generic_return_stack_offset,
        )
    }

    /// 多通道立即数赋给局部之后，`str q` 的实参只是那个局部。
    /// 定义是 `lane_splat` 时，存出去的是每一条 lane 都相同的向量。
    fn expand_replicated_vector_stores(method: SemanticMethod) -> SemanticMethod {
        // 只有被赋成 lane_splat/dup（或从这样的局部转手）的局部才可能解出复制向量：
        // 先扫一遍收出候选集，其余实参不必走 `reaching`（那要克隆整颗表达式）。
        let mut replicated_locals: IndexSet<i32> = IndexSet::new();
        loop {
            let mut grew = false;
            for block in method.blocks.iter() {
                for statement in block.statements.iter() {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        continue;
                    };
                    if replicated_locals.contains(id) {
                        continue;
                    }
                    let candidate = Self::replicated_vector(value).is_some()
                        || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if replicated_locals.contains(source));
                    if candidate {
                        replicated_locals.insert(*id);
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for (index, statement) in block.statements.iter().enumerate() {
                let mut replaced: Option<SemanticStatement> = None;
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    value_count,
                    zero_from,
                } = &statement.kind
                    && matches!(name.as_ref(), "store.compound" | "store.unknown")
                {
                    let mut new_arguments: Vec<SemanticExpression> =
                        Vec::with_capacity(arguments.len());
                    let mut store_changed = false;
                    for argument in arguments.iter() {
                        let reached = if matches!(
                            &argument.kind,
                            SemanticExpressionKind::Local { id, .. } if replicated_locals.contains(id)
                        ) {
                            let arg_arc = Arc::new(argument.clone());
                            SemanticDefinitions::reaching(&arg_arc, &method, block, index, None)
                        } else {
                            Arc::new(argument.clone())
                        };
                        match Self::replicated_vector(&reached) {
                            Some(vector) => {
                                new_arguments.push((*vector).clone());
                                store_changed = true;
                            }
                            None => new_arguments.push(argument.clone()),
                        }
                    }
                    if store_changed {
                        replaced = Some(SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                }
                match replaced {
                    Some(new_statement) => {
                        if !changed {
                            statements.extend(block.statements[..index].iter().cloned());
                            changed = true;
                        }
                        statements.push(new_statement);
                    }
                    None => {
                        if changed {
                            statements.push(statement.clone());
                        }
                    }
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn replicated_vector(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup") || arguments.len() != 1 {
            return None;
        }
        let TypeConstraint::Float { width, .. } = &value.ty else {
            return None;
        };
        if *width < 64 {
            return None;
        }
        let scalar: SemanticExpression = Self::float_lane_scalar(&arguments[0]);
        let width = match &value.ty {
            TypeConstraint::Float { width, .. } => *width,
            _ => return None,
        };
        if !matches!(scalar.ty, TypeConstraint::Float { width, .. } if width <= 32) {
            return None;
        }
        let lanes = if width >= 128 { 4 } else { 2 };
        let type_name = if lanes == 2 { "Vector2" } else { "Vector4" };
        let key = type_key("UnityEngine.CoreModule.dll", "UnityEngine", type_name);
        let components: Vec<SemanticExpression> = (0..lanes).map(|_| scalar.clone()).collect();
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: key.clone(),
                arguments: Arc::from(components),
                parameter_types: Arc::from(Vec::new()),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            ty: TypeConstraint::ManagedValue {
                ty: key,
                evidence: value.evidence.clone(),
            },
            evidence: value.evidence.clone(),
        }))
    }

    fn create_parameter(&mut self, parameter: &SemanticParameterModel) -> Arc<SemanticExpression> {
        let evidence = parameter
            .source_value
            .and_then(|source_id| self.source.values.get(&source_id))
            .map(|value| value.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let view = self.csharp_view(&parameter.ty);
        let evidence = if let TypeConstraint::ManagedByRef { direction, .. } = &parameter.ty {
            ByRefParameterAccessFolding::tag(&evidence, *direction)
        } else {
            evidence
        };
        let name: Arc<str> = if parameter.name.trim().is_empty() {
            Arc::from(format!("arg{}", parameter.index))
        } else {
            parameter.name.clone()
        };
        let expression = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: parameter.index,
                name,
            },
            ty: view.clone(),
            evidence: evidence.clone(),
        });
        // 绑定要落在合流代表上：ValueCore 取值时先做 Representative(id) 再查 _knownValues。
        if let Some(id) = parameter.source_value {
            let representative = self.representative(id);
            self.known_values_cell
                .borrow_mut()
                .insert(representative, expression.clone());
            // 整颗占一颗寄存器的形参：入口时那颗寄存器里的值就是它。
            if parameter.component_values.is_empty() || parameter.component_values.len() == 1 {
                OriginScope::bind_entry(self.source, id, (*expression).clone());
            }
        }

        if !parameter.component_values.is_empty() {
            let count = HfaValuePacking::homogeneous_count(&view, self.resolvers.abi.as_deref());
            let element =
                HfaValuePacking::element_type(&view, self.resolvers.abi.as_deref(), &evidence);
            // 9–16 字节的非 HFA 值类型占两个通用寄存器：第二个是 8 字节高位字。
            let two_registers = count <= 1
                && parameter.component_values.len() == 2
                && self
                    .resolvers
                    .abi
                    .as_deref()
                    .and_then(|abi| abi.try_classify_value_type_return(&view))
                    .is_some_and(|layout| is_two_register_aggregate(Some(&layout)));
            for (index, component) in parameter.component_values.iter().enumerate() {
                let bound = if (index as i32) > 0 && (index as i32) < count {
                    HfaValuePacking::compound_part(&expression, index as i32, &element, &evidence)
                } else if count <= 1 && index == 1 {
                    match self.second_register(&expression, &evidence) {
                        Some(second) => second,
                        None if two_registers => {
                            RegisterLanes::load_lane(&expression, 1, &evidence)
                        }
                        _ => expression.clone(),
                    }
                } else if two_registers && index == 1 {
                    RegisterLanes::load_lane(&expression, 1, &evidence)
                } else {
                    expression.clone()
                };
                let representative = self.representative(*component);
                self.known_values_cell
                    .borrow_mut()
                    .insert(representative, bound);
            }
        }

        // 方法体里的形参按值用，签名仍要保留 byref。
        if khymics_core::ir::TypeConstraintShape::same(Some(&view), Some(&parameter.ty)) {
            expression
        } else {
            Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: parameter.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        }
    }

    /// 9–16 字节、不是 HFA 的结构体按值占 x(n):x(n+1) 两个通用寄存器。
    /// 第二个寄存器是偏移 8 处的唯一字段，或第 1 条 8 字节 lane。
    fn second_register(
        &self,
        parameter: &Arc<SemanticExpression>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: structure, .. } = &parameter.ty else {
            return None;
        };
        // C# 经 `_resolvers.Fields`（IFieldOffsetResolver）的 FindInstanceField 查；
        // Rust 装配把同一适配器分开填进 `fields` 与 `instance_fields` 两槽，先取后者、
        // 缺失时退回前者，不因槽位没填就静默放弃第二寄存器。
        let find_at_eight = |offset: i64| {
            if let Some(lookup) = self.resolvers.fields_adapter() {
                lookup.find_instance_field(
                    structure,
                    offset,
                    Some(&self.source.method.declaring_type),
                )
            } else {
                self.resolvers.fields.as_ref().and_then(|fields| {
                    fields.find_instance_field(
                        structure,
                        offset,
                        Some(&self.source.method.declaring_type),
                    )
                })
            }
        };
        if self.resolvers.fields_adapter().is_none() && self.resolvers.fields.is_none() {
            return None;
        }
        let Some(second) = find_at_eight(8) else {
            // 偏移 8 处没有字段：C# 照样返回第 1 条 8 字节 lane（SecondRegister 尾行），不是整颗值。
            return Some(RegisterLanes::load_lane(parameter, 1, evidence));
        };
        let all_same = (9..=15)
            .all(|offset| find_at_eight(offset).is_none_or(|other| other.key == second.key));
        if all_same {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: second.key.clone(),
                    receiver: Some(parameter.clone()),
                    is_static: false,
                },
                ty: second.ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        Some(RegisterLanes::load_lane(parameter, 1, evidence))
    }

    /// C# 视角下形参就是被引用的变量；签名里的 byref 记在证据里。
    fn csharp_view(&self, ty: &TypeConstraint) -> TypeConstraint {
        let TypeConstraint::ManagedByRef {
            ty: Some(key),
            evidence: byref_evidence,
            ..
        } = ty
        else {
            return ty.clone();
        };
        if let Some(primitive) =
            ByRefParameterAccessFolding::try_primitive_view(key, byref_evidence)
        {
            return primitive;
        }
        if self.is_reference_type_key(key) {
            TypeConstraint::ManagedReference {
                ty: Some(key.clone()),
                evidence: byref_evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: byref_evidence.clone(),
            }
        }
    }

    fn is_reference_type_key(&self, key: &TypeKey) -> bool {
        khymics_core::ir::ManagedArrayType::is_array_key(key)
            || self.resolvers.fields_adapter().is_some_and(|fields| {
                fields.is_value_type(key, Some(&self.source.method.declaring_type)) == Some(false)
            })
    }

    fn bind_receiver(&mut self) {
        let Some(receiver_id) = self.method_model.receiver_value else {
            return;
        };
        let evidence = self
            .source
            .values
            .get(&receiver_id)
            .map(|value| value.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        // C# 用 `OwnClassView` 写接收者类型（共享实例的体按泛型定义视图，经它查到的
        // 字段类型才分得清 TKey/TValue）；取不到才退回声明类型本身。
        let declaring = self
            .resolvers
            .runtime_structure_facts_adapter()
            .and_then(|facts| facts.own_class_view(&self.source.method.declaring_type))
            .unwrap_or_else(|| self.source.method.declaring_type.clone());
        let receiver = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Parameter {
                index: -1,
                name: Arc::from("this"),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(declaring),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
        if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
            let value = self.source.values.get(&receiver_id);
            eprintln!(
                "[bind-recv] method={} receiver_id={:?} rep={:?} var={:?}",
                self.source.method,
                receiver_id,
                self.representative(receiver_id),
                value.map(|value| (value.variable.to_string(), value.version, value.width))
            );
        }
        self.known_values_cell
            .borrow_mut()
            .insert(receiver_id, receiver.clone());
        OriginScope::bind_entry(self.source, receiver_id, (*receiver).clone());
    }

    /// 隐藏的 `const MethodInfo* method` 绑成 `runtime.methodinfo`。
    fn bind_runtime_method(&mut self) {
        let Some(method_id) = self.method_model.runtime_method_value else {
            return;
        };
        let evidence = self
            .source
            .values
            .get(&method_id)
            .map(|value| value.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let id = self.representative(method_id);
        if self.known_values_cell.borrow().contains_key(&id) {
            return;
        }
        let ty = type_key("mscorlib", "System.Reflection", "MethodInfo");
        let runtime_method = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("runtime.methodinfo"),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(ty),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        });
        self.known_values_cell
            .borrow_mut()
            .insert(id, runtime_method.clone());
        OriginScope::bind_entry(self.source, method_id, (*runtime_method).clone());
    }

    /// 完整泛型共享的 `il2cppRetVal` 绑成 `runtime.shared_return`。
    fn bind_shared_generic_return(&mut self) {
        let Some(return_id) = self.method_model.shared_generic_return_value else {
            return;
        };
        let evidence = self
            .source
            .values
            .get(&return_id)
            .map(|value| value.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let id = self.representative(return_id);
        if self.known_values_cell.borrow().contains_key(&id) {
            return;
        }
        self.known_values_cell.borrow_mut().insert(
            id,
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("runtime.shared_return"),
                    arguments: Arc::from(Vec::new()),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: TypeConstraint::NativePointer {
                    pointee: None,
                    address_space: MemoryRegion::UnknownHeap,
                    evidence: evidence.clone(),
                },
                evidence: evidence.clone(),
            }),
        );
    }

    /// AAPCS64 sret 槽（入口 x8）绑成返回类型的局部。
    fn bind_structure_return(&mut self) {
        let Some(return_id) = self.method_model.structure_return_value else {
            return;
        };
        let evidence = self
            .source
            .values
            .get(&return_id)
            .map(|value| value.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let id = self.representative(return_id);
        if crate::cached_env!("IL2CPP_DEBUG_BIND").is_some() {
            let value = self.source.values.get(&return_id);
            eprintln!(
                "[bind-sret] method={} return_id={:?} rep={:?} known={} var={:?}",
                self.source.method,
                return_id,
                id,
                self.known_values_cell.borrow().contains_key(&id),
                value.map(|value| (value.variable.to_string(), value.version, value.width))
            );
        }
        if self.known_values_cell.borrow().contains_key(&id) {
            return;
        }
        self.known_values_cell.borrow_mut().insert(
            id,
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: id.0,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: self.method_model.return_type.clone(),
                evidence: evidence.clone(),
            }),
        );
    }

    fn lower_block(&mut self, block: &khymics_core::ir::SsaBlock) -> SemanticBlock {
        C_LOWER_BLOCK.time(|| self.lower_block_inner(block))
    }

    fn lower_block_inner(&mut self, block: &khymics_core::ir::SsaBlock) -> SemanticBlock {
        if crate::cached_env!("IL2CPP_TRACE_LOWER_PROGRESS").is_some() {
            eprintln!("[lower-block {}] ops={}", block.id.0, block.operations.len());
        }
        let trace_phases = crate::cached_env!("IL2CPP_TRACE_PHASES") == Some("1");
        self.current_block = Some(block.id);
        self.slot_broadcasts.clear();
        for (key, value) in self.agreed_predecessor_broadcasts(block) {
            self.slot_broadcasts.insert(key, value);
        }

        let mut statements: Vec<SemanticStatement> = Vec::new();
        let exception_targets = self.exception_targets(block);
        let throw_index: i32 = if exception_targets.is_empty() {
            -1
        } else {
            Self::throw_site_index(block) as i32
        };
        let mut sunk = exception_targets.is_empty();
        for (index, operation) in block.operations.iter().enumerate() {
            if operation.opcode == MachineOpcode::Phi {
                continue;
            }
            if index as i32 == throw_index {
                let saved_collisions = self.save_exception_phi_collisions(
                    block,
                    &exception_targets,
                    throw_index as usize,
                    operation,
                    &mut statements,
                );
                self.sink_exception_phi_copies(
                    block,
                    &exception_targets,
                    &mut statements,
                    Some(operation),
                );
                sunk = true;
                let overridden: Option<Vec<(SsaValueId, Option<Arc<SemanticExpression>>)>> =
                    saved_collisions
                        .as_ref()
                        .filter(|saved| !saved.is_empty())
                        .map(|saved| {
                            saved
                                .iter()
                                .map(|(rep, _, _)| {
                                    let previous =
                                        self.known_values_cell.borrow().get(rep).cloned();
                                    (*rep, previous)
                                })
                                .collect()
                        });
                if let Some(saved) = &saved_collisions {
                    for (rep, temp, _) in saved {
                        self.known_values_cell
                            .borrow_mut()
                            .insert(*rep, temp.clone());
                    }
                }
                self.lower_operation(block, operation, &mut statements);
                if let Some(overridden) = overridden {
                    for (rep, previous) in overridden {
                        match previous {
                            None => {
                                self.known_values_cell.borrow_mut().shift_remove(&rep);
                            }
                            Some(value) => {
                                self.known_values_cell.borrow_mut().insert(rep, value);
                            }
                        }
                    }
                    if let Some(saved) = &saved_collisions {
                        for (_, temp, restore_target) in saved {
                            if let Some(restore) = restore_target {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: restore.clone(),
                                        value: temp.clone(),
                                    },
                                    evidence: operation.evidence.clone(),
                                });
                            }
                        }
                    }
                }
                continue;
            }
            if trace_phases {
                let op_started = std::time::Instant::now();
                self.lower_operation(block, operation, &mut statements);
                self.lower_op_micros
                    .set(self.lower_op_micros.get() + op_started.elapsed().as_micros());
            } else {
                self.lower_operation(block, operation, &mut statements);
            }
        }

        if !sunk {
            self.sink_exception_phi_copies(block, &exception_targets, &mut statements, None);
        }

        if !Self::has_terminator(&statements) {
            let successors = Self::successor_targets(block);
            if successors.len() == 1 {
                let evidence = Self::edge_evidence(block);
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: self.redirect_target(block.id, successors[0]).0,
                    },
                    evidence,
                });
            } else if successors.len() > 1 {
                let evidence = Self::edge_evidence(block);
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::IndirectBranch {
                        target: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unknown {
                                reason: Arc::from("无显式终结符的 SSA 块存在多个后继"),
                                address: None,
                            },
                            ty: TypeConstraint::NativePointer {
                                pointee: None,
                                address_space: MemoryRegion::UnknownHeap,
                                evidence: evidence.clone(),
                            },
                            evidence: evidence.clone(),
                        }),
                    },
                    evidence,
                });
            } else if Self::ends_in_proven_no_return_call(block) {
                statements.push(self.no_return_terminator(block));
            }
        }

        self.exit_broadcasts
            .insert(block.id, self.slot_broadcasts.clone());
        let mut exception_successors: Vec<i32> = block
            .edges
            .iter()
            .filter(|edge| edge.kind == ControlFlowEdgeKind::Exception)
            .filter_map(|edge| edge.target)
            .map(|target| self.redirect_target(block.id, target).0)
            .collect();
        exception_successors.sort();
        exception_successors.dedup();
        SemanticBlock {
            id: block.id.0,
            statements: Arc::from(statements),
            exception_successors: Arc::from(exception_successors),
        }
    }

    fn ends_in_proven_no_return_call(block: &khymics_core::ir::SsaBlock) -> bool {
        block.operations.last().is_some_and(|last| {
            last.attributes
                .as_ref()
                .and_then(|attrs| attrs.get("noreturn"))
                .is_some_and(|flag| flag.as_ref() == "true")
        })
    }

    fn no_return_terminator(&self, block: &khymics_core::ir::SsaBlock) -> SemanticStatement {
        let evidence = Self::edge_evidence(block);
        let exception_type = type_key(
            "System.Private.CoreLib",
            "System",
            "InvalidOperationException",
        );
        let string_type = TypeConstraint::ManagedReference {
            ty: Some(type_key("System.Private.CoreLib", "System", "String")),
            evidence: evidence.clone(),
        };
        SemanticStatement {
            kind: SemanticStatementKind::Throw {
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: exception_type.clone(),
                        arguments: Arc::from(vec![SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: ConstValue::Str(Arc::from(format!(
                                    "B{} {}",
                                    block.id.0,
                                    khymics_core::ir::SyntheticNoreturn::MESSAGE_MARKER
                                ))),
                                written_to_register: false,
                            },
                            ty: string_type,
                            evidence: evidence.clone(),
                        }]),
                        parameter_types: Arc::from(Vec::new()),
                        members: Arc::from(Vec::new()),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: TypeConstraint::ManagedReference {
                        ty: Some(exception_type),
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                }),
                runtime_raised: false,
                is_rethrow: false,
            },
            evidence,
        }
    }

    fn has_terminator(statements: &[SemanticStatement]) -> bool {
        statements.last().is_some_and(|last| {
            matches!(
                last.kind,
                SemanticStatementKind::Return { .. }
                    | SemanticStatementKind::Throw { .. }
                    | SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
            )
        })
    }

    pub(crate) fn successor_targets(block: &khymics_core::ir::SsaBlock) -> Vec<BlockId> {
        let mut targets: Vec<BlockId> = if !block.edges.is_empty() {
            block
                .edges
                .iter()
                .filter(|edge| edge.target.is_some() && edge.kind != ControlFlowEdgeKind::Exception)
                .map(|edge| edge.target.unwrap())
                .collect()
        } else {
            block.successors.to_vec()
        };
        targets.sort_by_key(|target| target.0);
        targets.dedup();
        targets
    }

    fn save_exception_phi_collisions(
        &mut self,
        block: &khymics_core::ir::SsaBlock,
        exception_targets: &[BlockId],
        throw_index: usize,
        throw_site: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) -> Option<
        Vec<(
            SsaValueId,
            Arc<SemanticExpression>,
            Option<Arc<SemanticExpression>>,
        )>,
    > {
        let clobbered_by_call: IndexSet<SsaValueId> = throw_site.outputs.iter().copied().collect();
        let mut written_reps: IndexSet<SsaValueId> = IndexSet::new();
        for target in exception_targets {
            let Some(copies) = self.phi_copies.get(&(block.id, *target)) else {
                continue;
            };
            for copy in copies.iter() {
                if clobbered_by_call.contains(&copy.source) {
                    continue;
                }
                let src_rep = self.representative(copy.source);
                let tgt_rep = self.representative(copy.target);
                if src_rep != tgt_rep {
                    written_reps.insert(tgt_rep);
                }
            }
        }
        if written_reps.is_empty() {
            return None;
        }
        let input_reps: IndexSet<SsaValueId> = throw_site
            .inputs
            .iter()
            .map(|input| self.representative(*input))
            .collect();
        let output_reps: IndexSet<SsaValueId> = throw_site
            .outputs
            .iter()
            .map(|output| self.representative(*output))
            .collect();
        let live_in = self.liveness().live_in.clone();
        let mut normal_live_reps: IndexSet<SsaValueId> = IndexSet::new();
        for succ in Self::successor_targets(block) {
            if let Some(live) = live_in.get(&succ) {
                for value in live.iter() {
                    normal_live_reps.insert(self.representative(value));
                }
            }
            if let Some(succ_block) = self.source.blocks.get(&succ) {
                for op in succ_block.operations.iter() {
                    if op.opcode != MachineOpcode::Phi {
                        break;
                    }
                    for phi_input in op.phi_inputs.iter() {
                        if phi_input.predecessor == block.id {
                            normal_live_reps.insert(self.representative(phi_input.value));
                        }
                    }
                }
            }
        }
        let mut defined_after_throw: IndexSet<SsaValueId> = output_reps.clone();
        for after_index in (throw_index + 1)..block.operations.len() {
            let after_op = &block.operations[after_index];
            for input in after_op.inputs.iter() {
                let rep = self.representative(*input);
                if !defined_after_throw.contains(&rep) {
                    normal_live_reps.insert(rep);
                }
            }
            for output in after_op.outputs.iter() {
                defined_after_throw.insert(self.representative(*output));
            }
        }
        let mut saved: Vec<(
            SsaValueId,
            Arc<SemanticExpression>,
            Option<Arc<SemanticExpression>>,
        )> = Vec::new();
        for rep in written_reps {
            let used_by_throw_site = input_reps.contains(&rep);
            let live_on_normal = normal_live_reps.contains(&rep) && !output_reps.contains(&rep);
            if !used_by_throw_site && !live_on_normal {
                continue;
            }
            let current = self.value(rep);
            let temp_id = self.next_synthetic_local;
            self.next_synthetic_local += 1;
            let temp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: temp_id,
                    preferred_name: Some(Arc::from(format!("exc_save_{}", temp_id))),
                    ssa_identity: 0,
                },
                ty: current.ty.clone(),
                evidence: throw_site.evidence.clone(),
            });
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: current.clone(),
                },
                evidence: throw_site.evidence.clone(),
            });
            let restore_target =
                if live_on_normal && Self::is_assignable_exception_restore_target(&current) {
                    Some(current.clone())
                } else {
                    None
                };
            saved.push((rep, temp, restore_target));
        }
        if saved.is_empty() { None } else { Some(saved) }
    }

    fn is_assignable_exception_restore_target(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0)
    }

    fn sink_exception_phi_copies(
        &mut self,
        block: &khymics_core::ir::SsaBlock,
        exception_targets: &[BlockId],
        statements: &mut Vec<SemanticStatement>,
        throw_site: Option<&SsaOperation>,
    ) {
        if exception_targets.len() <= 1 {
            for target in exception_targets {
                self.emit_phi_copies(block.id, *target, statements, throw_site);
            }
            return;
        }
        let mut combined: Vec<PhiEdgeCopy> = Vec::new();
        let mut seen_pairs: IndexSet<(SsaValueId, SsaValueId)> = IndexSet::new();
        for target in exception_targets {
            let Some(copies) = self.phi_copies.get(&(block.id, *target)) else {
                continue;
            };
            for copy in copies.iter() {
                let pair = (
                    self.representative(copy.source),
                    self.representative(copy.target),
                );
                if pair.0 != pair.1 && seen_pairs.insert(pair) {
                    combined.push(copy.clone());
                }
            }
        }
        self.emit_phi_copy_list(&combined, statements, throw_site);
    }

    fn throw_site_index(block: &khymics_core::ir::SsaBlock) -> usize {
        for index in (0..block.operations.len()).rev() {
            if matches!(
                block.operations[index].opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) {
                return index;
            }
        }
        block.operations.len() - 1
    }

    pub(crate) fn exception_targets(&self, block: &khymics_core::ir::SsaBlock) -> Vec<BlockId> {
        let mut targets: Vec<BlockId> = block
            .edges
            .iter()
            .filter(|edge| edge.kind == ControlFlowEdgeKind::Exception)
            .filter_map(|edge| edge.target)
            .collect();
        targets.sort_by_key(|target| target.0);
        targets.dedup();
        targets
    }

    fn redirect_jump_table_edges(&self, source: BlockId, evidence: &EvidenceSet) {
        let Some(registry) = &self.jump_tables else {
            return;
        };
        let remap: IndexMap<i32, i32> = self
            .phi_edge_blocks
            .iter()
            .filter(|(edge, _)| edge.0 == source)
            .map(|(edge, value)| (edge.1.0, *value))
            .collect();
        let mut addresses: Vec<u64> = Vec::new();
        for item in evidence.items() {
            if let Some(address) = item.address_start
                && registry.try_get(address).is_some()
                && !addresses.contains(&address)
            {
                addresses.push(address);
            }
        }
        if !remap.is_empty() && addresses.len() == 1 {
            registry.remap_cases(
                addresses[0],
                &remap
                    .iter()
                    .map(|(k, v)| (*k, *v))
                    .collect::<std::collections::HashMap<_, _>>(),
            );
        }
    }

    fn redirect_target(&self, source: BlockId, target: BlockId) -> BlockId {
        match self.phi_edge_blocks.get(&(source, target)) {
            Some(edge_block) => BlockId(*edge_block),
            None => target,
        }
    }

    fn edge_evidence(block: &khymics_core::ir::SsaBlock) -> EvidenceSet {
        block
            .operations
            .last()
            .map(|operation| operation.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty)
    }

    fn build_phi_copies(&mut self) -> IndexMap<(BlockId, BlockId), Arc<[PhiEdgeCopy]>> {
        let mut result: IndexMap<(BlockId, BlockId), Vec<PhiEdgeCopy>> = IndexMap::new();
        let blocks: Vec<khymics_core::ir::SsaBlock> =
            self.source.blocks.values().cloned().collect();
        for block in &blocks {
            for operation in block.operations.iter() {
                if operation.opcode != MachineOpcode::Phi || operation.outputs.len() != 1 {
                    continue;
                }
                for input in operation.phi_inputs.iter() {
                    let edge = (input.predecessor, block.id);
                    let temporary_id = self.next_synthetic_local;
                    self.next_synthetic_local += 1;
                    result.entry(edge).or_default().push(PhiEdgeCopy {
                        target: operation.outputs[0],
                        source: input.value,
                        temporary_id,
                        evidence: operation.evidence.clone(),
                    });
                }
            }
        }
        result
            .into_iter()
            .map(|(edge, copies)| (edge, Arc::from(copies)))
            .collect()
    }

    fn emit_phi_copies(
        &mut self,
        source_block: BlockId,
        target_block: BlockId,
        statements: &mut Vec<SemanticStatement>,
        throw_site: Option<&SsaOperation>,
    ) {
        let Some(copies) = self.phi_copies.get(&(source_block, target_block)).cloned() else {
            return;
        };
        self.emit_phi_copy_list(&copies, statements, throw_site);
    }

    fn emit_phi_copy_list(
        &mut self,
        copies_in: &[PhiEdgeCopy],
        statements: &mut Vec<SemanticStatement>,
        throw_site: Option<&SsaOperation>,
    ) {
        let mut copies: Vec<PhiEdgeCopy> = copies_in
            .iter()
            .filter(|copy| self.representative(copy.source) != self.representative(copy.target))
            .cloned()
            .collect();
        if let Some(throw_site) = throw_site {
            let clobbered: IndexSet<SsaValueId> = throw_site.outputs.iter().copied().collect();
            copies.retain(|copy| !clobbered.contains(&copy.source));
        }
        if copies.is_empty() {
            return;
        }
        let sources: IndexSet<SsaValueId> = copies
            .iter()
            .map(|copy| self.representative(copy.source))
            .collect();
        if !copies
            .iter()
            .any(|copy| sources.contains(&self.representative(copy.target)))
        {
            for copy in &copies {
                let direct = self.value(copy.source);
                let direct_target = self.value_with_type(copy.target, &direct.ty);
                if let SemanticExpressionKind::Local { id, .. } = &direct_target.kind {
                    let id = *id;
                    self.record_local_broadcast(id, &direct);
                }
                let value = if self.carries_vector_elsewhere(copy) {
                    direct.clone()
                } else {
                    self.leading_hfa_element(&direct_target, &direct)
                        .unwrap_or_else(|| direct.clone())
                };
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: direct_target,
                        value,
                    },
                    evidence: copy.evidence.clone(),
                });
            }
            return;
        }
        let mut temporaries: Vec<(PhiEdgeCopy, Arc<SemanticExpression>)> = Vec::new();
        for copy in &copies {
            let source = self.value(copy.source);
            let temporary = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: copy.temporary_id,
                    preferred_name: Some(Arc::from(format!("phi_tmp_{}", copy.temporary_id))),
                    ssa_identity: 0,
                },
                ty: source.ty.clone(),
                evidence: copy.evidence.clone(),
            });
            self.record_local_broadcast(copy.temporary_id, &source);
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temporary.clone(),
                    value: source,
                },
                evidence: copy.evidence.clone(),
            });
            temporaries.push((copy.clone(), temporary));
        }
        for (copy, temporary) in &temporaries {
            let phi_target = self.value_with_type(copy.target, &temporary.ty);
            let value = if self.carries_vector_elsewhere(copy) {
                temporary.clone()
            } else {
                self.leading_hfa_element(&phi_target, temporary)
                    .unwrap_or_else(|| temporary.clone())
            };
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: phi_target,
                    value,
                },
                evidence: copy.evidence.clone(),
            });
        }
    }

    fn leading_hfa_element(
        &self,
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::Float {
            width: scalar_bits, ..
        } = &target.ty
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        let layout = self
            .resolvers
            .abi
            .as_deref()
            .and_then(|abi| abi.try_classify_value_type_return(&value.ty))?;
        if !layout.is_homogeneous_floating_aggregate() {
            return None;
        }
        let kind_bits = if layout.homogeneous_element_kind
            == Some(khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float64)
        {
            64
        } else {
            32
        };
        if kind_bits != *scalar_bits {
            return None;
        }
        let lookup = self.resolvers.fields_adapter()?;
        let field =
            InstanceOffsetFields::resolve(owner, 0, value, &*lookup, None, &value.evidence, None)?;
        if matches!(&field.ty, TypeConstraint::Float { width, .. } if width == scalar_bits) {
            Some(Arc::new(field))
        } else {
            None
        }
    }

    fn carries_vector_elsewhere(&mut self, copy: &PhiEdgeCopy) -> bool {
        if self.phis_by_output.is_none() {
            let mut map: IndexMap<SsaValueId, &SsaOperation> = IndexMap::new();
            for block in self.source.blocks.values() {
                for operation in block.operations.iter() {
                    if operation.opcode == MachineOpcode::Phi && operation.outputs.len() == 1 {
                        map.entry(operation.outputs[0]).or_insert(operation);
                    }
                }
            }
            self.phis_by_output = Some(map);
        }
        let Some(phi) = self
            .phis_by_output
            .as_ref()
            .and_then(|map| map.get(&copy.target))
            .copied()
        else {
            return false;
        };
        let element = match &self.value(copy.source).ty {
            TypeConstraint::ManagedValue { .. } => {
                let ty = self.value(copy.source).ty.clone();
                match self
                    .resolvers
                    .abi
                    .as_deref()
                    .and_then(|abi| abi.try_classify_value_type_return(&ty))
                {
                    Some(layout) if layout.is_homogeneous_floating_aggregate() => {
                        if layout.homogeneous_element_kind
                            == Some(
                                khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind::Float64,
                            )
                        {
                            64
                        } else {
                            32
                        }
                    }
                    _ => 0,
                }
            }
            _ => 0,
        };
        (element > 0
            && phi.phi_inputs.iter().any(|input| {
                input.value != copy.source
                    && self.source.values.get(&input.value).is_some_and(|other| {
                        (other.width > element && other.width < 128)
                            || (other.width == 128
                                && self.definition(input.value).is_some_and(|defining| {
                                    matches!(
                                        defining.opcode,
                                        MachineOpcode::FloatAdd
                                            | MachineOpcode::FloatSubtract
                                            | MachineOpcode::FloatNegate
                                            | MachineOpcode::FloatMultiply
                                            | MachineOpcode::FloatDivide
                                    )
                                }))
                    })
            }))
            || self.read_as_vector(copy.target, element, &mut IndexSet::new())
    }

    fn read_as_vector(
        &mut self,
        value: SsaValueId,
        element: i32,
        seen: &mut IndexSet<SsaValueId>,
    ) -> bool {
        if !seen.insert(value) {
            return false;
        }
        let Some(held) = self.source.values.get(&value) else {
            return false;
        };
        let Some(number) = vector_register_number(&held.variable) else {
            return false;
        };
        let Some(consumers) = self.consumers_of(value) else {
            return false;
        };
        for consumer in &consumers {
            if consumer.opcode == MachineOpcode::Phi {
                if consumer.outputs.len() == 1
                    && self.read_as_vector(consumer.outputs[0], element, seen)
                {
                    return true;
                }
                continue;
            }
            let Some(text) = consumer
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("operand-text"))
            else {
                continue;
            };
            if Self::read_as_vector_text(text, number, element) {
                return true;
            }
        }
        false
    }

    /// C# `ReadAsVector` 的文本匹配半边（SemanticLoweringSession.cs:1195）：
    /// `vN.k[bhsd]`（k≥2）、`vN.[bhsd][idx]`（idx≥1）、`[dq]N`（q 或元素 32 位）。
    fn read_as_vector_text(text: &str, number: i32, element: i32) -> bool {
        let n = number.to_string();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            // 词界：前一字符非单词字符。
            let boundary =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !boundary {
                i += 1;
                continue;
            }
            // 形式 1: v{n}.{k}[bhsd]（负向预查：其后非单词字符）
            if text[i..].starts_with('v') && text[i + 1..].starts_with(&n) {
                let after = i + 1 + n.len();
                if after < bytes.len() && bytes[after] == b'.' {
                    let rest = &text[after + 1..];
                    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if !digits.is_empty() {
                        let suffix_at = after + 1 + digits.len();
                        if suffix_at < bytes.len()
                            && matches!(bytes[suffix_at], b'b' | b'h' | b's' | b'd')
                        {
                            let next_ok = suffix_at + 1 >= bytes.len()
                                || !(bytes[suffix_at + 1].is_ascii_alphanumeric()
                                    || bytes[suffix_at + 1] == b'_');
                            if next_ok && digits.parse::<i32>().is_ok_and(|lanes| lanes >= 2) {
                                return true;
                            }
                        }
                    }
                    // 形式 2: v{n}.[bhsd][{idx}]
                    if rest.len() >= 2
                        && matches!(rest.as_bytes()[0], b'b' | b'h' | b's' | b'd')
                        && rest.as_bytes()[1] == b'['
                    {
                        let inner_start = 2usize;
                        let digits2: String = rest[inner_start..]
                            .chars()
                            .take_while(|c| c.is_ascii_digit())
                            .collect();
                        if !digits2.is_empty() && digits2.parse::<i32>().is_ok_and(|idx| idx >= 1) {
                            return true;
                        }
                    }
                }
            }
            // 形式 3: [dq]{n}（负向预查）
            if matches!(bytes[i], b'd' | b'q') && text[i + 1..].starts_with(&n) {
                let after = i + 1 + n.len();
                let next_ok = after >= bytes.len()
                    || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_');
                if next_ok && (bytes[i] == b'q' || element == 32) {
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// C# `Describe(Aapcs64Type?)`（SemanticLoweringSession.cs:2020）。
    fn describe_aapcs(
        layout: Option<&khymics_frontend::disasm::aapcs64_models::Aapcs64Type>,
    ) -> String {
        match layout {
            Some(layout) => format!(
                "{:?}/size={}/hfa={}",
                layout.kind,
                layout.size,
                layout.is_homogeneous_floating_aggregate()
            ),
            None => "null".to_string(),
        }
    }

    /// C# `(_resolvers.Fields as FactDbSemanticAdapters)?.NativeReturnFloatLanes(_source.EntryAddress)`。
    pub(crate) fn native_return_float_lanes_value(&self) -> Option<i32> {
        self.resolvers
            .fact_db_adapters
            .as_ref()?
            .native_return_float_lanes(self.source.entry_address)
    }

    fn lower_operation(
        &mut self,
        block: &khymics_core::ir::SsaBlock,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let counter = match operation.opcode {
            MachineOpcode::Call | MachineOpcode::TailCall => &C_LOWER_OP_CALL,
            MachineOpcode::Load => &C_LOWER_OP_LOAD,
            MachineOpcode::Store => &C_LOWER_OP_STORE,
            MachineOpcode::Branch
            | MachineOpcode::ConditionalBranch
            | MachineOpcode::IndirectBranch => &C_LOWER_OP_BRANCH,
            MachineOpcode::Return => &C_LOWER_OP_RETURN,
            MachineOpcode::Phi => &C_LOWER_OP_PHI,
            MachineOpcode::Copy => &C_LOWER_OP_COPY,
            MachineOpcode::Add
            | MachineOpcode::Subtract
            | MachineOpcode::Multiply
            | MachineOpcode::SignedDivide
            | MachineOpcode::UnsignedDivide
            | MachineOpcode::And
            | MachineOpcode::Or
            | MachineOpcode::Xor
            | MachineOpcode::ShiftLeft
            | MachineOpcode::LogicalShiftRight
            | MachineOpcode::ArithmeticShiftRight
            | MachineOpcode::Compare
            | MachineOpcode::SignExtend
            | MachineOpcode::ZeroExtend
            | MachineOpcode::Truncate
            | MachineOpcode::BitCast => &C_LOWER_OP_ARITH,
            _ => &C_LOWER_OP_OTHER,
        };
        C_LOWER_OP.time(|| counter.time(|| self.lower_operation_inner(block, operation, statements)))
    }

    fn lower_operation_inner(
        &mut self,
        block: &khymics_core::ir::SsaBlock,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        match operation.opcode {
            MachineOpcode::Nop => {}
            MachineOpcode::Opaque
                if operation
                    .attributes
                    .as_ref()
                    .is_some_and(|attrs| attrs.contains_key("memory.fence")) =>
            {
                if let Some(fence_kind) = operation
                    .attributes
                    .as_ref()
                    .and_then(|attrs| attrs.get("memory.fence"))
                {
                    if fence_kind.as_ref() == "clrex" {
                        return;
                    }
                    let operand_text = operation
                        .attributes
                        .as_ref()
                        .and_then(|attrs| attrs.get("operand-text"))
                        .map(|text| text.to_string())
                        .unwrap_or_default();
                    let kind = match fence_kind.as_ref() {
                        "acquire" => khymics_core::ir::MemoryFenceKind::Acquire,
                        "release" => khymics_core::ir::MemoryFenceKind::Release,
                        _ if operand_text.to_lowercase().contains("ishld")
                            || operand_text.to_lowercase().contains("ld") =>
                        {
                            khymics_core::ir::MemoryFenceKind::Acquire
                        }
                        _ if operand_text.to_lowercase().contains("ishst")
                            || operand_text.to_lowercase().contains("st") =>
                        {
                            khymics_core::ir::MemoryFenceKind::Release
                        }
                        _ => khymics_core::ir::MemoryFenceKind::Full,
                    };
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::MemoryFence { kind },
                        evidence: operation.evidence.clone(),
                    });
                }
            }
            MachineOpcode::Return => {
                let value = self.return_value(operation);
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Return { value },
                    evidence: operation.evidence.clone(),
                });
            }
            MachineOpcode::Branch => self.lower_branch(block, operation, statements),
            MachineOpcode::ConditionalBranch => {
                self.lower_conditional_branch(block, operation, statements)
            }
            MachineOpcode::IndirectBranch => {
                let target_index = operation
                    .attributes
                    .as_ref()
                    .and_then(|attrs| attrs.get("target-input-index"))
                    .and_then(|text| text.parse::<i32>().ok())
                    .unwrap_or(-1);
                let target =
                    if target_index >= 0 && (target_index as usize) < operation.inputs.len() {
                        self.value(operation.inputs[target_index as usize])
                    } else {
                        self.unknown(operation, "间接分支缺少目标值")
                    };
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::IndirectBranch { target },
                    evidence: operation.evidence.clone(),
                });
                self.redirect_jump_table_edges(block.id, &operation.evidence);
            }
            MachineOpcode::Load if operation.outputs.len() > 1 => {
                if self.try_emit_writeback_scalar_load(operation, statements)
                    || self.try_emit_writeback_pair_load(operation, statements)
                {
                    return;
                }
                self.emit_compound_load(operation, statements);
            }
            MachineOpcode::Store => {
                self.lower_store(operation, statements);
                self.emit_store_write_back(operation, statements);
            }
            MachineOpcode::Call | MachineOpcode::TailCall => {
                self.lower_call(operation, statements);
                self.forget_heap_broadcasts(Some(operation));
            }
            MachineOpcode::Piece
                if operation
                    .attributes
                    .as_ref()
                    .and_then(|attrs| attrs.get("arm32-vmov-unpack"))
                    .is_some_and(|value| value.as_ref() == "true") =>
            {
                self.lower_arm32_vmov_unpack(operation);
            }
            _ => {
                let expression = self.lower_expression(operation);
                let must = Self::must_evaluate(operation.opcode);
                self.emit_result(operation, &expression, statements, must);
            }
        }
    }

    fn emit_compound_load(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let quad_pair = Self::is_quad_register_pair(operation);
        if let Some(element) = self
            .try_lower_array_element_via_scaled_product(operation)
            .or_else(|| self.try_lower_array_element_via_address(operation))
        {
            let element_token = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: self.next_synthetic_local,
                    preferred_name: Some(Arc::from("load_result")),
                    ssa_identity: 0,
                },
                ty: element.ty.clone(),
                evidence: operation.evidence.clone(),
            });
            self.next_synthetic_local += 1;
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: element_token.clone(),
                    value: element,
                },
                evidence: operation.evidence.clone(),
            });
            self.note_slot_reload(operation, &element_token);
            if quad_pair {
                self.emit_quad_lanes(operation, &element_token, 0, statements);
                return;
            }
            self.emit_compound_parts(operation, &element_token, statements);
            return;
        }
        if quad_pair && let Some((address, displacement)) = self.try_quad_pair_address(operation) {
            self.emit_quad_lanes(operation, &address, displacement, statements);
            return;
        }
        let token_type = TypeConstraint::ManagedReference {
            ty: None,
            evidence: operation.evidence.clone(),
        };
        let token = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_synthetic_local,
                preferred_name: Some(Arc::from("load_result")),
                ssa_identity: 0,
            },
            ty: token_type.clone(),
            evidence: operation.evidence.clone(),
        });
        self.next_synthetic_local += 1;
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: token.clone(),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("load.compound"),
                        arguments: self.inputs(operation),
                        access: None,
                        is_slot_address: false,
                        access_width: self.access_size(operation),
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: token_type,
                    evidence: operation.evidence.clone(),
                }),
            },
            evidence: operation.evidence.clone(),
        });
        self.emit_compound_parts(operation, &token, statements);
    }

    pub(crate) fn is_quad_register_pair(operation: &SsaOperation) -> bool {
        operation.outputs.len() == 2
            && operation.attributes.as_ref().is_some_and(|attrs| {
                attrs.get("pair").is_some_and(|v| v.as_ref() == "true")
                    && !attrs.get("writeback").is_some_and(|v| v.as_ref() == "true")
            })
            && Self::try_attribute_int_static(operation, "size") == Some(32)
    }

    fn try_quad_pair_address(
        &self,
        operation: &SsaOperation,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let address_input = Self::try_attribute_int_static(operation, "addressInput")?;
        if address_input < 0 || address_input as usize >= operation.inputs.len() {
            return None;
        }
        let displacement = Self::try_attribute_int_static(operation, "displacement")? as i64;
        Some((
            self.value(operation.inputs[address_input as usize]),
            displacement,
        ))
    }

    fn emit_quad_lanes(
        &mut self,
        operation: &SsaOperation,
        source: &Arc<SemanticExpression>,
        displacement: i64,
        statements: &mut Vec<SemanticStatement>,
    ) {
        for (index, output) in operation.outputs.iter().enumerate() {
            let ty = self
                .source
                .values
                .get(output)
                .map(|value| value.ty.clone())
                .unwrap_or_else(|| TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                });
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: self.value_with_type(*output, &ty),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.compound"),
                            arguments: Arc::from(vec![
                                SemanticExpression::clone(&*source),
                                SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: ConstValue::I64(displacement + 16 * index as i64),
                                        written_to_register: false,
                                    },
                                    ty: TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Signed,
                                        evidence: operation.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    evidence: operation.evidence.clone(),
                                },
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: 16,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::new()),
                            argument_registers: Arc::from(Vec::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: ty.clone(),
                        evidence: operation.evidence.clone(),
                    }),
                },
                evidence: operation.evidence.clone(),
            });
        }
    }

    fn emit_compound_parts(
        &mut self,
        operation: &SsaOperation,
        token: &Arc<SemanticExpression>,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let lane_bytes = if operation.outputs.is_empty() {
            0
        } else {
            self.access_size(operation) / operation.outputs.len() as i32
        };
        for (index, output) in operation.outputs.iter().enumerate() {
            let mut ty = self
                .source
                .values
                .get(output)
                .map(|value| value.ty.clone())
                .unwrap_or_else(|| TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                });
            if matches!(ty, TypeConstraint::Unknown { .. })
                && let Some(machine) = self.source.values.get(output)
                && machine.width == 32
                && machine.variable.len() >= 2
                && matches!(machine.variable.as_bytes()[0], b'x' | b'w')
                && machine.variable.as_bytes()[1].is_ascii_digit()
            {
                ty = TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unknown,
                    evidence: operation.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
            }
            let mut target = self.value_with_type(*output, &ty);
            if lane_bytes > 0
                && let SemanticExpressionKind::Local { .. } = &target.kind
                && let TypeConstraint::ManagedValue { .. } = &target.ty
                && let Some(layout) = self
                    .resolvers
                    .abi
                    .as_deref()
                    .map(|abi| abi.classify(&target.ty))
                && layout.size > lane_bytes
            {
                let narrowed =
                    if layout.is_homogeneous_floating_aggregate() && matches!(lane_bytes, 4 | 8) {
                        TypeConstraint::Float {
                            width: lane_bytes * 8,
                            evidence: operation.evidence.clone(),
                        }
                    } else {
                        TypeConstraint::Unknown {
                            evidence: operation.evidence.clone(),
                        }
                    };
                target = Arc::new(SemanticExpression {
                    kind: target.kind.clone(),
                    ty: narrowed.clone(),
                    evidence: target.evidence.clone(),
                });
                ty = narrowed;
            }
            let lane_value = self.fold_lane_read(token).unwrap_or_else(|| {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from(
                            super::load_unknown_trace::LoadUnknownTrace::name_with_site(
                                "EmitCompoundParts",
                                "load.compound_part",
                            ),
                        ),
                        arguments: Arc::from(vec![
                            SemanticExpression::clone(&*token),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(index as i64),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 32,
                                    signedness: Signedness::Signed,
                                    evidence: operation.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: operation.evidence.clone(),
                            },
                        ]),
                        access: None,
                        is_slot_address: false,
                        access_width: lane_bytes,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: ty.clone(),
                    evidence: operation.evidence.clone(),
                })
            });
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target,
                    value: lane_value,
                },
                evidence: operation.evidence.clone(),
            });
        }
    }

    fn try_emit_writeback_scalar_load(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) -> bool {
        if operation.outputs.len() != 2
            || operation.attributes.is_none()
            || operation
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("writeback"))
                .is_none_or(|v| v.as_ref() != "true")
            || operation
                .attributes
                .as_ref()
                .is_some_and(|attrs| attrs.get("pair").is_some_and(|v| v.as_ref() == "true"))
        {
            return false;
        }
        let value_output = operation.outputs[0];
        let address_output = operation.outputs[1];
        let value_type = self
            .source
            .values
            .get(&value_output)
            .map(|value| value.ty.clone())
            .unwrap_or_else(|| self.output_type(operation));
        let lowered = self.lower_load(operation);
        let extended = self.with_load_extension(operation, lowered);
        let wrapped = self.wrap_vector_splat(operation, extended);
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: self.value_with_type(value_output, &value_type),
                value: wrapped,
            },
            evidence: operation.evidence.clone(),
        });
        self.emit_writeback_address(operation, address_output, statements);
        true
    }

    fn emit_writeback_address(
        &mut self,
        operation: &SsaOperation,
        address_output: SsaValueId,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let address_index = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("addressInput"))
            .and_then(|text| text.parse::<i32>().ok())
            .unwrap_or(-1);
        let step = self.writeback_step_expression(operation);
        let address_type = self
            .source
            .values
            .get(&address_output)
            .map(|value| value.ty.clone())
            .unwrap_or_else(|| TypeConstraint::Unknown {
                evidence: operation.evidence.clone(),
            });
        let address_expression =
            if address_index >= 0 && (address_index as usize) < operation.inputs.len() {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("arm64.address_writeback"),
                        arguments: Arc::from(vec![
                            (*self.value(operation.inputs[address_index as usize])).clone(),
                            (*step).clone(),
                        ]),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: address_type,
                    evidence: operation.evidence.clone(),
                })
            } else {
                self.unknown(operation, "writeback 基址缺少地址输入")
            };
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: self.value(address_output),
                value: address_expression,
            },
            evidence: operation.evidence.clone(),
        });
    }

    fn writeback_step_expression(&self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        if let Some(reg_index) = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("post-index-reg-input"))
            .and_then(|text| text.parse::<usize>().ok())
            && reg_index < operation.inputs.len()
        {
            return self.value(operation.inputs[reg_index]);
        }
        let offset = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("writeback-offset"))
            .and_then(|text| text.parse::<i64>().ok())
            .unwrap_or(0);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(offset),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: operation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: operation.evidence.clone(),
        })
    }

    fn try_emit_writeback_pair_load(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) -> bool {
        if operation.outputs.len() != 3
            || operation
                .attributes
                .as_ref()
                .is_none_or(|attrs| attrs.get("writeback").is_none_or(|v| v.as_ref() != "true"))
            || operation
                .attributes
                .as_ref()
                .is_none_or(|attrs| attrs.get("pair").is_none_or(|v| v.as_ref() != "true"))
        {
            return false;
        }
        let mut trimmed = operation.clone();
        trimmed.outputs = Arc::from(vec![operation.outputs[0], operation.outputs[1]]);
        if let Some(attrs) = trimmed.attributes.as_deref() {
            let mut map = attrs.clone();
            map.shift_remove("writeback");
            trimmed.attributes = Some(Arc::new(map));
        }
        self.emit_compound_load(&trimmed, statements);
        self.emit_writeback_address(operation, operation.outputs[2], statements);
        true
    }

    fn emit_store_write_back(
        &mut self,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        if operation.outputs.is_empty() {
            return;
        }
        let address_index = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("addressInput"))
            .and_then(|text| text.parse::<i32>().ok())
            .unwrap_or(-1);
        let step = self.writeback_step_expression(operation);
        let arguments: Arc<[SemanticExpression]> =
            if address_index >= 0 && (address_index as usize) < operation.inputs.len() {
                Arc::from(vec![
                    (*self.value(operation.inputs[address_index as usize])).clone(),
                    (*step).clone(),
                ])
            } else {
                self.inputs(operation)
            };
        let intrinsic = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("arm64.store_writeback"),
                arguments,
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: self.output_type(operation),
            evidence: operation.evidence.clone(),
        });
        self.emit_result(operation, &intrinsic, statements, false);
    }

    pub(crate) fn return_value(
        &mut self,
        operation: &SsaOperation,
    ) -> Option<Arc<SemanticExpression>> {
        if is_void_type(&self.method_model.return_type)
            || self.method_model.returns_through_shared_buffer()
        {
            return None;
        }
        let mut accepted_return: Option<Aapcs64Type> = None;
        if matches!(
            self.method_model.return_type,
            TypeConstraint::ManagedValue { .. }
        ) && !is_void_type(&self.method_model.return_type)
        {
            accepted_return =
                self.resolvers.abi.as_deref().and_then(|abi| {
                    abi.try_classify_value_type_return(&self.method_model.return_type)
                });
            if accepted_return.is_none() {
                return Some(self.unknown_at(
                    operation,
                    "托管值类型缺少已验收的 AAPCS64 size/HFA 返回分类",
                    &self.method_model.return_type.clone(),
                ));
            }
        }
        if let Some(native_lanes) = self.native_return_float_lanes_value()
            && (2..=4).contains(&native_lanes)
        {
            let lane_indices = homogeneous_return_lane_indices();
            let mut lanes: Vec<Arc<SemanticExpression>> = Vec::new();
            for i in 0..native_lanes {
                let input_index = lane_indices[i as usize] as usize;
                lanes.push(if input_index < operation.inputs.len() {
                    self.value(operation.inputs[input_index])
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::F32(0.0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Float {
                            width: 32,
                            evidence: operation.evidence.clone(),
                        },
                        evidence: operation.evidence.clone(),
                    })
                });
            }
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("abi.return_lanes"),
                    arguments: Arc::from(
                        lanes
                            .into_iter()
                            .map(|lane| (*lane).clone())
                            .collect::<Vec<_>>(),
                    ),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                },
                evidence: operation.evidence.clone(),
            }));
        }
        if self.is_method_indirect_structure_return() {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.compound"),
                    arguments: Arc::from(vec![
                        (*self.structure_return_slot(&operation.evidence)).clone(),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: self.method_model.return_type.clone(),
                evidence: operation.evidence.clone(),
            }));
        }
        let index = return_input_index(&self.method_model.return_type, accepted_return.as_ref());
        if index < 0 || index as usize >= operation.inputs.len() {
            return Some(self.unknown_at(
                operation,
                "非 void 返回缺少 ABI 返回值",
                &self.method_model.return_type.clone(),
            ));
        }
        let first_id = operation.inputs[index as usize];
        let first = self.value(first_id);
        if let Some(packed) =
            self.try_pack_homogeneous_return(operation, accepted_return.as_ref(), &first, first_id)
        {
            return Some(packed);
        }
        if let Some(two) =
            self.try_pack_two_register_return(operation, accepted_return.as_ref(), &first, first_id)
        {
            return Some(two);
        }
        let mut value = self.value_with_type(first_id, &self.method_model.return_type.clone());
        if matches!(
            self.method_model.return_type,
            TypeConstraint::Integer { width: 64, .. }
        ) {
            value = self.zero_extend_32bit_register_write(first_id, value, &operation.evidence);
        }
        if Self::same_storage_type(&value.ty, &self.method_model.return_type) {
            Some(value)
        } else {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("abi.return_cast"),
                    arguments: Arc::from(vec![(*value).clone()]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: self.method_model.return_type.clone(),
                evidence: operation.evidence.clone(),
            }))
        }
    }

    fn try_pack_homogeneous_return(
        &mut self,
        operation: &SsaOperation,
        accepted: Option<&Aapcs64Type>,
        first: &Arc<SemanticExpression>,
        first_id: SsaValueId,
    ) -> Option<Arc<SemanticExpression>> {
        let abi = self.resolvers.abi.as_deref();
        let count = match accepted {
            Some(layout) if layout.is_homogeneous_floating_aggregate() => {
                layout.homogeneous_element_count
            }
            _ => HfaValuePacking::homogeneous_count(&self.method_model.return_type, abi),
        };
        if count <= 1 {
            return None;
        }
        let single_lane = self.source.values.get(&first_id).is_some_and(|machine| {
            machine.width > 0
                && matches!(
                    HfaValuePacking::element_type(&self.method_model.return_type, abi, &operation.evidence),
                    TypeConstraint::Float { width: lane_bits, .. } if machine.width <= lane_bits
                )
        });
        if !single_lane && HfaValuePacking::is_packed_value(first, &self.method_model.return_type) {
            let packed_indices = homogeneous_return_lane_indices();
            let mut packed_lanes: Vec<SemanticExpression> = Vec::new();
            for offset in 0..count {
                let index = packed_indices[offset as usize] as usize;
                packed_lanes.push(if index < operation.inputs.len() {
                    (*self.value(operation.inputs[index])).clone()
                } else {
                    (**first).clone()
                });
            }
            // NOTE(port): C# 的 `Fields as IValueTypePartLookup` 降级无 Rust
            // 对应槽（同 `instance_fields` 模式留待管道装配）；暂传 None。
            let layout: Option<&dyn super::semantic_resolvers::IValueTypePartLookup> = None;
            return HfaValuePacking::componentwise_return(
                first,
                &packed_lanes,
                &self.method_model.return_type,
                abi,
                &operation.evidence,
                layout,
            )
            .or_else(|| {
                HfaValuePacking::try_replace_packed_return_lanes(
                    first,
                    &packed_lanes,
                    &self.method_model.return_type,
                    abi,
                    &operation.evidence,
                    layout,
                )
            })
            .or_else(|| Some(first.clone()));
        }
        let evidence = operation.evidence.clone();
        let element = HfaValuePacking::element_type(&self.method_model.return_type, abi, &evidence);
        let lanes = homogeneous_return_lane_indices();
        let mut parts: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut has_pending_call_lane = false;
        for offset in 0..count {
            let index = lanes[offset as usize] as usize;
            if index < operation.inputs.len() {
                let lane_input = self.value(operation.inputs[index]);
                if self.is_pending_unresolved_call_lane(operation.inputs[index], &lane_input) {
                    parts.push(Arc::new(SemanticExpression {
                        kind: lane_input.kind.clone(),
                        ty: element.clone(),
                        evidence: evidence.clone(),
                    }));
                    has_pending_call_lane = true;
                } else {
                    parts.push(HfaValuePacking::replace_placeholder(
                        &lane_input,
                        &element,
                        &evidence,
                    ));
                }
            } else {
                parts.push(Arc::new(HfaValuePacking::zero(&element, &evidence)));
            }
        }
        if (!has_pending_call_lane
            && parts
                .iter()
                .all(|part| HfaValuePacking::is_placeholder_component(part)))
            || HfaValuePacking::create(
                &self.method_model.return_type,
                &parts
                    .iter()
                    .map(|part| (**part).clone())
                    .collect::<Vec<_>>(),
                &evidence,
            )
            .is_none()
        {
            return None;
        }
        HfaValuePacking::create(
            &self.method_model.return_type,
            &parts
                .iter()
                .map(|part| (**part).clone())
                .collect::<Vec<_>>(),
            &evidence,
        )
    }

    fn is_pair_load_lane(&mut self, value_id: SsaValueId) -> bool {
        if self.defining_operations.is_none() {
            let mut map: IndexMap<SsaValueId, &SsaOperation> = IndexMap::new();
            for block in self.source.blocks.values() {
                for operation in block.operations.iter() {
                    for output in operation.outputs.iter() {
                        map.entry(*output).or_insert(operation);
                    }
                }
            }
            self.defining_operations = Some(map);
        }
        let mut current = value_id;
        for _depth in 0..8 {
            let Some(defining) = self
                .defining_operations
                .as_ref()
                .and_then(|map| map.get(&current))
                .copied()
            else {
                return false;
            };
            if defining.opcode == MachineOpcode::Load && defining.outputs.len() > 1 {
                return true;
            }
            if defining.opcode == MachineOpcode::Copy && !defining.inputs.is_empty() {
                current = defining.inputs[0];
                continue;
            }
            return false;
        }
        false
    }

    fn try_pack_two_register_return(
        &mut self,
        operation: &SsaOperation,
        accepted: Option<&Aapcs64Type>,
        first: &Arc<SemanticExpression>,
        first_id: SsaValueId,
    ) -> Option<Arc<SemanticExpression>> {
        if !is_two_register_aggregate(accepted) {
            return None;
        }
        let return_type = self.method_model.return_type.clone();
        if !self.is_pair_load_lane(first_id) && Self::same_storage_type(&first.ty, &return_type) {
            return Some(first.clone());
        }
        let evidence = operation.evidence.clone();
        let second_index = two_register_return_second_lane_index();
        let second = if (second_index as usize) < operation.inputs.len() {
            self.value(operation.inputs[second_index as usize])
        } else {
            self.unknown_at(
                operation,
                "缺少 x1 lane",
                &TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
            )
        };
        let seed = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("Default"),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: return_type,
            evidence: evidence.clone(),
        });
        let low = RegisterLanes::insert_lane(&seed, 0, first, &evidence);
        Some(RegisterLanes::insert_lane(&low, 1, &second, &evidence))
    }

    pub(crate) fn structure_return_slot(&self, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        if let Some(id) = self.method_model.structure_return_value {
            return self.value(id);
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("runtime.structure_return"),
                arguments: Arc::from(Vec::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::new()),
                argument_registers: Arc::from(Vec::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: self.method_model.return_type.clone(),
            evidence: evidence.clone(),
        })
    }

    fn is_method_indirect_structure_return(&self) -> bool {
        if self.method_model.structure_return_value.is_some() {
            if crate::cached_env!("IL2CPP_TRACE_ABI") == Some("1") {
                eprintln!(
                    "[abi-ret] {} sret-value={:?} -> indirect",
                    self.source.method, self.method_model.structure_return_value
                );
            }
            return true;
        }
        let classified = if matches!(
            self.method_model.return_type,
            TypeConstraint::ManagedValue { .. }
        ) && !is_void_type(&self.method_model.return_type)
        {
            self.resolvers
                .abi
                .as_deref()
                .and_then(|abi| abi.try_classify_value_type_return(&self.method_model.return_type))
        } else {
            None
        };
        if crate::cached_env!("IL2CPP_TRACE_ABI") == Some("1") {
            eprintln!(
                "[abi-ret] {} ret={:?} classified={} size={} -> indirect={}",
                self.source.method,
                self.method_model.return_type,
                Self::describe_aapcs(classified.as_ref()),
                self.describe_size(&self.method_model.return_type),
                super::indirect_result_abi::is_indirect_structure_return(classified.as_ref())
            );
        }
        super::indirect_result_abi::is_indirect_structure_return(classified.as_ref())
    }

    fn describe_size(&self, ty: &TypeConstraint) -> String {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return "-".to_string();
        };
        let Some(lookup) = self.resolvers.fields_adapter() else {
            return "-".to_string();
        };
        let size = lookup
            .unboxed_instance_size(key, Some(&self.source.method.declaring_type))
            .map(|s| s.to_string())
            .unwrap_or_else(|| "-".to_string());
        let first = lookup.find_instance_field(key, 0, Some(&self.source.method.declaring_type));
        let first_text = first
            .as_ref()
            .map(|binding| binding.key.to_string())
            .unwrap_or_else(|| "-".to_string());
        let identity = lookup.describe_key(key);
        let identity = if identity.is_empty() {
            String::new()
        } else {
            format!(" {}", identity)
        };
        format!("{}/{}{}", size, first_text, identity)
    }

    fn same_storage_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: as_,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bs,
                    ..
                },
            ) => aw == bw && as_ == bs,
            (TypeConstraint::Float { width: aw, .. }, TypeConstraint::Float { width: bw, .. }) => {
                aw == bw
            }
            (
                TypeConstraint::ManagedReference { ty: a, .. },
                TypeConstraint::ManagedReference { ty: b, .. },
            ) => a == b,
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => a == b,
            (
                TypeConstraint::ManagedByRef { ty: a, .. },
                TypeConstraint::ManagedByRef { ty: b, .. },
            ) => a == b,
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => a == b,
            (TypeConstraint::NativePointer { .. }, TypeConstraint::NativePointer { .. }) => true,
            _ => false,
        }
    }

    fn lower_branch(
        &self,
        block: &khymics_core::ir::SsaBlock,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let edge_target = block
            .edges
            .iter()
            .find(|edge| {
                edge.target.is_some()
                    && matches!(
                        edge.kind,
                        ControlFlowEdgeKind::Direct | ControlFlowEdgeKind::FallThrough
                    )
            })
            .and_then(|edge| edge.target);
        let target = edge_target.or_else(|| block.successors.first().copied());
        match target {
            Some(destination) => {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: self.redirect_target(block.id, destination).0,
                    },
                    evidence: operation.evidence.clone(),
                });
            }
            None => {
                let unknown = self.unknown(operation, "直接分支缺少目标块");
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: unknown },
                    evidence: operation.evidence.clone(),
                });
            }
        }
    }

    fn lower_conditional_branch(
        &mut self,
        block: &khymics_core::ir::SsaBlock,
        operation: &SsaOperation,
        statements: &mut Vec<SemanticStatement>,
    ) {
        let mut true_target = block
            .edges
            .iter()
            .find(|edge| edge.kind == ControlFlowEdgeKind::True)
            .and_then(|edge| edge.target);
        let mut false_target = block
            .edges
            .iter()
            .find(|edge| edge.kind == ControlFlowEdgeKind::False)
            .and_then(|edge| edge.target);
        if true_target.is_none() && block.successors.len() >= 2 {
            true_target = Some(block.successors[0]);
            false_target = Some(block.successors[1]);
        }
        if !operation.inputs.is_empty()
            && let (Some(when_true), Some(when_false)) = (true_target, false_target)
        {
            let condition = self.branch_condition(operation);
            statements.push(SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block: self.redirect_target(block.id, when_true).0,
                    false_block: self.redirect_target(block.id, when_false).0,
                },
                evidence: operation.evidence.clone(),
            });
            return;
        }
        let unknown = self.unknown(operation, "条件分支缺少条件或目标块");
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Expression { value: unknown },
            evidence: operation.evidence.clone(),
        });
    }

    fn branch_condition(&mut self, operation: &SsaOperation) -> Arc<SemanticExpression> {
        let mnemonic = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("mnemonic"))
            .map(|v| v.as_ref().to_string())
            .unwrap_or_default();
        let boolean = TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: operation.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        if matches!(mnemonic.as_str(), "cbz" | "cbnz") && !operation.inputs.is_empty() {
            let mut operand = self.value(operation.inputs[0]);
            let operand_text = operation
                .attributes
                .as_ref()
                .and_then(|attrs| attrs.get("operand-text"))
                .map(|v| v.trim_start().to_string())
                .unwrap_or_default();
            let w_register = operand_text.len() >= 2
                && matches!(operand_text.as_bytes()[0], b'w' | b'W')
                && operand_text.as_bytes()[1].is_ascii_digit();
            if self.is_wider_packed_struct(&operand.ty) && w_register {
                operand = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from("truncate"),
                        operand: operand.clone(),
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Unsigned,
                        evidence: operation.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: operation.evidence.clone(),
                });
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(if mnemonic == "cbz" { "==" } else { "!=" }),
                    left: operand.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::U64(0),
                            written_to_register: false,
                        },
                        ty: operand.ty.clone(),
                        evidence: operation.evidence.clone(),
                    }),
                },
                ty: boolean,
                evidence: operation.evidence.clone(),
            });
        }
        if matches!(mnemonic.as_str(), "tbz" | "tbnz") {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from(format!("arm64.{}", mnemonic)),
                    arguments: self.inputs(operation),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: boolean,
                evidence: operation.evidence.clone(),
            });
        }
        let condition_attribute = operation
            .attributes
            .as_ref()
            .and_then(|attrs| attrs.get("condition"))
            .map(|v| v.as_ref().to_string());
        if mnemonic.starts_with("b.")
            || mnemonic.starts_with("bc.")
            || (mnemonic == "b" && condition_attribute.is_some())
        {
            let condition = condition_attribute.unwrap_or_else(|| "unknown".to_string());
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from(format!("arm64.condition.{}", condition)),
                    arguments: self.inputs(operation),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: boolean,
                evidence: operation.evidence.clone(),
            });
        }
        let value = self.value(operation.inputs[0]);
        if matches!(value.ty, TypeConstraint::Integer { width: 1, .. }) {
            return value;
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("!="),
                left: value.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::U64(0),
                        written_to_register: false,
                    },
                    ty: value.ty.clone(),
                    evidence: operation.evidence.clone(),
                }),
            },
            ty: boolean,
            evidence: operation.evidence.clone(),
        })
    }
}

pub(crate) fn is_void_type(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
}

pub(crate) fn vector_register_number(variable: &str) -> Option<i32> {
    let bytes = variable.as_bytes();
    if bytes.len() >= 2 && bytes[0] == b'v' && bytes[1..].iter().all(|b| b.is_ascii_digit()) {
        variable[1..].parse().ok()
    } else {
        None
    }
}

/// ABI-only 版本（`native_float_lanes = None`）：保留给没有会话上下文的调用面；
/// 会话内的三处调用点走 `return_input_indices_with_lanes` 并传入 `native_return_float_lanes_value()`。
#[allow(dead_code)]
pub(crate) fn return_input_indices(
    ty: &TypeConstraint,
    accepted: Option<&Aapcs64Type>,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> Vec<i32> {
    return_input_indices_with_lanes(ty, accepted, abi, None)
}

/// 同 `return_input_indices`，并带上 C# `NativeReturnFloatLanes(EntryAddress)` 的覆盖
/// （`>= 2 and <= 4` 时直接取前几条同构返回 lane）。
pub(crate) fn return_input_indices_with_lanes(
    ty: &TypeConstraint,
    accepted: Option<&Aapcs64Type>,
    abi: Option<&dyn AbiLayoutClassifier>,
    native_float_lanes: Option<i32>,
) -> Vec<i32> {
    if let Some(native_lanes) = native_float_lanes
        && (2..=4).contains(&native_lanes)
    {
        return homogeneous_return_lane_indices()
            .into_iter()
            .take(native_lanes as usize)
            .collect();
    }
    let first = return_input_index(ty, accepted);
    if is_two_register_aggregate(accepted) {
        return vec![first, two_register_return_second_lane_index()];
    }
    if !is_homogeneous_return(ty, accepted, abi) {
        return vec![first];
    }
    let count = match accepted {
        Some(layout) if layout.is_homogeneous_floating_aggregate() => {
            layout.homogeneous_element_count
        }
        _ => HfaValuePacking::homogeneous_count(ty, abi),
    };
    homogeneous_return_lane_indices()
        .into_iter()
        .take(count.max(1) as usize)
        .collect()
}

pub(crate) fn is_homogeneous_return(
    ty: &TypeConstraint,
    accepted: Option<&Aapcs64Type>,
    abi: Option<&dyn AbiLayoutClassifier>,
) -> bool {
    accepted.is_some_and(|layout| layout.is_homogeneous_floating_aggregate())
        || (matches!(ty, TypeConstraint::ManagedValue { .. })
            && !is_void_type(ty)
            && abi.is_some_and(|abi| abi.classify(ty).is_homogeneous_floating_aggregate()))
}

pub(crate) fn homogeneous_return_lane_indices() -> Vec<i32> {
    // AAPCS32 softfp returns HFA lanes in r0-r3; AAPCS64 uses v0-v3.
    if khymics_frontend::disasm::call_abi::is_arm32() {
        vec![0, 1, 2, 3]
    } else {
        vec![1, 3, 4, 5]
    }
}

pub(crate) fn two_register_return_second_lane_index() -> i32 {
    // AAPCS32 returns a 9-16 byte aggregate / 64-bit value in r0:r1; AAPCS64 in x0:x1 (x1 is input 6).
    if khymics_frontend::disasm::call_abi::is_arm32() {
        1
    } else {
        6
    }
}

pub(crate) fn return_input_index(ty: &TypeConstraint, accepted: Option<&Aapcs64Type>) -> i32 {
    // AAPCS32 softfp returns every scalar (float included) in r0; the sret pointer is r0 too.
    if khymics_frontend::disasm::call_abi::is_arm32() {
        return 0;
    }
    if super::indirect_result_abi::is_indirect_structure_return(accepted) {
        return 2;
    }
    if matches!(ty, TypeConstraint::Float { .. }) {
        return 1;
    }
    0
}
