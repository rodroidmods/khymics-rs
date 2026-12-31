//! Port of `Khymics.Decompiler/Analysis/Origins/OriginAnalysis.cs`.
//!
//! 值来源求解的第一层：机器 SSA 上每颗值的线性形，和每个访存点的地址。
//! 只读 SSA；沿定义记忆化，φ / 选择 / 读 / 调用结果自己是根，所以没有迭代、没有深度上限。

use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering as AtomicOrdering};

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, MachineOpcode, OperandShiftKind, SsaMethod, SsaOperation, SsaValue, SsaValueId,
};
use khymics_core::model::{safe_numerics, TargetArchitecture};
use khymics_frontend::disasm::call_abi;

use super::super::constant_folding::ssa_attribute;
use super::super::register_operand_modifier::{
    RegisterOperandModifier, RegisterOperandModifierKind, RegisterOperandModifierValue,
};
use super::super::ssa_pass_infrastructure::SsaPassContext;
use super::super::stack_reload_analysis::operation_key;
use super::linear_form::{LinearForm, OriginRoot, OriginRootKind};

/// ABI facts used by the origin engine (port of the subset of `TargetAbiDescriptor` /
/// `TargetAbiSpec` that `OriginAnalysis` and `FrameContents` consult).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OriginAbi {
    pub(crate) architecture: TargetArchitecture,
    pub(crate) pointer_size: i32,
}

impl OriginAbi {
    pub(crate) fn from_current() -> Self {
        let architecture = call_abi::current_architecture();
        let pointer_size = if architecture == TargetArchitecture::Arm32 {
            4
        } else {
            8
        };
        Self {
            architecture,
            pointer_size,
        }
    }

    pub(crate) fn pointer_bits(self) -> i32 {
        self.pointer_size * 8
    }

    pub(crate) fn is_little_endian(self) -> bool {
        true
    }

    pub(crate) fn stack_alignment_bytes(self) -> i32 {
        match self.architecture {
            TargetArchitecture::Arm32 => 8,
            TargetArchitecture::Arm64 | TargetArchitecture::X64 => 16,
        }
    }

    pub(crate) fn is_stack_pointer_register(self, register: &str) -> bool {
        let register = register.trim();
        match self.architecture {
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

    pub(crate) fn is_return_register(self, register: &str) -> bool {
        let register = register.trim();
        match self.architecture {
            TargetArchitecture::Arm64 => {
                register.eq_ignore_ascii_case("x0")
                    || register.eq_ignore_ascii_case("x1")
                    || register.eq_ignore_ascii_case("v0")
            }
            TargetArchitecture::Arm32 => {
                register.eq_ignore_ascii_case("r0")
                    || register.eq_ignore_ascii_case("r1")
                    || register.eq_ignore_ascii_case("s0")
                    || register.eq_ignore_ascii_case("d0")
            }
            TargetArchitecture::X64 => {
                register.eq_ignore_ascii_case("rax")
                    || register.eq_ignore_ascii_case("rdx")
                    || register.eq_ignore_ascii_case("xmm0")
            }
        }
    }

    pub(crate) fn is_general_purpose_register(self, register: &str) -> bool {
        let register = register.trim().to_ascii_lowercase();
        if register.is_empty() || self.is_stack_pointer_register(&register) {
            return false;
        }
        match self.architecture {
            TargetArchitecture::Arm64 => {
                if matches!(register.as_str(), "xzr" | "wzr" | "lr" | "fp") {
                    return true;
                }
                let Some(rest) = register.strip_prefix('x').or_else(|| register.strip_prefix('w'))
                else {
                    return false;
                };
                rest.parse::<i32>().is_ok_and(|index| (0..=30).contains(&index))
            }
            TargetArchitecture::Arm32 => match register.as_str() {
                "lr" | "r14" | "pc" | "r15" | "fp" | "r11" | "ip" | "r12" => true,
                _ => register
                    .strip_prefix('r')
                    .and_then(|rest| rest.parse::<i32>().ok())
                    .is_some_and(|index| (0..=12).contains(&index)),
            },
            TargetArchitecture::X64 => {
                if register.starts_with("xmm")
                    || register.starts_with("ymm")
                    || register.starts_with("zmm")
                    || register.starts_with("st")
                {
                    return false;
                }
                matches!(
                    register.as_str(),
                    "rax" | "eax" | "ax" | "al" | "ah"
                        | "rcx" | "ecx" | "cx" | "cl" | "ch"
                        | "rdx" | "edx" | "dx" | "dl" | "dh"
                        | "rbx" | "ebx" | "bx" | "bl" | "bh"
                        | "rbp" | "ebp" | "bp" | "bpl"
                        | "rsi" | "esi" | "si" | "sil"
                        | "rdi" | "edi" | "di" | "dil"
                        | "rip" | "eip"
                ) || register
                    .strip_prefix('r')
                    .and_then(|rest| {
                        let digits = rest
                            .strip_suffix('d')
                            .or_else(|| rest.strip_suffix('w'))
                            .or_else(|| rest.strip_suffix('b'))
                            .unwrap_or(rest);
                        digits.parse::<i32>().ok()
                    })
                    .is_some_and(|index| (8..=15).contains(&index))
            }
        }
    }

    pub(crate) fn instruction_alignment(self) -> i32 {
        match self.architecture {
            TargetArchitecture::Arm32 => 2,
            TargetArchitecture::Arm64 => 4,
            TargetArchitecture::X64 => 1,
        }
    }
}

/// 访存点：一条读 / 写指令访问的地址（线性形）、字节数和读出 / 写入的各路值。
#[derive(Clone, Debug)]
pub struct MemorySite {
    pub operation: SsaOperation,
    /// 这条指令在 `OriginFacts::method` 里的身份（`operation_key`）：`operation` 是克隆，
    /// 它自己的地址和块里那条对不上，按引用相等查表要用这个键。
    pub key: usize,
    pub block: BlockId,
    pub is_store: bool,
    pub address: LinearForm,
    pub size: i32,
    pub values: Arc<[SsaValueId]>,
}

/// 地址按线性形直接读出的类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressKind {
    /// `入口 sp + 常数`：本方法帧上的一格。
    Frame,
    /// `入口 sp + 常数 − 运行期的量`：alloca 块 / 挪过 sp 之后的出参区。
    StackRegion,
    /// 纯常数：镜像里的数据（GOT、usage 槽、只读表、静态数据）。
    Image,
    /// `根 + 常数`：根指向的对象 / 存储内部的固定位移。
    Rooted,
    /// `根 + Σ 下标 × 步长 + 常数`：元素。
    Indexed,
    /// 以上都不是（窄地址、没有系数为 1 的根、几个根都像基址）。
    Unknown,
}

impl Default for AddressKind {
    fn default() -> Self {
        Self::Unknown
    }
}

impl std::fmt::Display for AddressKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressClass {
    pub kind: AddressKind,
    pub base: OriginRoot,
    pub offset: i64,
    pub reason: Option<String>,
}

impl AddressClass {
    pub fn new(kind: AddressKind, base: OriginRoot, offset: i64, reason: Option<String>) -> Self {
        Self {
            kind,
            base,
            offset,
            reason,
        }
    }

    pub fn default_root(kind: AddressKind, offset: i64, reason: Option<String>) -> Self {
        Self {
            kind,
            base: OriginRoot {
                kind: OriginRootKind::Entry,
                value: SsaValueId(0),
            },
            offset,
            reason,
        }
    }
}

static TOKENS: AtomicI32 = AtomicI32::new(0);

pub struct OriginFacts {
    method: Arc<SsaMethod>,
    /// `Run` 时传入的那份 `SsaMethod` 的地址：C# 以引用相等认「正是当前环境那份事实的
    /// 方法」(`OriginScope.BindEntry`/`IdentityOf`)，Rust 这份事实持有方法克隆，
    /// 调用方手里的 `&SsaMethod` 与克隆不是同一分配，须按原地址对齐（见 `is_method`）。
    source_method: usize,
    token: i32,
    abi: OriginAbi,
    // NOTE(port): 以下表在 `Run` 里建成后只读（`forms` 是纯记忆化缓存）；
    // 包一层 `Arc` 使 `clone_for_frame` 为 O(1)。此前每次克隆都深拷贝全部表
    // （含每条指令的 `SsaOperation`），而 `OriginScope::facts_and_types` /
    // `through` 等热路径每次调用都会克隆，导致 O(n²) 分配。
    definitions: Arc<IndexMap<SsaValueId, (SsaOperation, i32)>>,
    kills: Arc<IndexMap<SsaValueId, SsaOperation>>,
    forms: Arc<std::cell::RefCell<IndexMap<SsaValueId, LinearForm>>>,
    blocks: Arc<IndexMap<usize, BlockId>>,
    sites: Arc<Vec<MemorySite>>,
    loaded_by: Arc<IndexMap<SsaValueId, MemorySite>>,
    agreed_phis: Arc<IndexMap<SsaValueId, LinearForm>>,
    stack_writes: Arc<IndexMap<usize, SsaValueId>>,
    named: Arc<HashMap<Arc<str>, HashMap<i32, Vec<SsaValueId>>>>,
    calls_by_address: Arc<IndexMap<u64, Vec<SsaOperation>>>,
    sites_by_operation: Arc<IndexMap<usize, MemorySite>>,
    sites_by_address: Arc<IndexMap<u64, Vec<MemorySite>>>,
}

pub(crate) static C_ORIGINS_RUN: crate::prof::Counter = crate::prof::Counter::new("origins.run");
pub(crate) static C_ORIGINS_NEW: crate::prof::Counter = crate::prof::Counter::new("origins.new");
pub(crate) static C_ORIGINS_AGREE: crate::prof::Counter = crate::prof::Counter::new("origins.agree_phis");
pub(crate) static C_ORIGINS_INDEXES: crate::prof::Counter = crate::prof::Counter::new("origins.build_indexes");

impl OriginFacts {
    fn new(method: &SsaMethod) -> Self {
        C_ORIGINS_NEW.time(|| Self::new_inner(method))
    }

    fn new_inner(method: &SsaMethod) -> Self {
        let source_method = method as *const SsaMethod as usize;
        // Build every map from the owned clone so pointer-keyed lookups stay
        // consistent within this facts object.
        let method_owned = Arc::new(clone_method(method));
        let method: &SsaMethod = &method_owned;
        let mut definitions: IndexMap<SsaValueId, (SsaOperation, i32)> = IndexMap::default();
        let mut kills: IndexMap<SsaValueId, SsaOperation> = IndexMap::default();
        let mut blocks: IndexMap<usize, BlockId> = IndexMap::default();
        let mut stack_writes: IndexMap<usize, SsaValueId> = IndexMap::default();
        let mut named: HashMap<Arc<str>, HashMap<i32, Vec<SsaValueId>>> = HashMap::default();
        for value in method.values.values() {
            if !value.variable.is_empty() {
                named
                    .entry(value.variable.clone())
                    .or_default()
                    .entry(value.version)
                    .or_default()
                    .push(value.id);
            }
        }

        let mut sorted_blocks: Vec<_> = method.blocks.values().collect();
        sorted_blocks.sort_by_key(|block| block.id.0);
        for block in sorted_blocks {
            for operation in block.operations.iter() {
                blocks.insert(operation_key(operation), block.id);
                for (index, output) in operation.outputs.iter().enumerate() {
                    definitions.insert(*output, (operation.clone(), index as i32));
                }

                for killed in operation.kills.iter() {
                    kills.entry(*killed).or_insert_with(|| operation.clone());
                }

                // 写 sp 的死指令（墓碑上留着原运算与输入）：那颗 sp 值照原运算算线性形。
                if let Some(retired) = Self::retired(method, operation)
                    && !definitions.contains_key(&retired.outputs[0])
                {
                    let output = retired.outputs[0];
                    definitions.insert(output, (retired.clone(), 0));
                    blocks.insert(operation_key(&retired), block.id);
                    stack_writes.insert(operation_key(operation), output);
                }
            }
        }

        Self {
            method: method_owned,
            source_method,
            token: TOKENS.fetch_add(1, AtomicOrdering::SeqCst) + 1,
            abi: OriginAbi::from_current(),
            definitions: Arc::new(definitions),
            kills: Arc::new(kills),
            forms: Arc::new(std::cell::RefCell::new(IndexMap::default())),
            blocks: Arc::new(blocks),
            sites: Arc::new(Vec::new()),
            loaded_by: Arc::new(IndexMap::default()),
            agreed_phis: Arc::new(IndexMap::default()),
            stack_writes: Arc::new(stack_writes),
            named: Arc::new(named),
            calls_by_address: Arc::new(IndexMap::default()),
            sites_by_operation: Arc::new(IndexMap::default()),
            sites_by_address: Arc::new(IndexMap::default()),
        }
    }

    /// 这条墓碑原来是一条写 sp 的指令：它写进 sp 的那颗值（线性形可查）。不是为空。
    pub fn stack_pointer_written_by(&self, operation: &SsaOperation) -> Option<SsaValueId> {
        self.stack_writes.get(&operation_key(operation)).copied()
    }

    /// 墓碑上记着的原指令（运算、输入、输出），还原成一条只用来算线性形的运算；没有记录或记录读不出为空。
    fn retired(method: &SsaMethod, operation: &SsaOperation) -> Option<SsaOperation> {
        if operation.opcode != MachineOpcode::Nop {
            return None;
        }
        let attributes = operation.attributes.as_ref()?;
        let opcode_text = attributes.get(SsaPassContext::RETIRED_OPCODE)?;
        let inputs_text = attributes.get(SsaPassContext::RETIRED_INPUTS)?;
        let output_text = attributes.get(SsaPassContext::RETIRED_OUTPUT)?;
        let opcode = parse_machine_opcode(opcode_text)?;
        let output: i32 = output_text.trim().parse().ok()?;
        if !method.values.contains_key(&SsaValueId(output)) {
            return None;
        }

        let mut inputs: Vec<SsaValueId> = Vec::new();
        for text in inputs_text.split(',').filter(|text| !text.is_empty()) {
            let input: i32 = text.trim().parse().ok()?;
            if !method.values.contains_key(&SsaValueId(input)) {
                return None;
            }
            inputs.push(SsaValueId(input));
        }

        let mut retired = operation.clone();
        retired.opcode = opcode;
        retired.inputs = Arc::from(inputs);
        retired.outputs = Arc::from(vec![SsaValueId(output)]);
        Some(retired)
    }

    pub fn method(&self) -> &SsaMethod {
        &self.method
    }

    /// Shared handle to the method: lets a loop iterate the blocks without
    /// cloning the block map or borrowing `self`.
    pub fn method_arc(&self) -> Arc<SsaMethod> {
        self.method.clone()
    }

    /// 这份 `method` 是不是本事实由之算出的那份 SSA（C# 的 `ReferenceEquals(Facts.Method, method)`）：
    /// 本事实持有克隆，所以对所有权克隆的指针相等、或对 `Run` 的入参地址相等，都算同一份。
    pub fn is_method(&self, method: &SsaMethod) -> bool {
        std::ptr::eq(self.method.as_ref(), method)
            || self.source_method == method as *const SsaMethod as usize
    }

    /// Clone sharing the same underlying method allocation (operation
    /// pointer identity is preserved across clones).
    pub fn clone_for_frame(&self) -> OriginFacts {
        // 所有重表都是 Arc 共享（只读 + forms 纯记忆化缓存），克隆 O(1)。
        OriginFacts {
            method: self.method.clone(),
            source_method: self.source_method,
            token: self.token,
            abi: self.abi,
            definitions: self.definitions.clone(),
            kills: self.kills.clone(),
            forms: self.forms.clone(),
            blocks: self.blocks.clone(),
            sites: self.sites.clone(),
            loaded_by: self.loaded_by.clone(),
            agreed_phis: self.agreed_phis.clone(),
            stack_writes: self.stack_writes.clone(),
            named: self.named.clone(),
            calls_by_address: self.calls_by_address.clone(),
            sites_by_operation: self.sites_by_operation.clone(),
            sites_by_address: self.sites_by_address.clone(),
        }
    }

    /// 这份事实的记号（进程内唯一）：语义局部的 SSA 身份里带着它。
    pub fn token(&self) -> i32 {
        self.token
    }

    pub(crate) fn abi(&self) -> OriginAbi {
        self.abi
    }

    pub(crate) fn pointer_size(&self) -> i32 {
        self.abi.pointer_size
    }

    pub(crate) fn pointer_bits(&self) -> i32 {
        self.abi.pointer_bits()
    }

    pub(crate) fn architecture(&self) -> TargetArchitecture {
        self.abi.architecture
    }

    pub(crate) fn is_little_endian(&self) -> bool {
        self.abi.is_little_endian()
    }

    pub(crate) fn stack_alignment_bytes(&self) -> i32 {
        self.abi.stack_alignment_bytes()
    }

    pub(crate) fn is_stack_pointer_register(&self, register: &str) -> bool {
        self.abi.is_stack_pointer_register(register)
    }

    pub(crate) fn is_return_register(&self, register: &str) -> bool {
        self.abi.is_return_register(register)
    }

    pub(crate) fn is_general_purpose_register(&self, register: &str) -> bool {
        self.abi.is_general_purpose_register(register)
    }

    pub fn sites(&self) -> &[MemorySite] {
        &self.sites
    }

    pub fn run(method: &SsaMethod) -> OriginFacts {
        C_ORIGINS_RUN.time(|| Self::run_inner(method))
    }

    fn run_inner(method: &SsaMethod) -> OriginFacts {
        let mut facts = OriginFacts::new(method);
        facts.agree_phis();
        let mut sorted_blocks: Vec<_> = facts.method.blocks.values().collect();
        sorted_blocks.sort_by_key(|block| block.id.0);
        for block in sorted_blocks {
            for operation in block.operations.iter() {
                if matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                    && let Some(site) = facts.site_of(operation, block.id)
                {
                    Arc::make_mut(&mut facts.sites).push(site.clone());
                    if !site.is_store {
                        for value in site.values.iter() {
                            Arc::make_mut(&mut facts.loaded_by).insert(*value, site.clone());
                        }
                    }
                }
            }
        }
        facts.build_indexes();
        facts
    }

    fn build_indexes(&mut self) {
        C_ORIGINS_INDEXES.time(|| self.build_indexes_inner())
    }

    fn build_indexes_inner(&mut self) {
        for site in self.sites.iter() {
            Arc::make_mut(&mut self.sites_by_operation)
                .insert(site.key, site.clone());
            let mut addresses: IndexSet<u64> = IndexSet::default();
            for item in site.operation.evidence.items() {
                if item.source_kind == khymics_core::evidence::EvidenceSourceKind::Instruction
                    && let Some(address) = item.address_start
                {
                    addresses.insert(address);
                }
            }
            for address in addresses {
                Arc::make_mut(&mut self.sites_by_address)
                    .entry(address)
                    .or_default()
                    .push(site.clone());
            }
        }

        for operation in self
            .method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) && let Some(address) = Self::call_address(operation)
            {
                Arc::make_mut(&mut self.calls_by_address)
                    .entry(address)
                    .or_default()
                    .push(operation.clone());
            }
        }
    }

    /// 各路来源相同的汇合就是那个来源：`φ(sp − 96, sp − 96)` 仍是 `sp − 96`。
    /// 回边上原样带回自己的那一路不算。每认出一个，依赖它的线性形重算；到没有新的为止。
    fn agree_phis(&mut self) {
        C_ORIGINS_AGREE.time(|| self.agree_phis_inner())
    }

    fn agree_phis_inner(&mut self) {
        let mut phis: Vec<(SsaValueId, SsaOperation)> = self
            .definitions
            .iter()
            .filter(|(_, (operation, _))| {
                operation.opcode == MachineOpcode::Phi && !operation.phi_inputs.is_empty()
            })
            .map(|(value, (operation, _))| (*value, operation.clone()))
            .collect();
        if phis.is_empty() {
            return;
        }
        phis.sort_by_key(|(value, _)| value.0);
        let phi_ops: HashMap<SsaValueId, SsaOperation> = phis
            .iter()
            .map(|(value, operation)| (*value, operation.clone()))
            .collect();

        loop {
            let mut any_agreed = false;
            let unresolved: Vec<SsaValueId> = phis
                .iter()
                .map(|(value, _)| *value)
                .filter(|value| !self.agreed_phis.contains_key(value))
                .collect();
            if unresolved.is_empty() {
                break;
            }

            let unresolved_set: IndexSet<SsaValueId> = unresolved.iter().copied().collect();
            let mut deps: HashMap<SsaValueId, Vec<SsaValueId>> = HashMap::default();
            for p in &unresolved {
                let mut list: Vec<SsaValueId> = Vec::new();
                if let Some(operation) = phi_ops.get(p) {
                    for input in operation.phi_inputs.iter() {
                        let form = self.form_of(input.value);
                        for root in form.terms().keys() {
                            if root.kind == OriginRootKind::Phi
                                && unresolved_set.contains(&root.value)
                                && !list.contains(&root.value)
                            {
                                list.push(root.value);
                            }
                        }
                    }
                }
                deps.insert(*p, list);
            }

            let sccs = Self::compute_phi_sccs(&unresolved, &deps);
            for scc in sccs {
                let scc_set: IndexSet<SsaValueId> = scc.iter().copied().collect();
                let mut candidate: Option<LinearForm> = None;
                let mut conflict = false;
                for p in &scc {
                    if let Some(operation) = phi_ops.get(p) {
                        for input in operation.phi_inputs.iter() {
                            let form = self.form_of(input.value);
                            let references_scc = form.terms().keys().any(|root| {
                                root.kind == OriginRootKind::Phi
                                    && scc_set.contains(&root.value)
                            });
                            if references_scc {
                                continue;
                            }

                            match &candidate {
                                None => candidate = Some(form),
                                Some(current) if *current != form => {
                                    conflict = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                    if conflict {
                        break;
                    }
                }

                if conflict {
                    continue;
                }
                let Some(candidate) = candidate else {
                    continue;
                };

                let width_matches = scc
                    .iter()
                    .all(|p| self.form_of(*p).width() == candidate.width());
                if !width_matches {
                    continue;
                }

                for p in &scc {
                    Arc::make_mut(&mut self.agreed_phis).insert(*p, candidate.clone());
                }
                self.forms.borrow_mut().clear();

                let mut verified = true;
                for p in &scc {
                    if let Some(operation) = phi_ops.get(p) {
                        for input in operation.phi_inputs.iter() {
                            if self.form_of(input.value) != candidate {
                                verified = false;
                                break;
                            }
                        }
                    }
                    if !verified {
                        break;
                    }
                }

                if verified {
                    any_agreed = true;
                } else {
                    for p in &scc {
                        Arc::make_mut(&mut self.agreed_phis).shift_remove(p);
                    }
                    self.forms.borrow_mut().clear();
                }
            }

            if !any_agreed {
                break;
            }
        }
    }

    fn compute_phi_sccs(
        nodes: &[SsaValueId],
        deps: &HashMap<SsaValueId, Vec<SsaValueId>>,
    ) -> Vec<Vec<SsaValueId>> {
        let mut result: Vec<Vec<SsaValueId>> = Vec::new();
        let mut index_map: HashMap<SsaValueId, usize> = HashMap::default();
        let mut low_link: HashMap<SsaValueId, usize> = HashMap::default();
        let mut on_stack: IndexSet<SsaValueId> = IndexSet::default();
        let mut tarjan_stack: Vec<SsaValueId> = Vec::new();
        let mut call_stack: Vec<(SsaValueId, usize)> = Vec::new();
        let mut next_index: usize = 0;

        for &start in nodes {
            if index_map.contains_key(&start) {
                continue;
            }

            index_map.insert(start, next_index);
            low_link.insert(start, next_index);
            next_index += 1;
            tarjan_stack.push(start);
            on_stack.insert(start);
            call_stack.push((start, 0));

            while let Some((v, edge_index)) = call_stack.pop() {
                let edges = deps.get(&v).map(Vec::as_slice).unwrap_or(&[]);
                if edge_index < edges.len() {
                    call_stack.push((v, edge_index + 1));
                    let w = edges[edge_index];
                    if let Some(&w_index) = index_map.get(&w) {
                        if on_stack.contains(&w) {
                            let low = low_link.get(&v).copied().unwrap_or(0);
                            low_link.insert(v, low.min(w_index));
                        }
                    } else {
                        index_map.insert(w, next_index);
                        low_link.insert(w, next_index);
                        next_index += 1;
                        tarjan_stack.push(w);
                        on_stack.insert(w);
                        call_stack.push((w, 0));
                    }
                    continue;
                }

                if low_link.get(&v).copied() == index_map.get(&v).copied() {
                    let mut scc: Vec<SsaValueId> = Vec::new();
                    loop {
                        let member = tarjan_stack.pop().expect("tarjan stack");
                        on_stack.shift_remove(&member);
                        scc.push(member);
                        if member == v {
                            break;
                        }
                    }
                    result.push(scc);
                }

                if let Some(&(parent, _)) = call_stack.last() {
                    let low_parent = low_link.get(&parent).copied().unwrap_or(0);
                    let low_v = low_link.get(&v).copied().unwrap_or(0);
                    low_link.insert(parent, low_parent.min(low_v));
                }
            }
        }

        result
    }

    /// 定义这颗值的运算和它是第几个输出；入口值、被破坏的值没有。
    pub fn definition_of(&self, value: SsaValueId) -> Option<(&SsaOperation, i32)> {
        self.definitions
            .get(&value)
            .map(|(operation, index)| (operation, *index))
    }

    /// 这颗值是哪次调用之后、哪颗寄存器里的值。
    pub fn call_of(&self, value: SsaValueId) -> Option<(SsaOperation, String)> {
        let described = self.method.values.get(&value)?;
        if described.variable.is_empty() {
            return None;
        }

        if let Some((definition, _)) = self.definitions.get(&value) {
            return if matches!(
                definition.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall
            ) {
                Some((definition.clone(), described.variable.to_string()))
            } else {
                None
            };
        }

        let killer = self.kills.get(&value)?;
        if matches!(killer.opcode, MachineOpcode::Call | MachineOpcode::TailCall) {
            Some((killer.clone(), described.variable.to_string()))
        } else {
            None
        }
    }

    /// 按「寄存器名 + 版本」找 SSA 值（存在命名碰撞时安全返回空，避免误命中）。
    pub fn value_named(&self, variable: &str, version: i32) -> Option<SsaValueId> {
        match self.values_named(variable, version) {
            [single] => Some(*single),
            _ => None,
        }
    }

    /// 按「寄存器名 + 版本」找全部同名同版本的 SSA 值。
    pub fn values_named(&self, variable: &str, version: i32) -> &[SsaValueId] {
        self.named
            .get(variable)
            .and_then(|by_version| by_version.get(&version))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// 指令地址 `instruction` 上的那次调用（一条 `bl` / `blr` 一个；同一地址对上几个时不认）。
    pub fn call_at(&self, instruction: u64) -> Option<SsaOperation> {
        let calls = self.calls_by_address.get(&instruction);
        match calls {
            Some(calls) if calls.len() == 1 => Some(calls[0].clone()),
            _ => None,
        }
    }

    /// 调用指令的地址：运算证据里的第一个地址（降层给占位值记的也是它）。
    pub fn call_address(call: &SsaOperation) -> Option<u64> {
        call.evidence
            .items()
            .iter()
            .filter_map(|item| item.address_start)
            .next()
    }

    /// 证据里出现的调用指令（语义层的调用结点带着原指令的证据）。
    pub fn calls_in(&self, evidence: &EvidenceSet) -> Vec<SsaOperation> {
        let mut found: Vec<SsaOperation> = Vec::new();
        let addresses: IndexSet<u64> = evidence
            .items()
            .iter()
            .filter_map(|item| item.address_start)
            .collect();
        for address in addresses {
            if let Some(call) = self.call_at(address)
                && !found
                    .iter()
                    .any(|existing| operation_key(existing) == operation_key(&call))
            {
                found.push(call);
            }
        }

        found
    }

    /// 这条运算在哪个块里。
    pub fn block_of(&self, operation: &SsaOperation) -> Option<BlockId> {
        self.blocks.get(&operation_key(operation)).copied()
    }

    /// 这条读 / 写指令的访存点（地址算得出时）。
    pub fn site_of_operation(&self, operation: &SsaOperation) -> Option<MemorySite> {
        self.sites_by_operation
            .get(&operation_key(operation))
            .cloned()
    }

    /// 指令地址 `instruction` 上的访存点（语义层的结点在证据里带着原指令的地址）。
    pub fn sites_at(&self, instruction: u64) -> Vec<MemorySite> {
        self.sites_by_address
            .get(&instruction)
            .cloned()
            .unwrap_or_default()
    }

    /// 读出这颗值的访存点（值是 `Memory` 根时）。
    pub fn load_of(&self, value: SsaValueId) -> Option<MemorySite> {
        self.loaded_by.get(&value).cloned()
    }

    /// 这颗值当 `width` 位用时的线性形。
    pub fn form_as(&self, value: SsaValueId, width: i32) -> LinearForm {
        // FormAs takes &self in C# but FormOf memoizes; use interior path via clone-free call:
        // (FormOf requires &mut for memoization in this port; see form_of_cached.)
        self.form_as_impl(value, width)
    }

    fn form_as_impl(&self, value: SsaValueId, width: i32) -> LinearForm {
        self.fit(value, width, OriginRootKind::ZeroExtended)
            .unwrap_or_else(|| self.form_of(value))
    }

    pub fn classify(&self, address: &LinearForm) -> AddressClass {
        let pointer_bits = self.pointer_bits();
        if address.width() != pointer_bits {
            return AddressClass::default_root(
                AddressKind::Unknown,
                address.constant(),
                Some(format!("地址不是 {pointer_bits} 位")),
            );
        }

        if address.is_constant() {
            return AddressClass::default_root(AddressKind::Image, address.constant(), None);
        }

        let stack = address
            .terms()
            .iter()
            .find(|(root, _)| root.kind == OriginRootKind::EntryStack)
            .map(|(root, coefficient)| (*root, *coefficient));
        if let Some((stack_root, coefficient)) = stack
            && coefficient == 1
        {
            return AddressClass::new(
                if address.terms().len() == 1 {
                    AddressKind::Frame
                } else {
                    AddressKind::StackRegion
                },
                stack_root,
                address.constant(),
                None,
            );
        }

        if let Some((root, offset)) = address.try_single_root() {
            return AddressClass::new(AddressKind::Rooted, root, offset, None);
        }

        // 单趟数出来：系数为 1 的根有几个、其中非 32 位扩展的指针候选有几个（不分配 Vec）。
        let mut base_count: usize = 0;
        let mut single_base: Option<OriginRoot> = None;
        let mut pointer_count: usize = 0;
        let mut pointer_base: Option<OriginRoot> = None;
        for (root, coefficient) in address.terms() {
            if *coefficient != 1 {
                continue;
            }
            base_count += 1;
            single_base = Some(*root);
            if !matches!(
                root.kind,
                OriginRootKind::SignExtended | OriginRootKind::ZeroExtended
            ) {
                pointer_count += 1;
                pointer_base = Some(*root);
            }
        }
        if base_count > 1 && pointer_count == 1 {
            // 32 位符号 / 零扩展到 64 位的根是 32 位整数下标，绝不会是 64 位基址指针。
            return AddressClass::new(
                AddressKind::Indexed,
                pointer_base.expect("刚数过"),
                address.constant(),
                None,
            );
        }

        match base_count {
            1 => AddressClass::new(
                AddressKind::Indexed,
                single_base.expect("刚数过"),
                address.constant(),
                None,
            ),
            0 => AddressClass::default_root(
                AddressKind::Unknown,
                address.constant(),
                Some("没有系数为 1 的根".to_string()),
            ),
            _ => AddressClass::default_root(
                AddressKind::Unknown,
                address.constant(),
                Some("几个根的系数都是 1，分不出基址".to_string()),
            ),
        }
    }

    /// 把线性形里的根展开成读得懂的来历（读出来的值写成 `[地址]`），最多往里 `depth` 层。
    pub fn describe(&self, form: &LinearForm, depth: i32) -> String {
        let mut parts: Vec<String> = Vec::new();
        for (root, coefficient) in form.terms() {
            let text = self.describe_root(*root, depth);
            parts.push(if *coefficient == 1 {
                text
            } else if *coefficient == -1 {
                format!("-{}", text)
            } else {
                format!("{}*{}", coefficient, text)
            });
        }

        if form.constant() != 0 || parts.is_empty() {
            parts.push(safe_numerics::format_signed_hex(form.constant()));
        }

        parts.join(" + ").replace("+ -", "- ")
    }

    pub fn describe_default(&self, form: &LinearForm) -> String {
        self.describe(form, 4)
    }

    fn describe_root(&self, root: OriginRoot, depth: i32) -> String {
        let name = self
            .method
            .values
            .get(&root.value)
            .map(|value| value.variable.to_string())
            .unwrap_or_else(|| root.value.to_string());
        match root.kind {
            OriginRootKind::EntryStack => "SP0".to_string(),
            OriginRootKind::Entry => format!("入口.{}", name),
            OriginRootKind::Memory => {
                if depth > 0
                    && let Some(site) = self.load_of(root.value)
                {
                    format!("[{}]", self.describe(&site.address, depth - 1))
                } else {
                    "[…]".to_string()
                }
            }
            OriginRootKind::Call => match self.call_of(root.value) {
                Some((call, _)) => format!("调用@{}.{}", call.source_operation.0, name),
                None => format!("调用.{}", name),
            },
            OriginRootKind::Phi => format!("φ({})", root.value),
            OriginRootKind::Select => format!("选择({})", root.value),
            OriginRootKind::SignExtended | OriginRootKind::ZeroExtended => {
                let prefix = if root.kind == OriginRootKind::SignExtended {
                    "sext("
                } else {
                    "zext("
                };
                let inner = if depth > 0 {
                    self.describe(&self.form_of(root.value), depth - 1)
                } else {
                    "…".to_string()
                };
                format!("{}{})", prefix, inner)
            }
            OriginRootKind::Computed => match self.definition_of(root.value) {
                Some((operation, _)) => format!("{:?}({})", operation.opcode, root.value),
                None => format!("运算({})", root.value),
            },
            _ => format!("无值({})", name),
        }
    }

    /// 算这颗值的线性形之前要先有线性形的值（φ / 选择 / 读 / 调用是根，不往里走）。
    fn dependencies(&self, value: SsaValueId) -> Vec<SsaValueId> {
        let Some(described) = self.method.values.get(&value) else {
            return Vec::new();
        };
        if described.constant.is_some() {
            return Vec::new();
        }
        let Some((operation, _)) = self.definitions.get(&value) else {
            return Vec::new();
        };
        match operation.opcode {
            MachineOpcode::Copy
            | MachineOpcode::Truncate
            | MachineOpcode::ZeroExtend
            | MachineOpcode::SignExtend
                if operation.inputs.len() == 1 =>
            {
                operation.inputs.to_vec()
            }
            MachineOpcode::Multiply | MachineOpcode::Subtract
                if matches!(operation.inputs.len(), 2 | 3) =>
            {
                operation.inputs.to_vec()
            }
            MachineOpcode::Add
            | MachineOpcode::ShiftLeft
            | MachineOpcode::And
            | MachineOpcode::Or
            | MachineOpcode::Xor
            | MachineOpcode::LogicalShiftRight
            | MachineOpcode::ArithmeticShiftRight
                if operation.inputs.len() == 2 =>
            {
                operation.inputs.to_vec()
            }
            MachineOpcode::Load | MachineOpcode::Store
                if Self::is_writeback(operation, described) =>
            {
                match Self::address_input(operation) {
                    Some(address) => vec![operation.inputs[address]],
                    None => Vec::new(),
                }
            }
            _ => Vec::new(),
        }
    }

    pub fn form_of(&self, value: SsaValueId) -> LinearForm {
        // 作用域内抄出再判：守卫不跨越后面的 borrow_mut。
        let known = { self.forms.borrow().get(&value).cloned() };
        if let Some(known) = known {
            return known;
        }

        // 显式栈：定义链可以很长，不走语言栈；用 onPath 追踪活动路径，遇到非 Phi 环时按根截断。
        let mut pending: Vec<SsaValueId> = vec![value];
        let mut on_path: IndexSet<SsaValueId> = IndexSet::default();
        while let Some(current) = pending.last().copied() {
            if self.forms.borrow().contains_key(&current) {
                pending.pop();
                on_path.shift_remove(&current);
                continue;
            }

            let deps = self.dependencies(current);

            if on_path.contains(&current) {
                // 当前节点的所有非环依赖已展开完（或依赖回到活动路径上形成环）。
                let unresolved: Vec<SsaValueId> = deps
                    .into_iter()
                    .filter(|dependency| !self.forms.borrow().contains_key(dependency))
                    .collect();
                let form = if unresolved.is_empty() {
                    self.transfer(current)
                } else {
                    self.cycle_root(current)
                };
                self.forms.borrow_mut().insert(current, form);
                pending.pop();
                on_path.shift_remove(&current);
                continue;
            }

            let missing: Vec<SsaValueId> = deps
                .iter()
                .copied()
                .filter(|dependency| {
                    !self.forms.borrow().contains_key(dependency) && !on_path.contains(dependency)
                })
                .collect();
            if missing.is_empty() {
                let has_cycle_dep = deps
                    .iter()
                    .any(|dependency| !self.forms.borrow().contains_key(dependency));
                let form = if has_cycle_dep {
                    self.cycle_root(current)
                } else {
                    self.transfer(current)
                };
                self.forms.borrow_mut().insert(current, form);
                pending.pop();
                continue;
            }

            on_path.insert(current);
            for dependency in missing {
                pending.push(dependency);
            }
        }

        self.forms.borrow()[&value].clone()
    }

    fn cycle_root(&self, id: SsaValueId) -> LinearForm {
        let width = self
            .method
            .values
            .get(&id)
            .map(|described| described.width)
            .filter(|width| *width > 0 && *width <= 64)
            .unwrap_or(64);
        LinearForm::root(
            OriginRoot {
                kind: OriginRootKind::Computed,
                value: id,
            },
            width,
        )
    }

    /// 一颗值的线性形。按定义它的 `MachineOpcode` 逐类给出；依赖都已算好。
    fn transfer(&self, value: SsaValueId) -> LinearForm {
        let pointer_bits = self.pointer_bits();
        let Some(described) = self.method.values.get(&value).cloned() else {
            return LinearForm::root(
                OriginRoot {
                    kind: OriginRootKind::Undefined,
                    value,
                },
                pointer_bits,
            );
        };

        let width = if described.width > 0 && described.width <= 64 {
            described.width
        } else {
            pointer_bits
        };
        if let Some(constant) = described.constant {
            return LinearForm::const_value(constant as i64, width);
        }

        let Some((operation, _index)) = self.definitions.get(&value).cloned() else {
            // 没有定义：被调用破坏的寄存器没有值；其余是入口时寄存器里的值（sp/rsp 的那一颗是入口栈指针）。
            let kind = match self.kills.get(&value) {
                Some(killer) => {
                    if matches!(killer.opcode, MachineOpcode::Call | MachineOpcode::TailCall) {
                        OriginRootKind::Call
                    } else {
                        OriginRootKind::Undefined
                    }
                }
                None => {
                    if described.version != 0 {
                        OriginRootKind::Undefined
                    } else if self.is_stack_pointer_register(described.variable.as_ref()) {
                        OriginRootKind::EntryStack
                    } else {
                        OriginRootKind::Entry
                    }
                }
            };
            return LinearForm::root(OriginRoot { kind, value }, width);
        };

        let atom = |kind: OriginRootKind| LinearForm::root(OriginRoot { kind, value }, width);
        match operation.opcode {
            MachineOpcode::Copy | MachineOpcode::Truncate if operation.inputs.len() == 1 => {
                // 截断在环里是精确的；拷贝到更宽的寄存器不是线性的（见下面的扩展）。
                self.fit(operation.inputs[0], width, OriginRootKind::Computed)
                    .unwrap_or_else(|| atom(OriginRootKind::Computed))
            }
            MachineOpcode::ZeroExtend if operation.inputs.len() == 1 => {
                self.extended_by_operation(&operation, value, width, false)
            }
            MachineOpcode::SignExtend if operation.inputs.len() == 1 => {
                self.extended_by_operation(&operation, value, width, true)
            }
            MachineOpcode::Subtract
                if matches!(operation.inputs.len(), 2 | 3)
                    && ssa_attribute(&operation, "mnemonic").is_some_and(|mnemonic| {
                        matches!(
                            mnemonic.to_ascii_lowercase().as_str(),
                            "mneg" | "smnegl" | "umnegl" | "msub" | "smsubl" | "umsubl" | "mls"
                        )
                    })
                    && !self.has_modifier(&operation) =>
            {
                let mnemonic = ssa_attribute(&operation, "mnemonic")
                    .map(|mnemonic| mnemonic.to_ascii_lowercase());
                let is_long32 = width == 64
                    && matches!(
                        mnemonic.as_deref(),
                        Some("smsubl" | "umsubl" | "smnegl" | "umnegl")
                    );
                let signed32 = matches!(mnemonic.as_deref(), Some("smsubl" | "smnegl"));
                let left = if is_long32 {
                    Some(self.extend32(operation.inputs[0], signed32, None))
                } else {
                    self.fit(operation.inputs[0], width, OriginRootKind::ZeroExtended)
                };
                let right = if is_long32 {
                    Some(self.extend32(operation.inputs[1], signed32, None))
                } else {
                    self.fit(operation.inputs[1], width, OriginRootKind::ZeroExtended)
                };
                let product = match (&left, &right) {
                    (Some(left), Some(right)) if left.is_constant() => {
                        Some(right.times(left.constant()))
                    }
                    (Some(left), Some(right)) if right.is_constant() => {
                        Some(left.times(right.constant()))
                    }
                    _ => None,
                };
                let Some(product) = product else {
                    return atom(OriginRootKind::Computed);
                };
                if operation.inputs.len() == 2 {
                    return product.times(-1);
                }
                let Some(minuend) =
                    self.fit(operation.inputs[2], width, OriginRootKind::ZeroExtended)
                else {
                    return atom(OriginRootKind::Computed);
                };
                minuend.minus(&product)
            }
            MachineOpcode::Add | MachineOpcode::Subtract if operation.inputs.len() == 2 => {
                // 比运算窄的操作数是写 w 寄存器留下的：高位是 0（零扩展）。
                let left = self.fit(operation.inputs[0], width, OriginRootKind::ZeroExtended);
                let right = self.modified(&operation, operation.inputs[1], width);
                match (left, right) {
                    (Some(left), Some(right)) => {
                        if operation.opcode == MachineOpcode::Add {
                            left.plus(&right)
                        } else {
                            left.minus(&right)
                        }
                    }
                    _ => atom(OriginRootKind::Computed),
                }
            }
            MachineOpcode::Multiply
                if matches!(operation.inputs.len(), 2 | 3) && !self.has_modifier(&operation) =>
            {
                self.transfer_multiply(&operation, width)
                    .unwrap_or_else(|| atom(OriginRootKind::Computed))
            }
            MachineOpcode::ShiftLeft
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let shifted = self.fit(operation.inputs[0], width, OriginRootKind::ZeroExtended);
                let amount_value = operation.inputs[1];
                let amount = self.form_of(amount_value);
                let Some(shifted) = shifted else {
                    return atom(OriginRootKind::Computed);
                };
                if !amount.is_constant() {
                    return atom(OriginRootKind::Computed);
                }

                if matches!(
                    self.architecture(),
                    TargetArchitecture::Arm64 | TargetArchitecture::X64
                ) && matches!(width, 32 | 64)
                {
                    let shift = (amount.constant() & (width as i64 - 1)) as i32;
                    return if shift == 0 {
                        shifted
                    } else {
                        shifted.times(1i64 << shift)
                    };
                }

                let raw_shift = (amount.constant() & 0xFF) as i32;
                if raw_shift < width {
                    if raw_shift == 0 {
                        shifted
                    } else {
                        shifted.times(1i64 << raw_shift)
                    }
                } else {
                    LinearForm::const_value(0, width)
                }
            }
            MachineOpcode::And
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let left = self.form_of(operation.inputs[0]);
                let right = self.form_of(operation.inputs[1]);
                let invert = ssa_attribute(&operation, "invert-rhs") == Some("true");
                if left.is_constant() && right.is_constant() {
                    return LinearForm::const_value(
                        left.constant()
                            & if invert {
                                !right.constant()
                            } else {
                                right.constant()
                            },
                        width,
                    );
                }

                if width == pointer_bits && (left.is_constant() ^ right.is_constant()) {
                    let (const_form, non_const_form) = if right.is_constant() {
                        (right.clone(), left.clone())
                    } else {
                        (left.clone(), right.clone())
                    };
                    if !invert || right.is_constant() {
                        let effective_mask = if invert {
                            !const_form.constant()
                        } else {
                            const_form.constant()
                        };
                        let clear_bits = if width == 64 {
                            !effective_mask
                        } else {
                            (!effective_mask) & ((1i64 << width) - 1)
                        };
                        if clear_bits > 0
                            && (clear_bits & (clear_bits + 1)) == 0
                            && clear_bits < self.stack_alignment_bytes() as i64
                            && non_const_form.width() == width
                            && let Some((stack_root, disp)) = non_const_form.try_single_root()
                            && stack_root.kind == OriginRootKind::EntryStack
                        {
                            return non_const_form.offset((disp & !clear_bits) - disp);
                        }
                    }
                }

                atom(OriginRootKind::Computed)
            }
            MachineOpcode::Xor
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let left = self.form_of(operation.inputs[0]);
                let right = self.form_of(operation.inputs[1]);
                let invert = ssa_attribute(&operation, "invert-rhs") == Some("true");
                if left.is_constant() && right.is_constant() {
                    LinearForm::const_value(
                        left.constant()
                            ^ if invert {
                                !right.constant()
                            } else {
                                right.constant()
                            },
                        width,
                    )
                } else {
                    atom(OriginRootKind::Computed)
                }
            }
            MachineOpcode::LogicalShiftRight
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let left = self.form_of(operation.inputs[0]);
                let amount = self.form_of(operation.inputs[1]);
                if !left.is_constant() || !amount.is_constant() {
                    return atom(OriginRootKind::Computed);
                }

                let shift: i32;
                if matches!(
                    self.architecture(),
                    TargetArchitecture::Arm64 | TargetArchitecture::X64
                ) && matches!(width, 32 | 64)
                {
                    shift = (amount.constant() & (width as i64 - 1)) as i32;
                } else {
                    let raw_shift = (amount.constant() & 0xFF) as i32;
                    if raw_shift >= width {
                        return LinearForm::const_value(0, width);
                    }
                    shift = raw_shift;
                }

                let value = if width == 32 {
                    ((left.constant() as u32) >> shift) as i64
                } else {
                    ((left.constant() as u64) >> shift) as i64
                };
                LinearForm::const_value(value, width)
            }
            MachineOpcode::ArithmeticShiftRight
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let left = self.form_of(operation.inputs[0]);
                let amount = self.form_of(operation.inputs[1]);
                if !left.is_constant() || !amount.is_constant() {
                    return atom(OriginRootKind::Computed);
                }

                let shift: i32;
                if matches!(
                    self.architecture(),
                    TargetArchitecture::Arm64 | TargetArchitecture::X64
                ) && matches!(width, 32 | 64)
                {
                    shift = (amount.constant() & (width as i64 - 1)) as i32;
                } else {
                    let raw_shift = (amount.constant() & 0xFF) as i32;
                    if raw_shift >= width {
                        let sign = if width == 32 {
                            if (left.constant() as i32) < 0 { -1i64 } else { 0i64 }
                        } else if left.constant() < 0 {
                            -1i64
                        } else {
                            0i64
                        };
                        return LinearForm::const_value(sign, width);
                    }
                    shift = raw_shift;
                }

                let value = if width == 32 {
                    ((left.constant() as i32) >> shift) as i64
                } else {
                    left.constant() >> shift
                };
                LinearForm::const_value(value, width)
            }
            MachineOpcode::Or
                if operation.inputs.len() == 2 && !self.has_modifier(&operation) =>
            {
                let left = self.form_of(operation.inputs[0]);
                let right = self.form_of(operation.inputs[1]);
                let invert = ssa_attribute(&operation, "invert-rhs") == Some("true");
                if left.is_constant() && right.is_constant() {
                    return LinearForm::const_value(
                        left.constant()
                            | if invert {
                                !right.constant()
                            } else {
                                right.constant()
                            },
                        width,
                    );
                }

                // `orn`（invert-rhs == "true"）不是普通按位或，绝不能走对齐栈地址 `orr` 规则。
                if invert || width != pointer_bits {
                    return atom(OriginRootKind::Computed);
                }

                // 对齐的栈地址按位或一个小常数就是加：入口 sp 按 StackAlignmentBytes 对齐，
                // 与小常数没有重叠的位时「或」就是「加」。
                let aligned = if right.is_constant() {
                    Some(left.clone())
                } else if left.is_constant() {
                    Some(right.clone())
                } else {
                    None
                };
                let bits = if right.is_constant() {
                    right.constant()
                } else {
                    left.constant()
                };
                match aligned {
                    Some(aligned)
                        if aligned.width() == pointer_bits
                            && bits > 0
                            && bits < self.stack_alignment_bytes() as i64
                            && aligned.try_single_root().is_some_and(
                                |(stack, displacement)| {
                                    stack.kind == OriginRootKind::EntryStack
                                        && (displacement & bits) == 0
                                },
                            ) =>
                    {
                        aligned.offset(bits)
                    }
                    _ => atom(OriginRootKind::Computed),
                }
            }
            MachineOpcode::Load | MachineOpcode::Store
                if Self::is_writeback(&operation, &described) =>
            {
                // 变址写回：新基址 = 旧基址 + 写回量。
                match (
                    Self::address_input(&operation),
                    Self::attribute_int(&operation, "writeback-offset"),
                ) {
                    (Some(address), Some(update)) => {
                        match self.fit(
                            operation.inputs[address],
                            width,
                            OriginRootKind::ZeroExtended,
                        ) {
                            Some(old) => old.offset(update),
                            None => atom(OriginRootKind::Computed),
                        }
                    }
                    _ => atom(OriginRootKind::Computed),
                }
            }
            MachineOpcode::Load => atom(OriginRootKind::Memory),
            MachineOpcode::Call | MachineOpcode::TailCall => atom(OriginRootKind::Call),
            MachineOpcode::Phi => self
                .agreed_phis
                .get(&value)
                .cloned()
                .unwrap_or_else(|| atom(OriginRootKind::Phi)),
            MachineOpcode::Select => atom(OriginRootKind::Select),
            _ => atom(OriginRootKind::Computed),
        }
    }

    fn transfer_multiply(&self, operation: &SsaOperation, width: i32) -> Option<LinearForm> {
        let mnemonic = ssa_attribute(operation, "mnemonic").map(|mnemonic| mnemonic.to_ascii_lowercase());
        let source_width = Self::attribute_int(operation, "source-width");
        let signed_attr = ssa_attribute(operation, "signedness")
            .is_some_and(|value| value.eq_ignore_ascii_case("signed"));
        let (left, right, addend): (Option<LinearForm>, Option<LinearForm>, Option<LinearForm>) =
            if operation.inputs.len() == 2 {
                if ((matches!(mnemonic.as_deref(), Some("smull" | "umull"))
                    || (source_width == Some(32)
                        && matches!(mnemonic.as_deref(), None | Some("mul" | "imul"))))
                    && width == 64)
                {
                    let signed = mnemonic.as_deref() == Some("smull")
                        || (mnemonic.as_deref() != Some("umull") && signed_attr);
                    (
                        Some(self.extend32(operation.inputs[0], signed, None)),
                        Some(self.extend32(operation.inputs[1], signed, None)),
                        None,
                    )
                } else if matches!(mnemonic.as_deref(), None | Some("mul" | "imul")) {
                    (
                        self.fit(operation.inputs[0], width, OriginRootKind::ZeroExtended),
                        self.fit(operation.inputs[1], width, OriginRootKind::ZeroExtended),
                        None,
                    )
                } else {
                    return None;
                }
            } else if operation.inputs.len() == 3 {
                if matches!(mnemonic.as_deref(), None | Some("madd" | "mla")) {
                    (
                        self.fit(operation.inputs[0], width, OriginRootKind::ZeroExtended),
                        self.fit(operation.inputs[1], width, OriginRootKind::ZeroExtended),
                        self.fit(operation.inputs[2], width, OriginRootKind::ZeroExtended),
                    )
                } else if matches!(mnemonic.as_deref(), Some("smaddl" | "umaddl"))
                    && width == 64
                {
                    let signed = mnemonic.as_deref() == Some("smaddl");
                    (
                        Some(self.extend32(operation.inputs[0], signed, None)),
                        Some(self.extend32(operation.inputs[1], signed, None)),
                        self.fit(operation.inputs[2], 64, OriginRootKind::ZeroExtended),
                    )
                } else {
                    return None;
                }
            } else {
                return None;
            };

        if operation.inputs.len() == 3 && addend.is_none() {
            return None;
        }

        let product = match (&left, &right) {
            (Some(left), Some(right)) if left.is_constant() => {
                Some(right.times(left.constant()))
            }
            (Some(left), Some(right)) if right.is_constant() => {
                Some(left.times(right.constant()))
            }
            _ => None,
        }?;

        Some(match addend {
            Some(addend) => addend.plus(&product),
            None => product,
        })
    }

    /// 把一颗值用到 `width` 位的运算里：同宽原样；更宽的取低位（精确）；更窄的是隐式扩展。
    fn fit(&self, value: SsaValueId, width: i32, widening: OriginRootKind) -> Option<LinearForm> {
        let form = self.form_of(value);
        if form.width() == width {
            return Some(form);
        }

        if form.width() > width {
            return Some(Self::narrow(&form, width));
        }

        match widening {
            OriginRootKind::ZeroExtended => Some(self.extended(value, width, false)),
            OriginRootKind::SignExtended => Some(self.extended(value, width, true)),
            _ => None,
        }
    }

    fn narrow(form: &LinearForm, width: i32) -> LinearForm {
        let mut narrowed = LinearForm::const_value(form.constant(), width);
        for (root, coefficient) in form.terms() {
            narrowed = narrowed.plus(&LinearForm::root(*root, width).times(*coefficient));
        }

        narrowed
    }

    fn extend32(&self, operand: SsaValueId, signed: bool, target_width: Option<i32>) -> LinearForm {
        let dest_width = target_width.unwrap_or_else(|| self.pointer_bits());
        let source = self.form_of(operand);
        if dest_width == 32 {
            return if source.width() == 32 {
                source
            } else {
                Self::narrow(&source, 32)
            };
        }

        if source.is_constant() {
            let low = source.constant() as i32;
            return LinearForm::const_value(
                if signed {
                    low as i64
                } else {
                    (low as u32) as i64
                },
                dest_width,
            );
        }

        LinearForm::root(
            OriginRoot {
                kind: if signed {
                    OriginRootKind::SignExtended
                } else {
                    OriginRootKind::ZeroExtended
                },
                value: operand,
            },
            dest_width,
        )
    }

    fn extended_by_operation(
        &self,
        operation: &SsaOperation,
        result: SsaValueId,
        width: i32,
        signed: bool,
    ) -> LinearForm {
        let source = operation.inputs[0];
        let mnemonic = ssa_attribute(operation, "mnemonic").map(|mnemonic| mnemonic.to_lowercase());
        let source_bits: Option<i32> = Self::attribute_int(operation, "source-width")
            .filter(|bits| *bits > 0)
            .map(|bits| bits as i32)
            .or(match mnemonic.as_deref() {
                Some("sxtb" | "uxtb") => Some(8),
                Some("sxth" | "uxth") => Some(16),
                Some("sxtw" | "uxtw") => Some(32),
                _ => None,
            });
        if let Some(bits) = source_bits {
            let form = self.form_of(source);
            if form.is_constant() {
                let constant = form.constant();
                let value: i64 = match bits {
                    8 => {
                        if signed {
                            constant as i8 as i64
                        } else {
                            constant as u8 as i64
                        }
                    }
                    16 => {
                        if signed {
                            constant as i16 as i64
                        } else {
                            constant as u16 as i64
                        }
                    }
                    32 => {
                        if signed {
                            constant as i32 as i64
                        } else {
                            constant as u32 as i64
                        }
                    }
                    _ => constant,
                };
                return LinearForm::const_value(value, width);
            }

            if bits == 32 && width == 64 {
                return self.extend32(source, signed, Some(64));
            }

            let atom = LinearForm::root(
                OriginRoot {
                    kind: OriginRootKind::Computed,
                    value: result,
                },
                width,
            );
            if bits == 32 && width == 32 {
                return self
                    .fit(source, 32, OriginRootKind::ZeroExtended)
                    .unwrap_or(atom);
            }

            // sxtb/sxth/uxtb/uxth 截断高位后再扩展：非常量输入不是线性的，绝不能当成恒等返回。
            return atom;
        }

        self.extended(source, width, signed)
    }

    fn extended(&self, source: SsaValueId, width: i32, signed: bool) -> LinearForm {
        let form = self.form_of(source);
        if form.width() >= width {
            return if form.width() == width {
                form
            } else {
                Self::narrow(&form, width)
            };
        }

        if form.is_constant() {
            // Constant 已按源宽度符号扩展存着；零扩展时把高位清掉。
            let bits = if signed || form.width() >= 64 {
                form.constant()
            } else {
                form.constant() & ((1i64 << form.width()) - 1)
            };
            return LinearForm::const_value(bits, width);
        }

        LinearForm::root(
            OriginRoot {
                kind: if signed {
                    OriginRootKind::SignExtended
                } else {
                    OriginRootKind::ZeroExtended
                },
                value: source,
            },
            width,
        )
    }

    /// 加减的最后一个寄存器操作数：`lsl #k` 是乘 2^k，`sxtw / uxtw #k` 是低 32 位扩展后乘 2^k；别的修饰不是线性的。
    fn modified(
        &self,
        operation: &SsaOperation,
        operand: SsaValueId,
        width: i32,
    ) -> Option<LinearForm> {
        if !self.has_modifier(operation) {
            return self.fit(operand, width, OriginRootKind::ZeroExtended);
        }

        let modifier = self.parse_modifier(operation)?;
        if !(0..64).contains(&modifier.amount) {
            return None;
        }

        match modifier.kind {
            RegisterOperandModifierKind::ShiftLeft => self
                .fit(operand, width, OriginRootKind::ZeroExtended)
                .map(|form| form.times(1i64 << modifier.amount)),
            RegisterOperandModifierKind::SignExtend | RegisterOperandModifierKind::ZeroExtend
                if modifier.source_bits == 32 && width == 64 =>
            {
                let signed = modifier.kind == RegisterOperandModifierKind::SignExtend;
                let source = self.form_of(operand);
                let extended = if source.is_constant() {
                    let low = source.constant() as i32;
                    LinearForm::const_value(
                        if signed {
                            low as i64
                        } else {
                            (low as u32) as i64
                        },
                        64,
                    )
                } else {
                    LinearForm::root(
                        OriginRoot {
                            kind: if signed {
                                OriginRootKind::SignExtended
                            } else {
                                OriginRootKind::ZeroExtended
                            },
                            value: operand,
                        },
                        64,
                    )
                };

                Some(extended.times(1i64 << modifier.amount))
            }
            _ => None,
        }
    }

    fn has_modifier(&self, operation: &SsaOperation) -> bool {
        if !operation.input_modifier.is_none() {
            return true;
        }
        if self.architecture() != TargetArchitecture::Arm64 {
            return false;
        }
        RegisterOperandModifier::has_ssa(operation)
    }

    fn parse_modifier(
        &self,
        operation: &SsaOperation,
    ) -> Option<RegisterOperandModifierValue> {
        if !operation.input_modifier.is_none() {
            let structured = operation.input_modifier;
            let (kind, bits) = match structured.kind {
                OperandShiftKind::Lsl => (RegisterOperandModifierKind::ShiftLeft, 64),
                OperandShiftKind::Lsr => (RegisterOperandModifierKind::ShiftRightLogical, 64),
                OperandShiftKind::Asr => (RegisterOperandModifierKind::ShiftRightArithmetic, 64),
                OperandShiftKind::Ror => (RegisterOperandModifierKind::RotateRight, 64),
                OperandShiftKind::Sxtb => (RegisterOperandModifierKind::SignExtend, 8),
                OperandShiftKind::Sxth => (RegisterOperandModifierKind::SignExtend, 16),
                OperandShiftKind::Sxtw => (RegisterOperandModifierKind::SignExtend, 32),
                OperandShiftKind::Sxtx => (RegisterOperandModifierKind::SignExtend, 64),
                OperandShiftKind::Uxtb => (RegisterOperandModifierKind::ZeroExtend, 8),
                OperandShiftKind::Uxth => (RegisterOperandModifierKind::ZeroExtend, 16),
                OperandShiftKind::Uxtw => (RegisterOperandModifierKind::ZeroExtend, 32),
                OperandShiftKind::Uxtx => (RegisterOperandModifierKind::ZeroExtend, 64),
                OperandShiftKind::None => (RegisterOperandModifierKind::ShiftLeft, 64),
            };
            if structured.kind != OperandShiftKind::None && (0..=63).contains(&structured.amount) {
                return Some(RegisterOperandModifierValue {
                    kind,
                    amount: structured.amount,
                    source_bits: bits,
                });
            }
        }
        if self.architecture() != TargetArchitecture::Arm64 {
            return None;
        }
        RegisterOperandModifier::try_parse_ssa(operation)
    }

    fn site_of(&self, operation: &SsaOperation, block: BlockId) -> Option<MemorySite> {
        let pointer_bits = self.pointer_bits();
        let address_input = Self::address_input(operation)?;
        let mut address = self.fit(
            operation.inputs[address_input],
            pointer_bits,
            OriginRootKind::ZeroExtended,
        )?;

        if let Some(index_at) = Self::attribute_int(operation, "indexInput")
            && index_at >= 0
            && (index_at as usize) < operation.inputs.len()
        {
            let index_input = index_at as usize;
            let shift = Self::attribute_int(operation, "index-shift").unwrap_or(0);
            let index_extend = ssa_attribute(operation, "index-extend")
                .map(|value| value.to_ascii_lowercase());
            let text = if self.architecture() == TargetArchitecture::Arm64 {
                ssa_attribute(operation, op_text_key()).unwrap_or("")
            } else {
                ""
            };
            let index = self.form_of(operation.inputs[index_input]);
            // 下标操作数显式带 sxtw/uxtw 时，即使 SSA 值宽度为指针宽度（如 `[x19, w20, sxtw #3]`），
            // 也必须从低 32 位按声明的扩展方式加宽到指针宽度。
            let lower_text = text.to_lowercase();
            let has_sxtw = index_extend.as_deref() == Some("sxtw") || lower_text.contains("sxtw");
            let has_uxtw = index_extend.as_deref() == Some("uxtw") || lower_text.contains("uxtw");
            let wide = if has_sxtw {
                self.extend32(operation.inputs[index_input], true, Some(pointer_bits))
            } else if has_uxtw {
                self.extend32(operation.inputs[index_input], false, Some(pointer_bits))
            } else if index.width() == pointer_bits {
                index.clone()
            } else {
                self.fit(
                    operation.inputs[index_input],
                    pointer_bits,
                    OriginRootKind::ZeroExtended,
                )
                .unwrap_or_else(|| self.extended(operation.inputs[index_input], pointer_bits, false))
            };
            if shift < 0 || shift >= 64 {
                return None;
            }

            address = address.plus(&wide.times(1i64 << shift));
        }

        // 后变址（`[x23], #12`）的访问地址是基址本身：位移属性是 0，写回量另记。
        address = address.offset(Self::attribute_int(operation, "displacement").unwrap_or(0));
        let is_store = operation.opcode == MachineOpcode::Store;
        let values: Arc<[SsaValueId]> = if is_store {
            Arc::from(operation.inputs[..address_input].to_vec())
        } else {
            Arc::from(
                operation
                    .outputs
                    .iter()
                    .copied()
                    .filter(|output| {
                        self.method
                            .values
                            .get(output)
                            .is_none_or(|described| !Self::is_writeback(operation, described))
                    })
                    .collect::<Vec<_>>(),
            )
        };
        Some(MemorySite {
            operation: operation.clone(),
            key: operation_key(operation),
            block,
            is_store,
            address,
            size: Self::attribute_int(operation, "size").unwrap_or(0) as i32,
            values,
        })
    }

    fn address_input(operation: &SsaOperation) -> Option<usize> {
        let index = Self::attribute_int(operation, "addressInput")?;
        if index >= 0 && (index as usize) < operation.inputs.len() {
            Some(index as usize)
        } else {
            None
        }
    }

    /// 这个输出是不是变址写回的基址寄存器（不是读出来的数据）。
    fn is_writeback(operation: &SsaOperation, output: &SsaValue) -> bool {
        let Some(attributes) = operation.attributes.as_ref() else {
            return false;
        };
        attributes
            .get("writeback")
            .is_some_and(|text| text.as_ref() == "true")
            && attributes
                .get("base-register")
                .is_some_and(|register| register.as_ref() == output.variable.as_ref())
    }

    fn attribute_int(operation: &SsaOperation, name: &str) -> Option<i64> {
        operation
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get(name))
            .and_then(|text| text.trim().parse::<i64>().ok())
    }
}

fn op_text_key() -> &'static str {
    "operand-text"
}

fn clone_method(method: &SsaMethod) -> SsaMethod {
    let mut cloned = SsaMethod::new(
        method.method.clone(),
        method.entry_block,
        method.entry_address,
    );
    for value in method.values.values() {
        cloned.add_value(value.clone());
    }
    for block in method.blocks.values() {
        cloned.add_block(block.clone());
    }
    cloned
}

fn parse_machine_opcode(text: &str) -> Option<MachineOpcode> {
    Some(match text {
        "Nop" => MachineOpcode::Nop,
        "Copy" => MachineOpcode::Copy,
        "Add" => MachineOpcode::Add,
        "Subtract" => MachineOpcode::Subtract,
        "Multiply" => MachineOpcode::Multiply,
        "SignedDivide" => MachineOpcode::SignedDivide,
        "UnsignedDivide" => MachineOpcode::UnsignedDivide,
        "And" => MachineOpcode::And,
        "Or" => MachineOpcode::Or,
        "Xor" => MachineOpcode::Xor,
        "ShiftLeft" => MachineOpcode::ShiftLeft,
        "LogicalShiftRight" => MachineOpcode::LogicalShiftRight,
        "ArithmeticShiftRight" => MachineOpcode::ArithmeticShiftRight,
        "SignExtend" => MachineOpcode::SignExtend,
        "ZeroExtend" => MachineOpcode::ZeroExtend,
        "Truncate" => MachineOpcode::Truncate,
        "BitCast" => MachineOpcode::BitCast,
        "Piece" => MachineOpcode::Piece,
        "Subpiece" => MachineOpcode::Subpiece,
        "FloatAdd" => MachineOpcode::FloatAdd,
        "FloatSubtract" => MachineOpcode::FloatSubtract,
        "FloatNegate" => MachineOpcode::FloatNegate,
        "FloatMultiply" => MachineOpcode::FloatMultiply,
        "FloatDivide" => MachineOpcode::FloatDivide,
        "FloatCompare" => MachineOpcode::FloatCompare,
        "FloatConvert" => MachineOpcode::FloatConvert,
        "Compare" => MachineOpcode::Compare,
        "Select" => MachineOpcode::Select,
        "Address" => MachineOpcode::Address,
        "Load" => MachineOpcode::Load,
        "Store" => MachineOpcode::Store,
        "Call" => MachineOpcode::Call,
        "TailCall" => MachineOpcode::TailCall,
        "Return" => MachineOpcode::Return,
        "Branch" => MachineOpcode::Branch,
        "ConditionalBranch" => MachineOpcode::ConditionalBranch,
        "IndirectBranch" => MachineOpcode::IndirectBranch,
        "Phi" => MachineOpcode::Phi,
        "Opaque" => MachineOpcode::Opaque,
        _ => return None,
    })
}
