//! Port of `Khymics.Decompiler/Analysis/Origins/OriginTrace.cs`.
//!
//! 只读对照：`IL2CPP_TRACE_ORIGINS=1` 时降层入口记下每个方法的来源事实。
//! NOTE(port): C# 的 `ConcurrentDictionary` 换 thread_local 表（`OriginFacts`
//! 不是 `Sync`）；`lookup as IRuntimeStructureFacts` 的下行转换在 Rust 没有
//! 对应物，给 `None`。`Remember` 额外收一个 `lookup` 是为了补 C# 里
//! `Resolvers.Abi is IInstanceFieldLookup` 的下行转型
//! （Rust 的 `dyn AbiLayoutClassifier` 没有下行转型）。

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{MachineOpcode, SsaMethod};
use khymics_core::model::MethodKey;

use super::frame_contents::{FrameCallbacks, FrameContents, FrameDefinitionKind};
use super::origin_analysis::{AddressKind, MemorySite, OriginFacts};
use super::origin_types::OriginTypes;
use crate::semantics::{IInstanceFieldLookup, SemanticMethodModel, SemanticResolverSet};

struct TracedMethod {
    facts: OriginFacts,
    by_address: IndexMap<u64, Vec<MemorySite>>,
    model: SemanticMethodModel,
    resolvers: Arc<SemanticResolverSet>,
    lookup: Option<Arc<dyn IInstanceFieldLookup>>,
}

thread_local! {
    static METHODS: RefCell<HashMap<MethodKey, Rc<TracedMethod>>> = RefCell::new(HashMap::new());
    static OWNERS: RefCell<HashMap<u64, MethodKey>> = RefCell::new(HashMap::new());
}

fn traced_method(key: &MethodKey) -> Option<Rc<TracedMethod>> {
    METHODS.with(|methods| methods.borrow().get(key).cloned())
}

pub struct OriginTrace;

impl OriginTrace {
    pub fn enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1"))
    }

    fn frame_trace_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED
            .get_or_init(|| crate::cached_env!("IL2CPP_TRACE_FRAMEMODEL") == Some("1"))
    }

    pub fn remember(
        method: &SsaMethod,
        model: SemanticMethodModel,
        resolvers: Arc<SemanticResolverSet>,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) {
        if !Self::enabled() {
            return;
        }
        let facts = OriginFacts::run(method);
        let mut by_address: IndexMap<u64, Vec<MemorySite>> = IndexMap::new();
        for site in facts.sites() {
            for address in Self::addresses(&site.operation.evidence) {
                by_address.entry(address).or_default().push(site.clone());
            }
        }
        let key = method.method.clone();
        let entry = Rc::new(TracedMethod {
            facts,
            by_address,
            model,
            resolvers,
            lookup,
        });
        let addresses: Vec<u64> = entry.by_address.keys().copied().collect();
        METHODS.with(|methods| methods.borrow_mut().insert(key.clone(), entry));
        OWNERS.with(|owners| {
            let mut owners = owners.borrow_mut();
            for address in addresses {
                owners.insert(address, key.clone());
            }
        });
    }

    pub fn forget(method: &MethodKey) {
        METHODS.with(|methods| methods.borrow_mut().remove(method));
    }

    fn build_types(
        entry: &TracedMethod,
        lookup: &Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> Option<OriginTypes> {
        let lookup = lookup.clone()?;
        Some(OriginTypes::new(
            entry.facts.clone_for_frame(),
            entry.model.clone(),
            lookup,
            entry.resolvers.calls.clone(),
            entry.resolvers.metadata_usages.clone(),
            None, // NOTE(port): `lookup as IRuntimeStructureFacts` 没有下行转型
            entry.resolvers.abi.clone(),
            entry.resolvers.entry_uses.clone(),
            None,
            None,
            None,
            None,
            entry.resolvers.entry_stack_arguments.clone(),
            None,
            None,
        ))
    }

    /// 发射点的对照：产物里一处残留来自地址 `address` 的指令，按来源它访问的是什么。
    pub fn describe_at(address: u64, store: bool) -> Option<String> {
        if !Self::enabled() {
            return None;
        }
        let owner = OWNERS.with(|owners| owners.borrow().get(&address).cloned())?;
        let entry = traced_method(&owner)?;
        let mut sites: Vec<MemorySite> = entry
            .by_address
            .get(&address)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|site| site.is_store == store)
            .collect();
        if sites.is_empty() {
            sites = entry.by_address.get(&address).cloned().unwrap_or_default();
        }
        if sites.is_empty() {
            return None;
        }
        let types = Self::build_types(&entry, &entry.lookup);
        Some(
            sites
                .iter()
                .map(|site| Self::verdict(&entry.facts, types.as_ref(), site))
                .collect::<Vec<_>>()
                .join(" ; "),
        )
    }

    fn verdict(facts: &OriginFacts, types: Option<&OriginTypes>, site: &MemorySite) -> String {
        let address = facts.classify(&site.address);
        let kind = if matches!(address.kind, AddressKind::Rooted | AddressKind::Indexed) {
            format!("{}:{:?}", address.kind, address.base.kind)
        } else {
            format!("{}", address.kind)
        };
        let verdict = match types {
            None => "untyped".to_string(),
            Some(types) => types.resolve(site).to_string(),
        };
        format!(
            "{}\t{}\t{}{}",
            kind,
            verdict,
            facts.describe_default(&site.address),
            Self::reaching(facts, types, site, &address)
        )
    }

    /// 帧上的读：帧模型说这段字节是谁写的——只读对照，逐路列出到达定义。
    /// NOTE(port): C# 的弱表缓存换成现算（只读对照，量级无关）。
    fn reaching(
        facts: &OriginFacts,
        types: Option<&OriginTypes>,
        site: &MemorySite,
        address: &super::origin_analysis::AddressClass,
    ) -> String {
        if site.is_store
            || address.kind != AddressKind::Frame
            || site.size <= 0
            || site.values.is_empty()
        {
            return String::new();
        }
        let contents = match types {
            Some(types) => types.frame(),
            None => std::rc::Rc::new(FrameContents::run(facts, FrameCallbacks::none())),
        };
        if !contents.is_usable {
            return " ⇐ 帧模型不成立".to_string();
        }
        let lane = site.size / site.values.len() as i32;
        let mut parts: Vec<String> = Vec::new();
        for index in 0..site.values.len() {
            let start = address.offset + index as i64 * lane as i64;
            let reaching = contents.reaching_at(&site.operation, start, start + lane as i64);
            if reaching.is_empty() {
                parts.push("?".to_string());
            } else {
                parts.push(
                    reaching
                        .iter()
                        .map(|definition| match definition.kind {
                            FrameDefinitionKind::Store => format!(
                                "写@0x{:X}",
                                definition
                                    .operation
                                    .as_ref()
                                    .and_then(|operation| OriginFacts::call_address(operation))
                                    .unwrap_or(0)
                            ),
                            FrameDefinitionKind::CallResult => format!(
                                "调用结果@0x{:X}",
                                definition
                                    .operation
                                    .as_ref()
                                    .and_then(|operation| OriginFacts::call_address(operation))
                                    .unwrap_or(0)
                            ),
                            FrameDefinitionKind::Clobbered => format!(
                                "可能被改@0x{:X}",
                                definition
                                    .operation
                                    .as_ref()
                                    .and_then(|operation| OriginFacts::call_address(operation))
                                    .unwrap_or(0)
                            ),
                            FrameDefinitionKind::Copied => format!(
                                "搬来@0x{:X}",
                                definition
                                    .operation
                                    .as_ref()
                                    .and_then(|operation| OriginFacts::call_address(operation))
                                    .unwrap_or(0)
                            ),
                            FrameDefinitionKind::Filled => format!(
                                "填@0x{:X}",
                                definition
                                    .operation
                                    .as_ref()
                                    .and_then(|operation| OriginFacts::call_address(operation))
                                    .unwrap_or(0)
                            ),
                            _ => "入口内容".to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join("|"),
                );
            }
        }
        format!(" ⇐ {}", parts.join(" , "))
    }

    /// `IL2CPP_TRACE_FRAMEMODEL=1`：帧模型对这个方法的全部结论。只读对照用。
    pub fn dump_frame(facts: &OriginFacts, types: Option<&OriginTypes>) {
        if !Self::frame_trace_enabled() {
            return;
        }
        let contents = match types {
            Some(types) => types.frame(),
            None => std::rc::Rc::new(FrameContents::run(facts, FrameCallbacks::none())),
        };
        eprintln!(
            "[frame-model] {} usable={} definitions={}",
            facts.method().method,
            contents.is_usable,
            contents.definitions().len()
        );
        if !contents.is_usable {
            return;
        }

        fn where_of(operation: Option<&SsaOperation>) -> String {
            match operation {
                None => "入口".to_string(),
                Some(operation) => {
                    format!("0x{:X}", OriginFacts::call_address(operation).unwrap_or(0))
                }
            }
        }

        let mut sp_values: Vec<_> = facts
            .method()
            .values
            .values()
            .filter(|value| value.variable.as_ref() == "sp")
            .collect();
        sp_values.sort_by_key(|value| value.id.0);
        for value in sp_values {
            let definition = facts
                .definition_of(value.id)
                .map(|(operation, _)| operation);
            let origin = match definition {
                Some(operation) => format!("{:?}@{}", operation.opcode, where_of(Some(operation))),
                None => "入口".to_string(),
            };
            eprintln!(
                "[frame-model-sp] {} v{} w{} = {} ← {}",
                value.id,
                value.version,
                value.width,
                facts.describe_default(&facts.form_of(value.id)),
                origin
            );
        }

        for site in facts.sites() {
            if site.is_store {
                continue;
            }
            let Some(lanes) = contents.access_of(&site.operation) else {
                continue;
            };
            let mut parts: Vec<String> = Vec::new();
            for (start, end) in &lanes {
                let reaching = contents.reaching_at(&site.operation, *start, *end);
                if reaching.is_empty() {
                    parts.push("?".to_string());
                } else {
                    parts.push(
                        reaching
                            .iter()
                            .map(|definition| match definition.kind {
                                FrameDefinitionKind::Store => {
                                    let stored = definition
                                        .value
                                        .map(|value| facts.describe_default(&facts.form_of(value)))
                                        .unwrap_or_else(|| "?".to_string());
                                    format!(
                                        "写@{}={}",
                                        where_of(definition.operation.as_ref()),
                                        stored
                                    )
                                }
                                FrameDefinitionKind::CallResult => {
                                    format!("调用结果@{}", where_of(definition.operation.as_ref()))
                                }
                                FrameDefinitionKind::Copied => {
                                    let from = contents
                                        .copy_source_of(definition)
                                        .map(|from| format!("←帧{}", signed(from)))
                                        .unwrap_or_default();
                                    format!(
                                        "搬来@{}{}",
                                        where_of(definition.operation.as_ref()),
                                        from
                                    )
                                }
                                FrameDefinitionKind::Filled => format!(
                                    "填@{}={}",
                                    where_of(definition.operation.as_ref()),
                                    contents
                                        .fill_byte_of(definition)
                                        .map(|byte| byte.to_string())
                                        .unwrap_or_else(|| "?".to_string())
                                ),
                                _ => "入口内容".to_string(),
                            })
                            .collect::<Vec<_>>()
                            .join("|"),
                    );
                }
            }
            eprintln!(
                "[frame-model-read] {} [{}]:{}{}{} ⇐ {}",
                where_of(Some(&site.operation)),
                facts.describe_default(&site.address),
                site.size,
                if contents.is_through_pointer(&site.operation) {
                    format!(" 经指针=帧{}", signed(lanes[0].0))
                } else {
                    String::new()
                },
                if contents.is_retained_before(&site.operation) {
                    " 已流出"
                } else {
                    ""
                },
                parts.join(" , ")
            );
        }

        for site in facts.sites() {
            if site.is_store
                && contents.is_through_pointer(&site.operation)
                && let Some(lanes) = contents.access_of(&site.operation)
                && !lanes.is_empty()
            {
                eprintln!(
                    "[frame-model-write] {} [{}]:{} 经指针=帧{}",
                    where_of(Some(&site.operation)),
                    facts.describe_default(&site.address),
                    site.size,
                    signed(lanes[0].0)
                );
            }
        }

        for operation in facts
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if matches!(
                operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall | MachineOpcode::Store
            ) && let Some(explained) = contents.explain(operation)
            {
                eprintln!(
                    "[frame-model-effect] {:?}@{}{} {}",
                    operation.opcode,
                    where_of(Some(operation)),
                    if contents.is_retained_before(operation) {
                        " 已流出"
                    } else {
                        ""
                    },
                    explained
                );
            }
        }
    }

    /// 这条残留对应的访存点按来源是什么。
    pub fn describe(
        method: &MethodKey,
        evidence: &EvidenceSet,
        store: bool,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> Option<String> {
        if !Self::enabled() {
            return None;
        }
        let entry = traced_method(method)?;
        let mut sites: Vec<MemorySite> = Vec::new();
        for address in Self::addresses(evidence) {
            for site in entry.by_address.get(&address).into_iter().flatten() {
                if site.is_store == store
                    && !sites.iter().any(|known: &MemorySite| {
                        known.block == site.block
                            && known.operation.address == site.operation.address
                            && known.operation.source_operation == site.operation.source_operation
                    })
                {
                    sites.push(site.clone());
                }
            }
        }
        if sites.is_empty() {
            return None;
        }
        let types = Self::build_types(&entry, &lookup);
        Some(
            sites
                .iter()
                .map(|site| {
                    let address = entry.facts.classify(&site.address);
                    let kind = if matches!(address.kind, AddressKind::Rooted | AddressKind::Indexed)
                    {
                        format!("{}:{:?}", address.kind, address.base.kind)
                    } else {
                        format!("{}", address.kind)
                    };
                    let verdict = match &types {
                        None => "untyped".to_string(),
                        Some(types) => types.resolve(site).to_string(),
                    };
                    format!(
                        "{}\t{}\t{}",
                        kind,
                        verdict,
                        entry.facts.describe_default(&site.address)
                    )
                })
                .collect::<Vec<_>>()
                .join(" ; "),
        )
    }

    fn addresses(evidence: &EvidenceSet) -> Vec<u64> {
        let mut result: Vec<u64> = Vec::new();
        for item in evidence.items() {
            if item.source_kind == EvidenceSourceKind::Instruction
                && let Some(address) = item.address_start
                && !result.contains(&address)
            {
                result.push(address);
            }
        }
        result
    }
}

fn signed(value: i64) -> String {
    if value >= 0 {
        format!("+{}", value)
    } else {
        format!("{}", value)
    }
}

use khymics_core::ir::SsaOperation;
