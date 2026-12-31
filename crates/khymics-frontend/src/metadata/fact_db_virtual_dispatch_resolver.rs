//! Port of `Khymics.Decompiler/Metadata/FactDbVirtualDispatchResolver.cs`.
//!
//! 用 [`FactDb`] 把「接口全名 + interface slot」解析成方法事实。
//!
//! IL2CPP 的接口方法 slot 就是方法在该接口 `methods` 表里的声明顺序（0,1,2…），
//! 与 dump.cs 的 `Slot:` 注释一致；因此定位方式是「接口类型的方法范围起点 + slot」。
//! 全名可能在多个程序集里撞名，撞名就诚实放弃（返回 None），绝不猜一个。
//!
//! NOTE(port): crate-direction seam（passes-side trait adapter 是 Pipeline-wave 接线）。
//! C# 本类同时实现 `IVirtualDispatchResolver` / `INamedMethodResolver`，两 trait 都住在
//! `khymics-passes/src/semantics/semantic_resolvers.rs`（:585 / :689），而 passes 依赖
//! frontend，frontend 无法 impl passes 的 trait、也无法引用 passes 的 `DispatchMethodInfo` /
//! `InterfaceDispatchFacts` / `DelegateInvokeFacts` / `PrintedGenericTypeKeys`。故本文件：
//! - 本地镜像 `DispatchMethodInfo` / `InterfaceDispatchFacts` / `DelegateInvokeFacts`
//!   （字段名、类型与 passes 版逐字一致；适配器做字段对字段的平移即可，是薄转发）；
//! - 公有方法名/签名与 trait 对齐（`resolve_interface_method` /
//!   `resolve_interface_method_typed` / `resolve_interface_method_ctx` /
//!   `resolve_interface_method_assembly` / `resolve_virtual_method` /
//!   `resolve_virtual_method_along_chain` / `resolve_virtual_method_on_own_chain` /
//!   `type_declares_instance_method` / `is_virtual_instance_method` / `dispatch_layout` /
//!   `delegate_layout` / `resolve_named_methods` / `resolve_simple` / `method_at`），
//!   adapter 的每个 trait 方法只转发到同名 inherent 方法并平移返回类型；
//! - C# 构造参数 `IInstanceFieldLookup? instanceFields` 在此收成
//!   `constraint_class_of: Option<ConstraintClassOfFn>` 闭包（adapter 用
//!   `Arc::new(move |k| lookup.constraint_class_of(k))` 从 `Arc<dyn IInstanceFieldLookup>`
//!   拆出，`lookup` 为 `Arc<dyn IInstanceFieldLookup>` 克隆捕获）；trait 的
//!   `instance_fields()` 由 adapter 自己持有原 lookup 返回，不经本类；
//! - C# `Func<int, TypeConstraint>` / 闭合实例化版本收成
//!   [`TypeFromIndexFn`] / [`InstantiatedTypeFromIndexFn`]，由 Pipeline-wave 从
//!   FactDbSemanticAdapters 的 TypeModel 机器拆出注入；
//! - `PrintedGenericTypeKeys.Normalize`（passes）在本文件内做私有本地镜像
//!   （`normalize_printed_generic_type_key`），待其 canonical 落进 frontend/core 后替换；
//!   `RgctxBinder.DecodedConstrainedMethod` 已落盘于同目录 `rgctx_binder.rs`，
//!   本文件的 `decoded_constrained_method` 直接转发到它。
//! - 三个 usage 名解析静态量是自由函数（见 [`try_parse_usage_name`] 等），签名与
//!   passes 镜像逐字一致（`allocation_ctor_folding.rs:3610` 的
//!   `try_parse_type_usage_name` / `type_key_from_full_name`、`array_empty_folding.rs:1196` 的
//!   `try_parse_usage_name`），lead 可直接把镜像改成转发到本模块。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::TypeConstraint;
use khymics_core::model::{MethodKey, TypeKey};

use super::fact_db::FactDb;
use super::fact_models::{MethodDefinition, TypeDefinition, TypeModel};
use super::metadata_usage::MetadataUsageKind;

/// 被虚/接口分发折叠还原出的目标方法。
///
/// NOTE(port): `khymics-passes` 的 `DispatchMethodInfo`（semantic_resolvers.rs:555）的
/// frontend 本地镜像，字段逐字一致；passes adapter 平移时直接字段对字段搬运。
#[derive(Clone, Debug)]
pub struct DispatchMethodInfo {
    pub method: MethodKey,
    pub name: Arc<str>,
    pub parameter_count: i32,
    pub returns_void: bool,
    pub parameter_types: Arc<[TypeConstraint]>,
    pub is_static: Option<bool>,
    pub return_type: Option<TypeConstraint>,
}

impl DispatchMethodInfo {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: MethodKey,
        name: impl Into<Arc<str>>,
        parameter_count: i32,
        returns_void: bool,
        parameter_types: impl Into<Arc<[TypeConstraint]>>,
        is_static: Option<bool>,
        return_type: Option<TypeConstraint>,
    ) -> Self {
        Self {
            method,
            name: name.into(),
            parameter_count,
            returns_void,
            parameter_types: parameter_types.into(),
            is_static,
            return_type,
        }
    }
}

/// 接口派发要用的运行时布局事实（来自画像 compiled_layouts）。
/// NOTE(port): passes `InterfaceDispatchFacts`（semantic_resolvers.rs:567）的本地镜像。
#[derive(Clone, Copy, Debug)]
pub struct InterfaceDispatchFacts {
    pub interface_offsets_count: i64,
    pub interface_offsets: i64,
    pub vtable: i64,
    pub interface_offset_pair_size: i64,
}

/// 委托 `Invoke` 内联调用要用的运行时布局事实。
/// NOTE(port): passes `DelegateInvokeFacts`（semantic_resolvers.rs:576）的本地镜像。
#[derive(Clone, Copy, Debug)]
pub struct DelegateInvokeFacts {
    pub invoke_impl: i64,
    pub method: i64,
    pub invoke_impl_this: Option<i64>,
    pub method_ptr: Option<i64>,
    pub target: Option<i64>,
}

/// C# `Func<int, TypeConstraint>` `_typeFromIndex`。
pub type TypeFromIndexFn = Arc<dyn Fn(i32) -> TypeConstraint + Send + Sync>;

/// C# `Func<int, ImmutableArray<int>, ImmutableArray<int>, TypeConstraint>`
/// `_instantiatedTypeFromIndex`（第二个数组是类实参，第三个调用点恒传空）。
pub type InstantiatedTypeFromIndexFn =
    Arc<dyn Fn(i32, &[i32], &[i32]) -> TypeConstraint + Send + Sync>;

/// C# `IInstanceFieldLookup.ConstraintClassOf` 的闭包面（见模块头 NOTE(port)）。
pub type ConstraintClassOfFn = Arc<dyn Fn(&TypeKey) -> Option<TypeKey> + Send + Sync>;

/// C# 构造的可选参数（按 C# 构造形参顺序排列）。
#[derive(Clone, Default)]
pub struct FactDbVirtualDispatchResolverOptions {
    pub dispatch_layout: Option<InterfaceDispatchFacts>,
    pub type_from_index: Option<TypeFromIndexFn>,
    pub delegate_layout: Option<DelegateInvokeFacts>,
    pub constraint_class_of: Option<ConstraintClassOfFn>,
    pub instantiated_type_from_index: Option<InstantiatedTypeFromIndexFn>,
}

fn empty_evidence() -> EvidenceSet {
    EvidenceSet::new(Vec::<EvidenceRef>::new())
}

/// `FactDbVirtualDispatchResolver`。
///
/// NOTE(port): C# `sealed class ... : IVirtualDispatchResolver, INamedMethodResolver`；
/// trait impl 在 passes 侧（见模块头）。本结构体只提供 inherent 方法面。
pub struct FactDbVirtualDispatchResolver {
    facts: Arc<FactDb>,
    types_by_full_name: IndexMap<String, Vec<TypeDefinition>>,
    types_by_name: IndexMap<String, Vec<TypeDefinition>>,
    // C# `_methodsBySlot`：构造时按 (非静态的) Slot 建索引，但类内从未读它（1:1 保留）。
    #[allow(dead_code)]
    methods_by_slot: IndexMap<i32, Vec<MethodDefinition>>,
    dispatch_layout: Option<InterfaceDispatchFacts>,
    delegate_layout: Option<DelegateInvokeFacts>,
    constraint_class_of_fn: Option<ConstraintClassOfFn>,
    type_from_index: Option<TypeFromIndexFn>,
    instantiated_type_from_index: Option<InstantiatedTypeFromIndexFn>,
    methods_by_address: OnceLock<HashMap<u64, DispatchMethodInfo>>,
    system_object: OnceLock<Option<TypeDefinition>>,
    type_model_indexes: OnceLock<(HashMap<i32, i32>, HashMap<u8, i32>)>,
}

impl FactDbVirtualDispatchResolver {
    pub fn new(facts: Arc<FactDb>) -> Self {
        Self::with_options(facts, FactDbVirtualDispatchResolverOptions::default())
    }

    pub fn with_options(facts: Arc<FactDb>, options: FactDbVirtualDispatchResolverOptions) -> Self {
        let mut types_by_full_name: IndexMap<String, Vec<TypeDefinition>> = IndexMap::new();
        let mut types_by_name: IndexMap<String, Vec<TypeDefinition>> = IndexMap::new();
        for fact in facts.types().values() {
            let ty = &fact.value;
            types_by_full_name
                .entry(nested_name_for(&facts, ty))
                .or_default()
                .push(ty.clone());
            types_by_name
                .entry(ty.name.clone())
                .or_default()
                .push(ty.clone());
        }
        let mut methods_by_slot: IndexMap<i32, Vec<MethodDefinition>> = IndexMap::new();
        for fact in facts.methods().values() {
            let method = &fact.value;
            if let Some(slot) = method.slot {
                if method.is_static != Some(true) {
                    methods_by_slot
                        .entry(i32::from(slot))
                        .or_default()
                        .push(method.clone());
                }
            }
        }
        Self {
            facts,
            types_by_full_name,
            types_by_name,
            methods_by_slot,
            dispatch_layout: options.dispatch_layout,
            delegate_layout: options.delegate_layout,
            constraint_class_of_fn: options.constraint_class_of,
            type_from_index: options.type_from_index,
            instantiated_type_from_index: options.instantiated_type_from_index,
            methods_by_address: OnceLock::new(),
            system_object: OnceLock::new(),
            type_model_indexes: OnceLock::new(),
        }
    }

    pub fn facts(&self) -> &FactDb {
        &self.facts
    }

    /// 接口派发快路径所需的运行时布局事实；缺了它快路径折叠不做。
    pub fn dispatch_layout(&self) -> Option<InterfaceDispatchFacts> {
        self.dispatch_layout
    }

    /// 委托 Invoke 内联所需的运行时布局事实；缺了它委托折叠不做。
    pub fn delegate_layout(&self) -> Option<DelegateInvokeFacts> {
        self.delegate_layout
    }

    /// NOTE(port): C# `InstanceFields` 属性的 frontend 面（只剩闭包，见模块头）。
    pub fn constraint_class_of_lookup(&self) -> Option<&ConstraintClassOfFn> {
        self.constraint_class_of_fn.as_ref()
    }

    /// 类型形参的类约束（C# `InstanceFields?.ConstraintClassOf(receiverType)`）。
    pub fn constraint_class_of(&self, parameter: &TypeKey) -> Option<TypeKey> {
        self.constraint_class_of_fn
            .as_ref()
            .and_then(|lookup| lookup(parameter))
    }

    pub fn resolve_interface_method(
        &self,
        interface_full_name: &str,
        slot: i32,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_interface_method_assembly(interface_full_name, slot, None, None)
    }

    /// 接口 `interface_type` 自己的第 `slot` 个方法。
    pub fn resolve_interface_method_typed(
        &self,
        interface_type: &TypeKey,
        slot: i32,
    ) -> Option<DispatchMethodInfo> {
        if slot < 0 {
            return None;
        }

        let candidates = self.types_for(interface_type);
        if candidates.is_empty()
            || candidates
                .iter()
                .any(|ty| ty.is_interface_flag != Some(true))
        {
            return None;
        }

        let interface_args = self.resolve_type_argument_indices(interface_type);
        if candidates.len() == 1 {
            self.info_at_interface_slot(&candidates[0], slot, &interface_args)
        } else {
            self.agree_interface_slot(&candidates, slot, &interface_args)
        }
    }

    pub fn resolve_interface_method_ctx(
        &self,
        interface_full_name: &str,
        slot: i32,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_interface_method_assembly(
            interface_full_name,
            slot,
            context_declaring_type,
            None,
        )
    }

    pub fn resolve_interface_method_assembly(
        &self,
        interface_full_name: &str,
        slot: i32,
        context_declaring_type: Option<&TypeKey>,
        assembly: Option<&str>,
    ) -> Option<DispatchMethodInfo> {
        if interface_full_name.trim().is_empty() || slot < 0 {
            return None;
        }

        let mut candidates = self.find_interface_types(interface_full_name, context_declaring_type);
        if let Some(assembly) = assembly.filter(|value| !value.trim().is_empty()) {
            let filtered: Vec<TypeDefinition> = candidates
                .iter()
                .filter(|ty| same_assembly_name(Some(&ty.assembly_name), Some(assembly)))
                .cloned()
                .collect();
            // 程序集写法对不上（mscorlib / mscorlib.dll）时不要把候选清成空，
            // 交给后面的同槽共识；过滤后仍有多个也走共识。
            if !filtered.is_empty() {
                candidates = filtered;
            }
        }

        if candidates.is_empty() {
            return None;
        }

        if candidates.len() == 1 {
            return self.info_at_interface_slot(&candidates[0], slot, &[]);
        }

        // 同全名落在多个 image（mscorlib / netstandard 的 IList`1）。
        // 槽上的方法名、形参个数、静态位一致才认，否则不猜。
        self.agree_interface_slot(&candidates, slot, &[])
    }

    /// 按原生入口地址取唯一方法（同址多于一个时返回 None）。
    pub fn method_at(&self, native_address: u64) -> Option<DispatchMethodInfo> {
        self.methods_by_address
            .get_or_init(|| self.build_methods_by_address())
            .get(&native_address)
            .cloned()
    }

    fn build_methods_by_address(&self) -> HashMap<u64, DispatchMethodInfo> {
        let mut grouped: HashMap<u64, Vec<MethodDefinition>> = HashMap::new();
        for fact in self.facts.methods().values() {
            let Some(address) = fact.value.native_address else {
                continue;
            };
            if address == 0 {
                continue;
            }
            grouped.entry(address).or_default().push(fact.value.clone());
        }

        let mut unique: HashMap<u64, DispatchMethodInfo> = HashMap::new();
        for (address, methods) in grouped {
            if methods.len() != 1 {
                continue;
            }
            let Some(declaring) = self.facts.types().get(&methods[0].declaring_type_index) else {
                continue;
            };
            unique.insert(address, self.build_info(&declaring.value, &methods[0], &[]));
        }

        unique
    }

    pub fn resolve_named_methods(&self, metadata_method_name: &str) -> Vec<DispatchMethodInfo> {
        let Some((assembly, full_name, method_name)) = try_parse_usage_name(metadata_method_name)
        else {
            return Vec::new();
        };

        let mut types = self.types_by_full_name_get(&full_name);
        if types.is_empty() {
            // 嵌套类型的命名空间是空的，按名字建的索引里没有 `外层.嵌套` 这把键（usage 写的是 `Cysharp.Threading.Tasks.UniTask.WhenAllPromise`2`）：
            // 按嵌套名找、外层全名对得上的那个。
            types = self.nested_types(&full_name);
        }

        if !assembly.is_empty() {
            types.retain(|ty| same_assembly_name(Some(&ty.assembly_name), Some(&assembly)));
        }

        if types.len() != 1 {
            return Vec::new();
        }

        let type_def = &types[0];
        let mut matches: Vec<DispatchMethodInfo> = Vec::new();
        for slot in 0..type_def.methods.count {
            let method_index = type_def.methods.start + slot;
            let Some(method_fact) = self.facts.methods().get(&method_index) else {
                continue;
            };
            if method_fact.value.name != method_name {
                continue;
            }
            matches.push(self.build_info(type_def, &method_fact.value, &[]));
        }

        // 名字带着方法定义 token（RGCTX 槽里的 MethodSpec 指定的就是这一个）：同名重载里只取它。
        if matches.len() > 1 {
            if let Some(token) = Self::usage_token(metadata_method_name) {
                let exact: Vec<DispatchMethodInfo> = matches
                    .iter()
                    .filter(|m| m.method.token == Some(token))
                    .cloned()
                    .collect();
                if exact.len() == 1 {
                    return exact;
                }
            }
        }

        // 名字带着泛型元数后缀（例如 `::To`3` 或 `::Instantiate`1`）：按元数据泛型参数个数精确过滤，
        // 避免 16 个非泛型重载（如 DOTween.To(DOGetter<Color2>, ...)）与泛型重载（DOTween.To<T1, T2, TPlugOptions>）互相抢位。
        if matches.len() > 1 {
            if let Some(generic_arity) = Self::usage_generic_arity(metadata_method_name) {
                let by_arity: Vec<DispatchMethodInfo> = matches
                    .iter()
                    .filter(|m| m.method.generic_arity == generic_arity)
                    .cloned()
                    .collect();
                if !by_arity.is_empty() {
                    return by_arity;
                }
            }
        }

        matches
    }

    /// 全名 `外层全名.嵌套名`（可以嵌好几层）的嵌套类型：嵌套名相同、声明类型一路对得上外层的全名。
    fn nested_types(&self, full_name: &str) -> Vec<TypeDefinition> {
        let Some(dot) = full_name.rfind('.') else {
            return Vec::new();
        };
        if dot == 0 {
            return Vec::new();
        }

        let outer = &full_name[..dot];
        let inner = &full_name[dot + 1..];
        let Some(candidates) = self.types_by_name.get(inner) else {
            return Vec::new();
        };
        candidates
            .iter()
            .filter(|ty| {
                let Some(declaring) = ty.declaring_type_index else {
                    return false;
                };
                let Some(parent) = self.facts.types().get(&declaring) else {
                    return false;
                };
                Self::full_name(&parent.value) == outer
                    || (parent.value.declaring_type_index.is_some()
                        && self.nested_name(&parent.value) == outer)
            })
            .cloned()
            .collect()
    }

    /// 嵌套类型连同外层的全名（`Ns.Outer.Inner`）。用显式栈+环检测防止畸形嵌套元数据时栈溢出。
    fn nested_name(&self, ty: &TypeDefinition) -> String {
        nested_name_for(&self.facts, ty)
    }

    pub fn resolve_simple(&self, type_name: &str, method_name: &str) -> Vec<DispatchMethodInfo> {
        if type_name.trim().is_empty() || method_name.trim().is_empty() {
            return Vec::new();
        }

        let mut found: Vec<DispatchMethodInfo> = Vec::new();
        if let Some(candidates) = self.types_by_name.get(type_name) {
            for type_def in candidates {
                for slot in 0..type_def.methods.count {
                    let method_index = type_def.methods.start + slot;
                    let Some(method_fact) = self.facts.methods().get(&method_index) else {
                        continue;
                    };
                    if method_fact.value.name != method_name {
                        continue;
                    }
                    found.push(self.build_info(type_def, &method_fact.value, &[]));
                }
            }
        }

        found
    }

    /// 接收者静态类型的基类链上这个槽是哪个方法。链上没有这个槽就不解——以前到派生类里找「唯一同槽同名」的实现
    /// （接收者类型定宽了时的猜测，11-19 删掉）。
    pub fn resolve_virtual_method(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        if vtable_slot < 0 || vtable_slot >= u16::MAX as i32 {
            return None;
        }

        let mut receiver_type = receiver_type.clone();
        // 类型形参 T 上的虚调用：共享实现按 T 的类约束的 vtable 编（callvirt 写的就是约束类上的方法）。
        if let Some(constraint) = self.constraint_class_of(&receiver_type) {
            receiver_type = constraint;
        }

        // 普通 object、以及丢掉命名空间的 Object：Object 自己的槽（Equals / Finalize / GetHashCode / ToString）在任何
        // vtable 前缀上都成立，再往后的槽不认。2020–6000 的 vtable 前缀都是这样。
        if Self::is_bare_object(&receiver_type) {
            return self.resolve_along_base_chain(
                self.system_object_root().cloned(),
                vtable_slot,
                &[],
            );
        }

        let roots = self.types_for(&receiver_type);
        if roots.is_empty() {
            return None;
        }

        // 接口类型的接收者（含 mscorlib + netstandard 同时声明的双重接口如 IList<T> / IEnumerable<T> / IDisposable）：
        // 接口方法走 interfaceOffsets，直接按 vtable 槽调的只能是 System.Object 的虚方法（`list.ToString()` 槽 3）。
        // 只要所有候选根均为接口，一律走 SystemObjectRoot，绝不按接口方法表把 slot 3 错解成 IList<T>.Insert。
        if roots
            .iter()
            .all(|root| root.is_interface_flag == Some(true))
        {
            return self.resolve_along_base_chain(
                self.system_object_root().cloned(),
                vtable_slot,
                &[],
            );
        }

        let receiver_args = self.resolve_type_argument_indices(&receiver_type);
        if roots.len() == 1 {
            return self.resolve_along_base_chain(
                Some(roots[0].clone()),
                vtable_slot,
                &receiver_args,
            );
        }

        // mscorlib 和 netstandard 各有一份 System.Type。槽上的方法名和形参个数
        // 一致才认，避免两份类型定义把虚调用留成 call.indirect。
        let mut agreed: Option<DispatchMethodInfo> = None;
        for root in &roots {
            let Some(info) =
                self.resolve_along_base_chain(Some(root.clone()), vtable_slot, &receiver_args)
            else {
                continue;
            };

            if let Some(agreed_info) = &agreed {
                if agreed_info.name != info.name
                    || agreed_info.parameter_count != info.parameter_count
                {
                    return None;
                }
            } else {
                agreed = Some(info);
            }
        }

        agreed
    }

    pub fn resolve_virtual_method_along_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        self.resolve_virtual_method(receiver_type, vtable_slot)
    }

    pub fn resolve_virtual_method_on_own_chain(
        &self,
        receiver_type: &TypeKey,
        vtable_slot: i32,
    ) -> Option<DispatchMethodInfo> {
        if vtable_slot < 0 || vtable_slot >= u16::MAX as i32 {
            return None;
        }

        let mut receiver_type = receiver_type.clone();
        if let Some(constraint) = self.constraint_class_of(&receiver_type) {
            receiver_type = constraint;
        }

        let roots = self.types_for(&receiver_type);
        if roots.len() == 1 {
            let args = self.resolve_type_argument_indices(&receiver_type);
            self.resolve_along_base_chain(Some(roots[0].clone()), vtable_slot, &args)
        } else {
            None
        }
    }

    fn system_object_root(&self) -> Option<&TypeDefinition> {
        self.system_object
            .get_or_init(|| {
                let matches = self.types_by_full_name_get("System.Object");
                if matches.len() == 1 {
                    return matches.into_iter().next();
                }
                matches
                    .iter()
                    .find(|ty| {
                        ty.assembly_name.eq_ignore_ascii_case("mscorlib.dll")
                            || ty
                                .assembly_name
                                .eq_ignore_ascii_case("System.Private.CoreLib.dll")
                    })
                    .cloned()
                    .or_else(|| matches.iter().find(|ty| ty.methods.count > 0).cloned())
            })
            .as_ref()
    }

    /// 从 `root` 起解析 `vtable_slot`：
    /// 优先查 `root` 自己的 `vtableMethods[vtable_slot]`（精确处理 C# 9 协变返回覆写：
    /// 派生覆写有新 Slot 但 vtable 槽位表里已覆写基类槽号），再沿基类链从近到远查 `MethodDefinition.Slot` 与基类 vtable 表。
    /// 全程携带并传播 `initial_class_arguments`，保证闭合泛型（如 `VolumeParameter<Color>.set_value`）的 HFA ABI 准确。
    fn resolve_along_base_chain(
        &self,
        root: Option<TypeDefinition>,
        vtable_slot: i32,
        initial_class_arguments: &[i32],
    ) -> Option<DispatchMethodInfo> {
        let root = root?;
        let start_args: Vec<i32> = initial_class_arguments.to_vec();

        // 先查 root 自身的 vtableMethods[vtableSlot]（C# 9 协变返回覆写 / 显式实现时，Derived.VTableMethods[baseSlot] 指向 Derived.Override，
        // 若先按 MethodDefinition.Slot 沿基类链找，会被 Base.Method 的旧 Slot 遮蔽）。
        if let Some(own_vtable) =
            self.try_resolve_from_vtable_table(&root, vtable_slot, &start_args, true)
        {
            return Some(own_vtable);
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut class_arguments: Vec<i32> = start_args.clone();
        let mut current: Option<TypeDefinition> = Some(root.clone());
        while let Some(ty) = current {
            if !seen.insert(ty.index) {
                break;
            }
            let mut found: Option<DispatchMethodInfo> = None;
            for offset in 0..ty.methods.count {
                let method_index = ty.methods.start + offset;
                let Some(method_fact) = self.facts.methods().get(&method_index) else {
                    continue;
                };
                if method_fact.value.is_static == Some(true)
                    || method_fact.value.slot.map(i32::from) != Some(vtable_slot)
                {
                    continue;
                }

                if found.is_some() {
                    return None;
                }

                found = Some(self.build_info(&ty, &method_fact.value, &class_arguments));
            }

            if found.is_some() {
                return found;
            }

            let (next, parent_args) = self.next_base_type(&ty, &class_arguments);
            class_arguments = parent_args;
            current = next;
        }

        // 基类链上未按 MethodDefinition.Slot 直接命中时，再沿基类链解码 vtableMethods 表。
        self.try_resolve_from_vtable_table(&root, vtable_slot, &start_args, false)
    }

    fn try_resolve_from_vtable_table(
        &self,
        root: &TypeDefinition,
        vtable_slot: i32,
        initial_class_arguments: &[i32],
        own_only: bool,
    ) -> Option<DispatchMethodInfo> {
        let tokens = self.facts.vtable_method_tokens();
        if tokens.is_empty() {
            return None;
        }

        let start_args: Vec<i32> = initial_class_arguments.to_vec();
        // 预先构建沿继承链各祖先的实例化类实参映射，使 VTable 槽指向祖先类方法时仍能保留闭合泛型实参。
        let mut args_by_type: HashMap<i32, Vec<i32>> = HashMap::new();
        {
            let mut chain_seen: HashSet<i32> = HashSet::new();
            let mut cur_args: Vec<i32> = start_args.clone();
            let mut cur: Option<TypeDefinition> = Some(root.clone());
            while let Some(current) = cur {
                if !chain_seen.insert(current.index) {
                    break;
                }
                args_by_type.insert(current.index, cur_args.clone());
                let (next, parent_args) = self.next_base_type(&current, &cur_args);
                cur_args = parent_args;
                cur = next;
            }
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut class_arguments: Vec<i32> = start_args.clone();
        let mut current: Option<TypeDefinition> = Some(root.clone());
        while let Some(ty) = current {
            if !seen.insert(ty.index) {
                break;
            }
            if vtable_slot >= 0
                && vtable_slot < ty.vtable_methods.count
                && ty.vtable_methods.start >= 0
            {
                let position = i64::from(ty.vtable_methods.start) + i64::from(vtable_slot);
                if position >= 0 && position < tokens.len() as i64 {
                    let encoded = tokens[position as usize];
                    if encoded != 0 && encoded != u32::MAX {
                        if let Some((usage, index)) = decoded_constrained_method(
                            encoded as i32,
                            self.facts.metadata_version(),
                        ) {
                            if usage == MetadataUsageKind::Method {
                                if let Some(method_fact) = self.facts.methods().get(&index) {
                                    if let Some(declaring_fact) = self
                                        .facts
                                        .types()
                                        .get(&method_fact.value.declaring_type_index)
                                    {
                                        let args =
                                            match args_by_type.get(&declaring_fact.value.index) {
                                                Some(inherited_args) => inherited_args.clone(),
                                                None => {
                                                    if declaring_fact.value.index == ty.index {
                                                        class_arguments.clone()
                                                    } else {
                                                        Vec::new()
                                                    }
                                                }
                                            };
                                        return Some(self.build_info(
                                            &declaring_fact.value,
                                            &method_fact.value,
                                            &args,
                                        ));
                                    }
                                }
                            }

                            if usage == MetadataUsageKind::GenericMethod {
                                if let Some(spec_fact) = self.facts.method_specs().get(&index) {
                                    if let Some(spec_method_fact) = self
                                        .facts
                                        .methods()
                                        .get(&spec_fact.value.method_definition_index)
                                    {
                                        if let Some(spec_declaring_fact) = self
                                            .facts
                                            .types()
                                            .get(&spec_method_fact.value.declaring_type_index)
                                        {
                                            let spec_class_args = self
                                                .facts
                                                .generic_insts()
                                                .get(&spec_fact.value.class_inst_index)
                                                .map(|fact| fact.value.type_indices.clone())
                                                .unwrap_or_default();
                                            return Some(self.build_info(
                                                &spec_declaring_fact.value,
                                                &spec_method_fact.value,
                                                &spec_class_args,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if own_only {
                break;
            }
            let (next, parent_args) = self.next_base_type(&ty, &class_arguments);
            class_arguments = parent_args;
            current = next;
        }

        None
    }

    fn resolve_type_argument_indices(&self, key: &TypeKey) -> Vec<i32> {
        let normalized = normalize_printed_generic_type_key(key);
        if normalized.arguments().is_empty() {
            return Vec::new();
        }

        let mut builder: Vec<i32> = Vec::with_capacity(normalized.arguments().len());
        for argument in normalized.arguments() {
            let Some(type_index) = self.find_type_model_index_for_key(argument) else {
                return Vec::new();
            };
            builder.push(type_index);
        }

        builder
    }

    fn ensure_type_model_indexes(&self) -> &(HashMap<i32, i32>, HashMap<u8, i32>) {
        self.type_model_indexes.get_or_init(|| {
            let mut by_def: HashMap<i32, i32> = HashMap::new();
            let mut by_prim: HashMap<u8, i32> = HashMap::new();
            for model_fact in self.facts.type_models().values() {
                if !model_fact.can_rewrite() || model_fact.value.by_ref {
                    continue;
                }

                if matches!(model_fact.value.kind, 0x11 | 0x12) {
                    if let Some(def_index) = model_fact.value.type_definition_index {
                        by_def.entry(def_index).or_insert(model_fact.value.index);
                    }
                } else if matches!(model_fact.value.kind, 0x02..=0x0E | 0x18 | 0x19 | 0x1C) {
                    by_prim
                        .entry(model_fact.value.kind)
                        .or_insert(model_fact.value.index);
                }
            }

            (by_def, by_prim)
        })
    }

    fn find_type_model_index_for_key(&self, key: &TypeKey) -> Option<i32> {
        if key.is_constructed() || key.name.ends_with(']') {
            return None;
        }

        let (by_def, by_prim) = self.ensure_type_model_indexes();
        let primitive_kind: Option<u8> = if &*key.namespace == "System" {
            match &*key.name {
                "Boolean" => Some(0x02),
                "Char" => Some(0x03),
                "SByte" => Some(0x04),
                "Byte" => Some(0x05),
                "Int16" => Some(0x06),
                "UInt16" => Some(0x07),
                "Int32" => Some(0x08),
                "UInt32" => Some(0x09),
                "Int64" => Some(0x0A),
                "UInt64" => Some(0x0B),
                "Single" => Some(0x0C),
                "Double" => Some(0x0D),
                "String" => Some(0x0E),
                "IntPtr" => Some(0x18),
                "UIntPtr" => Some(0x19),
                "Object" => Some(0x1C),
                _ => None,
            }
        } else {
            None
        };
        if let Some(pk) = primitive_kind {
            return by_prim.get(&pk).copied();
        }

        let matches = self.types_for(key);
        if matches.len() != 1 {
            return None;
        }

        by_def.get(&matches[0].index).copied()
    }

    /// 2020–6000：`class Foo : Bar<T>` 时 DetectParents 对不上 GENERICINST 的
    /// byval，`TypeDefinition.ParentTypeIndex` 是空的。虚方法槽记在泛型定义上
    /// （`PostProcessingComponent<T>.Init`、`VolumeParameter<Color>.set_value`），要从
    /// `TypeDefinition.ParentTypeSpecIndex`（`parentIndex` → types 表）
    /// 走到 `Il2CppGenericClass` 的定义，并把每一跳的类泛型实参代换并继续沿继承链传播，
    /// 避免在 AAPCS64 下把闭合为值类型/HFA 的形参（如 `Color`）按未代换的 `!0` 误当成通用寄存器实参。
    ///
    /// NOTE(port): C# 的 `out parentArguments` 落成第二个返回值；失败/无命中时为空 Vec。
    fn next_base_type(
        &self,
        ty: &TypeDefinition,
        current_arguments: &[i32],
    ) -> (Option<TypeDefinition>, Vec<i32>) {
        if let Some(parent) = ty.parent_type_index {
            if let Some(typedef) = self.facts.types().get(&parent) {
                return (Some(typedef.value.clone()), Vec::new());
            }
        }

        if let Some((from_spec, parent_args)) =
            self.try_parent_from_type_spec(ty.parent_type_spec_index, current_arguments)
        {
            return (Some(from_spec), parent_args);
        }
        if ty.parent_type_spec_index.is_none() {
            if let Some(legacy_spec) = ty.parent_type_index {
                if !self.facts.types().contains_key(&legacy_spec) {
                    if let Some((from_spec, parent_args)) =
                        self.try_parent_from_type_spec(Some(legacy_spec), current_arguments)
                    {
                        return (Some(from_spec), parent_args);
                    }
                }
            }
        }

        // ECMA-335：所有非接口类都直接或间接继承自 System.Object。
        // 在 IL2CPP 元数据中，直接继承 System.Object 的类（如 List<T>、Dictionary<K,V> 及多数 POCO）的 parentIndex
        // 指向原始编码 IL2CPP_TYPE_OBJECT（不带 TypeDefinitionIndex），因此沿基类链走完仍未访问 System.Object 时
        // 补回 System.Object，使继承自 Object 的 Equals / Finalize / GetHashCode / ToString 槽位得以解析。
        if ty.is_interface_flag != Some(true) {
            if let Some(system_object) = self.system_object_root() {
                if system_object.index != ty.index {
                    return (Some(system_object.clone()), Vec::new());
                }
            }
        }

        (None, Vec::new())
    }

    #[allow(dead_code)]
    fn resolve_parent_definition(&self, ty: &TypeDefinition) -> Option<TypeDefinition> {
        self.next_base_type(ty, &[]).0
    }

    fn try_parent_from_type_spec(
        &self,
        spec: Option<i32>,
        current_arguments: &[i32],
    ) -> Option<(TypeDefinition, Vec<i32>)> {
        let index = spec?;
        let model = self.facts.type_models().get(&index)?;
        let definition = model
            .value
            .type_definition_index
            .or(model.value.generic_definition_index)?;
        let generic = self.facts.types().get(&definition)?;
        let parent = generic.value.clone();
        let raw_args = &model.value.generic_argument_type_indices;
        let parent_arguments = if raw_args.is_empty() {
            Vec::new()
        } else if current_arguments.is_empty() {
            raw_args.clone()
        } else {
            let mut composed: Vec<i32> = Vec::with_capacity(raw_args.len());
            for &arg_index in raw_args {
                let mut substituted: Option<i32> = None;
                if let Some(arg_model) = self.facts.type_models().get(&arg_index) {
                    if arg_model.value.kind == 0x13 {
                        if let Some(pos) = self.type_parameter_position(&arg_model.value) {
                            if pos >= 0 && (pos as usize) < current_arguments.len() {
                                substituted = Some(current_arguments[pos as usize]);
                            }
                        }
                    }
                }
                composed.push(substituted.unwrap_or(arg_index));
            }
            composed
        };

        Some((parent, parent_arguments))
    }

    fn type_parameter_position(&self, model: &TypeModel) -> Option<i32> {
        let Some(global) = model.generic_parameter_index else {
            return Some(0);
        };

        if let Some(position) = self.facts.generic_parameter_positions().get(&global) {
            return Some(*position);
        }

        if global < 16 { Some(global) } else { None }
    }

    #[allow(dead_code)]
    fn definition_from_type_spec(&self, spec: Option<i32>) -> Option<TypeDefinition> {
        self.try_parent_from_type_spec(spec, &[])
            .map(|(parent, _)| parent)
    }

    /// 只带简单名 `Object`，或就是 `System.Object`。vtable 前缀上的槽
    /// 可以认；再往派生类猜就不认。
    fn is_bare_object(ty: &TypeKey) -> bool {
        &*ty.name == "Object" && (&*ty.namespace == "System" || ty.namespace.is_empty())
    }

    pub fn type_declares_instance_method(&self, ty: &TypeKey, name: &str) -> bool {
        if name.trim().is_empty() {
            return false;
        }

        let types = self.types_for(ty);
        if types.len() != 1 {
            return false;
        }

        let declaring = &types[0];
        for offset in 0..declaring.methods.count {
            let method_index = declaring.methods.start + offset;
            if let Some(method) = self.facts.methods().get(&method_index) {
                if method.can_rewrite()
                    && method.value.is_static != Some(true)
                    && method.value.name == name
                {
                    return true;
                }
            }
        }

        false
    }

    pub fn is_virtual_instance_method(&self, ty: &TypeKey, name: &str) -> bool {
        if name.trim().is_empty() {
            return false;
        }

        let types = self.types_for(ty);
        if types.len() != 1 {
            return false;
        }

        let declaring = &types[0];
        if declaring.is_interface_flag == Some(true) {
            return false;
        }

        for offset in 0..declaring.methods.count {
            let method_index = declaring.methods.start + offset;
            if let Some(method) = self.facts.methods().get(&method_index) {
                if method.can_rewrite()
                    && method.value.is_static != Some(true)
                    && method.value.slot.is_some()
                    && method.value.name == name
                {
                    return true;
                }
            }
        }

        false
    }

    fn types_by_full_name_get(&self, full_name: &str) -> Vec<TypeDefinition> {
        self.types_by_full_name
            .get(full_name)
            .cloned()
            .unwrap_or_default()
    }

    fn types_by_name_get(&self, name: &str) -> Vec<TypeDefinition> {
        self.types_by_name.get(name).cloned().unwrap_or_default()
    }

    fn types_for(&self, key: &TypeKey) -> Vec<TypeDefinition> {
        // 嵌套类型（如 Dictionary<string, int>.Enumerator 或 Outer<T>.Inner<U>）：
        // 先按嵌套外层全名精确匹配（把外层 `<...>` 转成对应反引号元数），避免落入 _typesByName["Enumerator"] 与 50+ 枚举器碰撞。
        let full_name = key.full_name();
        let nested_matches = self.nested_generic_types(key);
        if !nested_matches.is_empty() {
            return Self::by_assembly(key, nested_matches);
        }

        // 带实参的键（`Command<T>`）说的是那个元数的泛型定义 `Command`1`：先按它找。按光名字找会撞上同名的非泛型类型
        // （另一个叫 Command 的枚举），虚调用就按那个类型的 vtable 数槽。嵌套类型的形参继承外层、名字没有反引号，找不到再照原名。
        if !key.arguments().is_empty() && !key.name.contains('`') && !key.name.contains('<') {
            let definition = TypeKey::new(
                key.assembly.clone(),
                key.namespace.clone(),
                format!("{}`{}", key.name, key.arguments().len()),
            );
            let mut defined = self.types_by_full_name_get(&definition.full_name());
            if defined.is_empty() && key.namespace.is_empty() {
                defined = self.types_by_name_get(&definition.name);
            }

            if !defined.is_empty() {
                return Self::by_assembly(key, defined);
            }
        }

        let mut matches = self.types_by_full_name_get(&full_name);
        if matches.is_empty() {
            let nested = self.nested_types(&full_name);
            if !nested.is_empty() {
                matches = nested;
            }
        }

        if matches.is_empty() {
            // 共享实例的打印形（`Singleton<object>`、`Dictionary<object, object>`）：定义名是 `Name`N`，
            // N 是顶层实参个数。
            if let Some(definition_name) = Self::generic_definition_name(Some(&key.name)) {
                let definition = TypeKey::new(
                    key.assembly.clone(),
                    key.namespace.clone(),
                    definition_name.clone(),
                );
                matches = self.types_by_full_name_get(&definition.full_name());
                if matches.is_empty() {
                    matches = self.nested_types(&definition.full_name());
                }

                if matches.is_empty() {
                    matches = self.types_by_name_get(&definition_name);
                }
            }
        }

        if matches.is_empty() {
            // script / 泛型实例经常只带简单名（`AdsMgr`），metadata 里却是 `KNC.AdsMgr`。
            // 仅当调用方未给出明确外层/命名空间或简单名在整库中唯一（非 50 个同名 Enumerator）时才按简单名回退。
            let by_simple_name = self.types_by_name_get(&key.name);
            if key.namespace.is_empty() || by_simple_name.len() == 1 {
                matches = by_simple_name;
            }
        }

        Self::by_assembly(key, matches)
    }

    fn nested_generic_types(&self, key: &TypeKey) -> Vec<TypeDefinition> {
        let ns: &str = &key.namespace;
        if ns.is_empty() {
            return Vec::new();
        }

        // 处理 Namespace 中含打印泛型外层的情况（如 ("System.Collections.Generic.Dictionary<string, int>", "Enumerator")
        // 或 ("Outer<T>", "Inner<U>")）：将各层 `<a, b>` 规范化为反引号元数 `N 再走 NestedTypes。
        let normalized_outer = normalize_printed_generics_in_path(ns);
        let normalized_name =
            Self::generic_definition_name(Some(&key.name)).unwrap_or_else(|| key.name.to_string());
        if normalized_outer == ns && normalized_name == &*key.name {
            return Vec::new();
        }

        let direct = self.nested_types(&format!("{normalized_outer}.{normalized_name}"));
        if !direct.is_empty() {
            return direct;
        }

        // 外层可能是未带命名空间的短名（如 "Dictionary<string, int>" -> "Dictionary`2"）：匹配外层短名与内层名。
        if !normalized_outer.contains('.') {
            let Some(candidates) = self.types_by_name.get(&normalized_name) else {
                return Vec::new();
            };
            return candidates
                .iter()
                .filter(|ty| {
                    let Some(declaring) = ty.declaring_type_index else {
                        return false;
                    };
                    let Some(parent) = self.facts.types().get(&declaring) else {
                        return false;
                    };
                    parent.value.name == normalized_outer
                })
                .cloned()
                .collect();
        }

        Vec::new()
    }

    fn by_assembly(key: &TypeKey, mut matches: Vec<TypeDefinition>) -> Vec<TypeDefinition> {
        if !key.assembly.is_empty() && matches.len() > 1 {
            let assembled: Vec<TypeDefinition> = matches
                .iter()
                .filter(|ty| {
                    ty.assembly_name.is_empty()
                        || same_assembly_name(Some(&ty.assembly_name), Some(&key.assembly))
                })
                .cloned()
                .collect();
            if !assembled.is_empty() {
                matches = assembled;
            }
        }

        matches
    }

    /// 打印形的泛型实例名 `Name<a, b<c>>` → 定义名 `Name`2`；不是这种形状时为空。
    fn generic_definition_name(name: Option<&str>) -> Option<String> {
        let name = name?;
        if name.is_empty() || !name.ends_with('>') {
            return None;
        }
        let open = name.find('<')?;
        if open == 0 {
            return None;
        }

        let bytes = name.as_bytes();
        let mut depth: i32 = 0;
        let mut arity: i32 = 1;
        for index in open + 1..name.len() - 1 {
            match bytes[index] {
                b'<' | b'[' => depth += 1,
                b'>' | b']' => depth -= 1,
                b',' if depth == 0 => arity += 1,
                _ => {}
            }
        }

        if depth == 0 {
            Some(format!("{}`{}", &name[..open], arity))
        } else {
            None
        }
    }

    /// 方法 usage 名末尾的 `[0x06……]`（方法定义 token）；没有就是 None。
    fn usage_token(name: &str) -> Option<u32> {
        let open = name.rfind("[0x")?;
        if open == 0 || !name.ends_with(']') {
            return None;
        }
        u32::from_str_radix(&name[open + 3..name.len() - 1], 16).ok()
    }

    /// 方法 usage 名中的泛型元数后缀（`::Name`N`，如 `::To`3` → 3）；没有反引号后缀时返回 None。
    fn usage_generic_arity(name: &str) -> Option<i32> {
        let separator = name.rfind("::")?;
        let mut method_part = &name[separator + 2..];
        if let Some(token_start) = method_part.find('[') {
            method_part = &method_part[..token_start];
        }

        let tick = method_part.rfind('`')?;
        if tick == 0 {
            return None;
        }
        let tail = &method_part[tick + 1..];
        if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        tail.parse::<i32>().ok()
    }

    fn find_interface_types(&self, query: &str, context: Option<&TypeKey>) -> Vec<TypeDefinition> {
        let exact = self.types_by_full_name_get(query);
        if exact.len() == 1 {
            return exact;
        }

        // 同全名多个 image（mscorlib / netstandard 的 IList`1）不要再做模糊
        // 扫描。嵌套短名（多个 IFoo）仍按外层类型收窄。
        if exact.len() > 1 {
            if let Some(owner) = context {
                let owned: Vec<TypeDefinition> = exact
                    .iter()
                    .filter(|ty| self.shares_owner(ty, owner))
                    .cloned()
                    .collect();
                if owned.len() == 1 {
                    return owned;
                }
            }

            return exact;
        }

        let mut matches: Vec<TypeDefinition> = Vec::new();
        for fact in self.facts.types().values() {
            if !fact.can_rewrite() || !self.type_name_matches(&fact.value, query) {
                continue;
            }
            matches.push(fact.value.clone());
        }

        if matches.len() <= 1 {
            return matches;
        }

        let Some(key) = context else {
            return Vec::new();
        };

        let related: Vec<TypeDefinition> = matches
            .iter()
            .filter(|ty| self.shares_owner(ty, key))
            .cloned()
            .collect();
        if related.len() == 1 {
            related
        } else {
            Vec::new()
        }
    }

    fn type_name_matches(&self, ty: &TypeDefinition, query: &str) -> bool {
        if Self::full_name(ty) == query || ty.name == query {
            return true;
        }

        let qualified = self.qualified_name(ty);
        qualified == query
            || ty.name.ends_with(&format!(".{query}"))
            || qualified.ends_with(&format!(".{query}"))
    }

    fn qualified_name(&self, ty: &TypeDefinition) -> String {
        let mut visited: HashSet<i32> = HashSet::new();
        self.qualified_name_inner(ty, &mut visited, 0)
    }

    fn qualified_name_inner(
        &self,
        ty: &TypeDefinition,
        visited: &mut HashSet<i32>,
        depth: i32,
    ) -> String {
        let Some(outer) = ty.declaring_type_index else {
            return Self::full_name(ty);
        };
        if depth >= 32 {
            return Self::full_name(ty);
        }
        let Some(owner) = self.facts.types().get(&outer) else {
            return Self::full_name(ty);
        };
        if !owner.can_rewrite() {
            return Self::full_name(ty);
        }
        let owner_value = owner.value.clone();

        if !visited.insert(ty.index) || visited.contains(&owner_value.index) {
            return Self::full_name(ty);
        }

        let parent = self.qualified_name_inner(&owner_value, visited, depth + 1);
        if ty.name.starts_with(&format!("{parent}."))
            || ty.name.starts_with(&format!("{}.", owner_value.name))
        {
            return Self::full_name(ty);
        }

        format!("{parent}.{}", ty.name)
    }

    fn shares_owner(&self, ty: &TypeDefinition, context: &TypeKey) -> bool {
        let mut type_marks = self.owner_marks(ty);
        for mark in Self::simple_name_marks(Some(&ty.name)) {
            type_marks.remove(&mark);
        }
        let context_marks = Self::context_marks(context);
        type_marks.iter().any(|mark| context_marks.contains(mark))
    }

    fn owner_marks(&self, ty: &TypeDefinition) -> HashSet<String> {
        let mut marks: HashSet<String> = HashSet::new();
        let mut current: TypeDefinition = ty.clone();
        for _depth in 0..8 {
            Self::add_name_marks(&mut marks, Some(&current.name));
            if !current.namespace.is_empty() {
                marks.insert(current.namespace.clone());
            }
            marks.insert(self.qualified_name(&current));
            let Some(outer) = current.declaring_type_index else {
                break;
            };
            let Some(owner) = self.facts.types().get(&outer) else {
                break;
            };
            if !owner.can_rewrite() {
                break;
            }
            current = owner.value.clone();
        }

        marks
    }

    fn context_marks(key: &TypeKey) -> HashSet<String> {
        let mut marks: HashSet<String> = HashSet::new();
        Self::add_name_marks(&mut marks, Some(&key.name));
        if !key.namespace.is_empty() {
            marks.insert(key.namespace.to_string());
        }

        let full_name = key.full_name();
        if !full_name.is_empty() {
            marks.insert(full_name);
        }

        marks
    }

    fn add_name_marks(marks: &mut HashSet<String>, name: Option<&str>) {
        let Some(name) = name.filter(|value| !value.is_empty()) else {
            return;
        };

        marks.insert(name.to_string());
        for part in name.split('.') {
            if !part.is_empty() {
                marks.insert(part.to_string());
            }
        }
    }

    fn simple_name_marks(name: Option<&str>) -> HashSet<String> {
        let mut marks: HashSet<String> = HashSet::new();
        let Some(name) = name.filter(|value| !value.is_empty()) else {
            return marks;
        };

        marks.insert(name.to_string());
        let simple = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => name,
        };
        marks.insert(simple.to_string());
        marks
    }

    fn agree_interface_slot(
        &self,
        candidates: &[TypeDefinition],
        slot: i32,
        class_arguments: &[i32],
    ) -> Option<DispatchMethodInfo> {
        let mut agreed: Option<DispatchMethodInfo> = None;
        for ty in candidates {
            let Some(info) = self.info_at_interface_slot(ty, slot, class_arguments) else {
                return None;
            };

            let Some(agreed_info) = &agreed else {
                agreed = Some(info);
                continue;
            };

            if agreed_info.name != info.name
                || agreed_info.parameter_count != info.parameter_count
                || (agreed_info.is_static.is_some()
                    && info.is_static.is_some()
                    && agreed_info.is_static != info.is_static)
            {
                return None;
            }
        }

        agreed
    }

    fn info_at_interface_slot(
        &self,
        ty: &TypeDefinition,
        slot: i32,
        class_arguments: &[i32],
    ) -> Option<DispatchMethodInfo> {
        self.method_at_interface_slot(ty, slot)
            .map(|method| self.build_info(ty, &method, class_arguments))
    }

    /// 接口 slot 是该接口方法表里的实例虚槽。优先用 metadata 的 `slot` 字段（严格排除静态方法/.cctor/C# 11 静态抽象方法）；
    /// 对不上再按该接口内非静态实例方法的顺序索引 `slot`（绝不能直接用 `methods.Start + slot` 被前置静态方法顶偏）。
    fn method_at_interface_slot(&self, ty: &TypeDefinition, slot: i32) -> Option<MethodDefinition> {
        let mut by_slot: Option<MethodDefinition> = None;
        let mut hits: i32 = 0;
        for offset in 0..ty.methods.count {
            let method_index = ty.methods.start + offset;
            let Some(method_fact) = self.facts.methods().get(&method_index) else {
                continue;
            };
            if method_fact.value.is_static == Some(true)
                || method_fact.value.slot.map(i32::from) != Some(slot)
            {
                continue;
            }

            hits += 1;
            by_slot = Some(method_fact.value.clone());
        }

        if hits == 1 {
            return by_slot;
        }

        if hits > 1 || slot < 0 || slot >= ty.methods.count {
            return None;
        }

        let mut instance_ordinal: i32 = 0;
        for offset in 0..ty.methods.count {
            let method_index = ty.methods.start + offset;
            let Some(method_fact) = self.facts.methods().get(&method_index) else {
                continue;
            };
            if method_fact.value.is_static == Some(true) || method_fact.value.name == ".cctor" {
                continue;
            }

            if instance_ordinal == slot {
                return Some(method_fact.value.clone());
            }

            instance_ordinal += 1;
        }

        None
    }

    fn full_name(ty: &TypeDefinition) -> String {
        if ty.namespace.is_empty() {
            ty.name.clone()
        } else {
            format!("{}.{}", ty.namespace, ty.name)
        }
    }

    /// 嵌套类型以外层全名作命名空间（`UniTask`1.Awaiter`、`List`1.Enumerator`），与语义层其余地方的类型键一致；自己的命名空间是空的。
    fn build_key(&self, declaring: &TypeDefinition, method: &MethodDefinition) -> MethodKey {
        let namespace = match declaring.declaring_type_index {
            Some(outer) => match self.facts.types().get(&outer) {
                Some(parent) => self.nested_name(&parent.value),
                None => declaring.namespace.clone(),
            },
            None => declaring.namespace.clone(),
        };
        MethodKey {
            declaring_type: TypeKey::new(
                declaring.assembly_name.clone(),
                namespace,
                declaring.name.clone(),
            ),
            name: Arc::from(method.name.clone()),
            token: method.token,
            generic_arity: method.generic_arity,
            generic_arguments: Arc::from(Vec::<TypeKey>::new()),
        }
    }

    fn build_info(
        &self,
        declaring: &TypeDefinition,
        method: &MethodDefinition,
        class_arguments: &[i32],
    ) -> DispatchMethodInfo {
        let parameter_count = if !method.parameter_type_indices.is_empty() {
            method.parameter_type_indices.len() as i32
        } else {
            method.parameters.count
        };
        let return_type = self.declared_return_type(method, class_arguments);
        DispatchMethodInfo {
            method: self.build_key(declaring, method),
            name: Arc::from(method.name.clone()),
            parameter_count,
            returns_void: Self::is_void(return_type.as_ref()),
            parameter_types: Arc::from(self.declared_parameter_types(method, class_arguments)),
            is_static: method.is_static,
            return_type,
        }
    }

    fn resolve_slot_type(&self, type_index: i32, class_arguments: &[i32]) -> TypeConstraint {
        if !class_arguments.is_empty() {
            if let Some(instantiated_fn) = &self.instantiated_type_from_index {
                let instantiated = instantiated_fn(type_index, class_arguments, &[]);
                if let TypeConstraint::ManagedReference { ty: None, evidence } = &instantiated {
                    return TypeConstraint::ManagedReference {
                        ty: Some(TypeKey::new("mscorlib.dll", "System", "Object")),
                        evidence: evidence.clone(),
                    };
                }

                if !matches!(
                    instantiated,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) {
                    return instantiated;
                }
            }
        }

        // NOTE(port): C# 此处是 `_typeFromIndex!(typeIndex)`（调用方已保证非空，见
        // declared_parameter_types / declared_return_type 的守卫）；Rust 无此不变式时回 Unknown 而非 panic。
        match &self.type_from_index {
            Some(type_fn) => type_fn(type_index),
            None => TypeConstraint::unknown(empty_evidence()),
        }
    }

    fn declared_parameter_types(
        &self,
        method: &MethodDefinition,
        class_arguments: &[i32],
    ) -> Vec<TypeConstraint> {
        if method.parameter_type_indices.is_empty() || self.type_from_index.is_none() {
            return Vec::new();
        }

        let mut builder: Vec<TypeConstraint> =
            Vec::with_capacity(method.parameter_type_indices.len());
        for &index in method.parameter_type_indices.iter() {
            let ty = self.resolve_slot_type(index, class_arguments);
            if matches!(
                ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) {
                return Vec::new();
            }

            builder.push(ty);
        }

        builder
    }

    fn declared_return_type(
        &self,
        method: &MethodDefinition,
        class_arguments: &[i32],
    ) -> Option<TypeConstraint> {
        let index = method.return_type_index?;
        if self.type_from_index.is_none() {
            return None;
        }

        let ty = self.resolve_slot_type(index, class_arguments);
        if matches!(
            ty,
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
        ) {
            None
        } else {
            Some(ty)
        }
    }

    fn is_void(ty: Option<&TypeConstraint>) -> bool {
        matches!(
            ty,
            Some(TypeConstraint::ManagedValue { ty, .. }) if &*ty.namespace == "System" && &*ty.name == "Void"
        )
    }

    // --- C# public static 面（关联函数薄转发到自由函数 canonical） ---

    /// usage 名是 `metadata.method:{Assembly}:{FullName}::{Name}`{arity}`。
    /// 程序集空时前面是 `metadata.method::FullName::Name`。
    pub fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
        try_parse_usage_name(name)
    }

    /// usage 名是 `metadata.type:{Assembly}:{FullName}`。程序集空时是
    /// `metadata.type::FullName`。
    pub fn try_parse_type_usage_name(name: &str) -> Option<(String, String)> {
        try_parse_type_usage_name(name)
    }

    pub fn type_key_from_full_name(assembly: &str, full_name: &str) -> Option<TypeKey> {
        type_key_from_full_name(assembly, full_name)
    }
}

/// usage 名是 `metadata.method:{Assembly}:{FullName}::{Name}`{arity}`。
/// 程序集空时前面是 `metadata.method::FullName::Name`。
///
/// NOTE(port): canonical 自由函数，与 passes 镜像
/// `array_empty_folding.rs:1196` / `semantic_call_names.rs:129` 的
/// `try_parse_usage_name` 签名与行为逐字一致（C# `TryParseUsageName` 的 out 参数落成元组）。
pub fn try_parse_usage_name(name: &str) -> Option<(String, String, String)> {
    const PREFIX: &str = "metadata.method:";
    if name.trim().is_empty() || !name.starts_with(PREFIX) {
        return None;
    }

    let payload = &name[PREFIX.len()..];
    let separator = payload.rfind("::")?;
    if separator == 0 {
        return None;
    }

    let type_part = &payload[..separator];
    let mut method_part = &payload[separator + 2..];
    if let Some(tick) = method_part.find('`') {
        method_part = &method_part[..tick];
    }

    if let Some(token) = method_part.find('[') {
        method_part = &method_part[..token];
    }

    if method_part.trim().is_empty() {
        return None;
    }

    let (assembly, full_name) = match type_part.find(':') {
        Some(colon) => (&type_part[..colon], &type_part[colon + 1..]),
        None => ("", type_part),
    };

    if full_name.trim().is_empty() {
        return None;
    }

    Some((
        assembly.to_string(),
        full_name.to_string(),
        method_part.to_string(),
    ))
}

/// usage 名是 `metadata.type:{Assembly}:{FullName}`。程序集空时是
/// `metadata.type::FullName`。
///
/// NOTE(port): canonical 自由函数，与 passes 镜像 `allocation_ctor_folding.rs:3610`
/// 的 `try_parse_type_usage_name` 签名与行为逐字一致（C# `TryParseTypeUsageName`）。
pub fn try_parse_type_usage_name(name: &str) -> Option<(String, String)> {
    if name.trim().is_empty() {
        return None;
    }

    // TypeHandle / 发射层会把 TypeInfo 收成 `typeof:T`，和
    // `metadata.type:` 是同一种 usage。2020–6000 都是 ldtoken 形状。
    // 完整写法是 `typeof:{Assembly}:{FullName}`，短写法是 `typeof:UnityEngine.Vector3`。
    const TYPEOF_PREFIX: &str = "typeof:";
    const PREFIX: &str = "metadata.type:";
    let payload = name
        .strip_prefix(TYPEOF_PREFIX)
        .or_else(|| name.strip_prefix(PREFIX))?;
    let (assembly, full_name) = match payload.find(':') {
        Some(colon) => (&payload[..colon], &payload[colon + 1..]),
        None => ("", payload),
    };

    if full_name.trim().is_empty() {
        None
    } else {
        Some((assembly.to_string(), full_name.to_string()))
    }
}

/// NOTE(port): canonical 自由函数，与 passes 镜像 `allocation_ctor_folding.rs:3629`
/// 的 `type_key_from_full_name` 签名与行为逐字一致（C# `TypeKeyFromFullName`）。
pub fn type_key_from_full_name(assembly: &str, full_name: &str) -> Option<TypeKey> {
    if full_name.trim().is_empty() {
        return None;
    }

    // 命名空间与名字之间是尖括号外的最后一个点：`System.Collections.Generic.List<Outer.Inner>` 的实参里也有点，
    // 在那里劈开会得到命名空间 `System.Collections.Generic.List<Outer`、名字 `Inner>`。
    match last_top_level_dot(full_name) {
        Some(separator) => Some(TypeKey::new(
            assembly,
            &full_name[..separator],
            &full_name[separator + 1..],
        )),
        None => Some(TypeKey::new(assembly, "", full_name)),
    }
}

fn last_top_level_dot(full_name: &str) -> Option<usize> {
    let mut depth: i32 = 0;
    for (index, ch) in full_name.char_indices().rev() {
        match ch {
            '>' => depth += 1,
            '<' => depth -= 1,
            '.' if depth == 0 => return Some(index),
            _ => {}
        }
    }
    None
}

/// metadata image 名有时带 `.dll`，usage 槽或 script 里可能不带。
/// 2020–6000 都是这个拼法差异，不是某个游戏特有。
///
/// NOTE(port): C# `internal static bool SameAssemblyName`；此处 pub 供 lead 接线复用。
pub fn same_assembly_name(left: Option<&str>, right: Option<&str>) -> bool {
    let left = left.filter(|value| !value.is_empty());
    let right = right.filter(|value| !value.is_empty());
    match (left, right) {
        (None, None) => true,
        (Some(left), Some(right)) => {
            left == right || trim_dll(left).eq_ignore_ascii_case(trim_dll(right))
        }
        _ => false,
    }
}

fn trim_dll(name: &str) -> &str {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        &name[..name.len() - 4]
    } else {
        name
    }
}

fn normalize_printed_generics_in_path(path: &str) -> String {
    if !path.contains('<') {
        return path.to_string();
    }

    let chars: Vec<char> = path.chars().collect();
    let mut sb = String::with_capacity(path.len());
    let mut i: usize = 0;
    while i < chars.len() {
        if chars[i] == '<' && i > 0 && chars[i - 1] != '.' {
            let mut depth: i32 = 0;
            let mut arity: i32 = 1;
            let mut j: usize = i;
            while j < chars.len() {
                if chars[j] == '<' {
                    depth += 1;
                } else if chars[j] == '>' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                } else if chars[j] == ',' && depth == 1 {
                    arity += 1;
                }
                j += 1;
            }

            if j < chars.len() && depth == 0 {
                sb.push('`');
                sb.push_str(&arity.to_string());
                i = j + 1;
                continue;
            }
        }

        sb.push(chars[i]);
        i += 1;
    }

    sb
}

/// 嵌套类型连同外层的全名（`Ns.Outer.Inner`），以任意 `FactDb` 查表版
/// （构造期建 `_typesByFullName` 索引时用；实例期走 inherent `nested_name`）。
fn nested_name_for(facts: &FactDb, ty: &TypeDefinition) -> String {
    if ty.declaring_type_index.is_none() {
        return FactDbVirtualDispatchResolver::full_name(ty);
    }

    let mut parts: Vec<String> = Vec::with_capacity(4);
    let mut visited: HashSet<i32> = HashSet::new();
    let mut current: TypeDefinition = ty.clone();
    loop {
        if !(visited.insert(current.index) && parts.len() < 32) {
            break;
        }
        if let Some(declaring) = current.declaring_type_index {
            if let Some(parent) = facts.types().get(&declaring) {
                if !visited.contains(&parent.value.index) {
                    parts.push(current.name.clone());
                    current = parent.value.clone();
                    continue;
                }
            }
        }

        parts.push(FactDbVirtualDispatchResolver::full_name(&current));
        parts.reverse();
        return parts.join(".");
    }

    parts.push(FactDbVirtualDispatchResolver::full_name(&current));
    parts.reverse();
    parts.join(".")
}

/// 转发到同目录已落盘的 `rgctx_binder::decoded_constrained_method`
/// （C# `RgctxBinder.DecodedConstrainedMethod`）：约束调用项里编码过的方法下标
/// （MethodDef 或 MethodRef（methodSpec））；别的种类返回 None。
fn decoded_constrained_method(
    encoded: i32,
    metadata_version: i32,
) -> Option<(MetadataUsageKind, i32)> {
    super::rgctx_binder::decoded_constrained_method(encoded, metadata_version)
}

// --- `PrintedGenericTypeKeys.Normalize` 本地镜像（passes 侧 canonical，见模块头 NOTE(port)） ---

/// 打印形先拆成带实参的键；不是泛型写法就原样返回。
fn normalize_printed_generic_type_key(key: &TypeKey) -> TypeKey {
    if !key.is_constructed() {
        if let Some(constructed) = try_parse_printed_generic(key) {
            return constructed;
        }
    }
    key.clone()
}

fn try_parse_printed_generic(printed: &TypeKey) -> Option<TypeKey> {
    // 末尾那组 <…> 才是实参。编译器状态机叫 `<AsIEnumerator>d__1<T>`，
    // 第一个 `<` 是方法名，不是泛型列表。
    let (head, argument_text) = try_split_trailing_arguments(&printed.name)?;
    let mut arguments: Vec<TypeKey> = Vec::new();
    for part in split_top_level_arguments(&argument_text) {
        arguments.push(printed_type_key(part.trim())?);
    }
    if arguments.is_empty() {
        return None;
    }
    Some(TypeKey::with_generic_arguments(
        printed.assembly.clone(),
        printed.namespace.clone(),
        head,
        arguments,
    ))
}

/// 从名字末尾拆出最后一组尖括号实参。
fn try_split_trailing_arguments(name: &str) -> Option<(String, String)> {
    if name.len() < 3 || !name.ends_with('>') {
        return None;
    }
    let bytes = name.as_bytes();
    let mut depth: i32 = 0;
    for index in (0..name.len()).rev() {
        match bytes[index] {
            b'>' => depth += 1,
            b'<' => {
                depth -= 1;
                if depth == 0 {
                    let head = &name[..index];
                    let arguments = &name[index + 1..name.len() - 1];
                    return (!head.is_empty() && !arguments.is_empty())
                        .then(|| (head.to_string(), arguments.to_string()));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_arguments(text: &str) -> Vec<String> {
    let mut result: Vec<String> = Vec::new();
    let mut depth: i32 = 0;
    let mut start: usize = 0;
    for (index, ch) in text.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => {
                result.push(text[start..index].to_string());
                start = index + 1;
            }
            _ => {}
        }
    }
    result.push(text[start..].to_string());
    result
}

/// C# 关键字写法和 `System.Int32` 都收成 System 基元键；别的名字按最后一个点拆命名空间。
fn printed_type_key(printed: &str) -> Option<TypeKey> {
    if printed.is_empty() {
        return None;
    }
    // C# 关键字与 CLR 短名都指向 System 基元。
    let keyword = match printed {
        "object" | "Object" => "Object",
        "string" | "String" => "String",
        "bool" | "Boolean" => "Boolean",
        "byte" | "Byte" => "Byte",
        "sbyte" | "SByte" => "SByte",
        "char" | "Char" => "Char",
        "short" | "Int16" => "Int16",
        "ushort" | "UInt16" => "UInt16",
        "int" | "Int32" => "Int32",
        "uint" | "UInt32" => "UInt32",
        "long" | "Int64" => "Int64",
        "ulong" | "UInt64" => "UInt64",
        "float" | "Single" => "Single",
        "double" | "Double" => "Double",
        "nint" | "IntPtr" => "IntPtr",
        "nuint" | "UIntPtr" => "UIntPtr",
        _ => {
            if printed.ends_with("[]") || printed.ends_with('?') {
                // 数组 / 可空实参：体积是指针 / 得另算，这里先不认。
                return None;
            }
            ""
        }
    };
    if !keyword.is_empty() {
        return Some(TypeKey::new("System.Private.CoreLib", "System", keyword));
    }

    let open = printed.find('<');
    let head = open.map(|index| &printed[..index]).unwrap_or(printed);
    let dot = head.rfind('.');
    let mut key = TypeKey::new(
        "",
        dot.map(|index| &head[..index]).unwrap_or(""),
        dot.map(|index| &head[index + 1..]).unwrap_or(head),
    );
    if open.is_none() {
        return Some(key);
    }
    let name_start = dot.map(|index| index + 1).unwrap_or(0);
    key.name = Arc::from(&printed[name_start..]);
    try_parse_printed_generic(&key)
}
