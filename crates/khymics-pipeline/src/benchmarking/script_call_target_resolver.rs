//! Port of `Khymics.Decompiler/Benchmarking/ScriptCallTargetResolver.cs` (518 lines).
//!
//! 调用点按 `bl` 目标查 script.json。地址唯一时用 dump 里的名字与 C++ 签名，
//! 不必等被调方在 CodeGenModule 指针表里绑上 `NativeAddress`。
//! icall 包装常是四字节 `b PLT`，调用方会直接 `bl PLT`——此时用
//! `branchThunks` 把 PLT 映回唯一的包装入口。
//!
//! NOTE(port) — sibling 形状假设（lead 接线时对齐）：
//! - `crate::benchmarking::script_signature_type_model::ScriptSignatureTypeModel`（尚未移植的
//!   `Benchmarking/ScriptSignatureTypeModel.cs` 的预期 Rust 面）：
//!   `try_get_call_signature(&self, &ScriptMethodRecord) -> Option<(ScriptParsedSignature, EvidenceSet)>`、
//!   `declared_parameters(&self, record, signature) -> Vec<TypeConstraint>`、
//!   `declared_enum_parameters(...) -> Vec<TypeConstraint>`、
//!   `declared_enum_return(&self, record) -> Option<TypeConstraint>`、
//!   `call_site_method_usages(&self, &SsaMethod, &SsaOperation) -> Vec<MethodKey>`、
//!   `is_fully_shared_record(&self, record) -> bool`、
//!   `is_reference_shared_canonical(&self, record) -> bool`、
//!   `returns_through_shared_buffer(&self, record) -> bool`、
//!   `abi(&self) -> Arc<dyn AbiLayoutClassifier>`、
//!   关联函数 `ScriptSignatureTypeModel::preferred(TypeConstraint, Option<TypeConstraint>) -> TypeConstraint`。
//!   嵌套记录假设为模块级 `ScriptParsedSignature { is_static, return_type, return_type_text, parameters }`
//!   与 `ScriptParsedParameter { name, type_text, ty }`（`parameters` 可为 `Vec` 或 `Arc<[_]>`，本文件只用切片操作）。
//! - `crate::benchmarking::script_branch_thunks::ScriptBranchThunks`（`Benchmarking/ScriptBranchThunks.cs` 的预期 Rust 面）：
//!   `try_branch_target(image: &ElfImage, address: u64) -> Option<u64>`。
//! - `crate::benchmarking::script_method_clones::ScriptMethodClones`：已移植的
//!   `try_resolve(&self, address) -> Option<ScriptMethodRecord>`；其记录类型在 lead 把镜像换成
//!   `crate::benchmarking::script_method_catalog::ScriptMethodRecord` 后与本文件统一。
//!
//! NOTE(port) — C# 下行转型接缝：C# 在 `TryArguments` 里做
//! `_fallback as IAbiLayoutClassifier ?? _signatures.Abi`，在完全共享掩码里做
//! `_signatures.Abi as IInstanceFieldLookup`。Rust trait 对象不能下行转型，故本文件
//! 额外提供 `with_fallback_abi(...)` / `with_field_lookup(...)` 两个 builder 槽
//! （管道装配时由同一具体适配器 Arc 填入）；未填时分别退回 `_signatures.Abi` 与
//! `None`（`FullySharedGenericAbi::layout_varies_with_shared_lookup` 的静态启发式回退）。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::{EvidenceConfidence, ProvenFact};
use khymics_core::ir::{CallDispatch, SsaMethod, SsaOperation, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::disasm::call_abi;
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;
use khymics_passes::semantics::fully_shared_generic_abi::FullySharedGenericAbi;
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::semantics::semantic_resolvers::{
    AbiLayoutClassifier, AbiTypeKeys, CallTargetBinding, ICallTargetResolver, IInstanceFieldLookup,
};
use khymics_passes::semantics::shared_generic_use_folding::SharedGenericUseFolding;

use crate::benchmarking::script_branch_thunks::ScriptBranchThunks;
use crate::benchmarking::script_method_catalog::ScriptMethodRecord;
use crate::benchmarking::script_method_clones::ScriptMethodClones;
use crate::benchmarking::script_signature_type_model::{
    ScriptParsedParameter, ScriptParsedSignature, ScriptSignatureTypeModel,
};

/// C# `Func<string, ScriptMethodRecord, bool>?`（第一个参数是调用方声明类型的程序集）。
pub type IsAccessibleCloneFn = Arc<dyn Fn(&str, &ScriptMethodRecord) -> bool + Send + Sync>;

/// C# `ScriptCallTargetResolver(...) : ICallTargetResolver`。
pub struct ScriptCallTargetResolver {
    records: HashMap<u64, Vec<ScriptMethodRecord>>,
    signatures: Arc<ScriptSignatureTypeModel>,
    fallback: Arc<dyn ICallTargetResolver>,
    branch_thunks: HashMap<u64, ScriptMethodRecord>,
    method_clones: Option<Arc<ScriptMethodClones>>,
    is_accessible_clone: Option<IsAccessibleCloneFn>,
    image: Option<Arc<ElfImage>>,
    /// NOTE(port) 接缝见文件头：C# 的 `_fallback as IAbiLayoutClassifier`。
    fallback_abi: Option<Arc<dyn AbiLayoutClassifier + Send + Sync>>,
    /// NOTE(port) 接缝见文件头：C# 的 `_signatures.Abi as IInstanceFieldLookup`。
    field_lookup: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
}

#[derive(Clone, Debug)]
struct TryArgumentsOutput {
    receiver: Option<i32>,
    arguments: Vec<i32>,
    runtime_method_stack: Option<i64>,
    shared_generic_return_input: Option<i32>,
    shared_generic_return_stack: Option<i64>,
}

impl ScriptCallTargetResolver {
    /// C# 主构造：`(records, signatures, fallback, branchThunks?, methodClones?,
    /// isAccessibleClone?, image?)`（后四者皆可为 null；这里用 `None` 保持同一形状）。
    pub fn new(
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        signatures: Arc<ScriptSignatureTypeModel>,
        fallback: Arc<dyn ICallTargetResolver>,
        branch_thunks: Option<HashMap<u64, ScriptMethodRecord>>,
        method_clones: Option<Arc<ScriptMethodClones>>,
        is_accessible_clone: Option<IsAccessibleCloneFn>,
        image: Option<Arc<ElfImage>>,
    ) -> Self {
        let mut grouped: HashMap<u64, Vec<ScriptMethodRecord>> = HashMap::new();
        for record in records {
            if record.address != 0 {
                grouped.entry(record.address).or_default().push(record);
            }
        }
        Self {
            records: grouped,
            signatures,
            fallback,
            branch_thunks: branch_thunks.unwrap_or_default(),
            method_clones,
            is_accessible_clone,
            image,
            fallback_abi: None,
            field_lookup: None,
        }
    }

    /// NOTE(port) 接缝：填入 fallback 的 ABI 分类器视图（C# `_fallback as IAbiLayoutClassifier`）。
    pub fn with_fallback_abi(
        mut self,
        abi: Option<Arc<dyn AbiLayoutClassifier + Send + Sync>>,
    ) -> Self {
        self.fallback_abi = abi;
        self
    }

    /// NOTE(port) 接缝：填入 signatures.Abi 的实例字段视图（C# `_signatures.Abi as IInstanceFieldLookup`）。
    pub fn with_field_lookup(
        mut self,
        lookup: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
    ) -> Self {
        self.field_lookup = lookup;
        self
    }

    fn try_direct_record(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
        address: u64,
    ) -> Option<ScriptMethodRecord> {
        if let Some(records) = self.records.get(&address) {
            if records.len() == 1 {
                return Some(records[0].clone());
            }

            if records.len() > 1 {
                // 1) 同地址的多条记录名字与镜像完全一致（重复转储或主入口+合成记录）：无歧义，取带完整签名的一条。
                if records.iter().all(|item| {
                    item.name == records[0].name && item.image_name == records[0].image_name
                }) {
                    return Some(
                        records
                            .iter()
                            .find(|item| !item.signature.is_empty())
                            .cloned()
                            .unwrap_or_else(|| records[0].clone()),
                    );
                }

                // 2) 多条记录同址（共享泛型入口被多个 MethodSpec 指向，或 LLD ICF 合并了不同方法如 SqlInt32..ctor 与 Nullable<int>..ctor）：
                //    优先用调用点传入的隐藏 MethodInfo* usage 精确锚定所属方法定义组。
                let usages = self.signatures.call_site_method_usages(method, operation);
                if !usages.is_empty() {
                    let mut matched_by_usage: Vec<ScriptMethodRecord> = Vec::new();
                    for usage in usages.iter() {
                        for candidate in records.iter() {
                            if Self::same_definition_identity(usage, &candidate.method())
                                && !matched_by_usage.contains(candidate)
                            {
                                matched_by_usage.push(candidate.clone());
                            }
                        }
                    }

                    if !matched_by_usage.is_empty()
                        && Self::all_same_method_definition(&matched_by_usage)
                    {
                        return Some(self.select_canonical_record(&matched_by_usage, &usages));
                    }
                }

                // 3) 同地址的所有记录都属于同一个方法定义（多个泛型实例共用同一份共享泛型机器码入口）：
                //    无定义歧义，选出反映真实本机 ABI 的规范代表（若含完全共享占位则优先 FGS 记录，否则优先签名/引用共享规范记录），
                //    调用点具体闭合类型实参由 SemanticLoweringSession.ProvenInstance 再从隐藏 MethodInfo* 精确收窄。
                if Self::all_same_method_definition(records) {
                    return Some(self.select_canonical_record(records, &usages));
                }

                // 4) 仅剩 1 个非泛型原生 CodeGenModule 入口（其余皆为因 ICF 共址而保留的合成泛型实例），且调用点未给出矛盾的 MethodInfo*：
                //    注意无 script.json 模式下 NativeMethodCatalog 也会为非泛型入口填 MethodDefinitionIndex，
                //    不能只按 MethodDefinitionIndex is null 过滤，需同步识别「无类/方法泛型实参且名中无 <...>」的原生非泛型记录。
                let mut non_synthesized: Vec<ScriptMethodRecord> = records
                    .iter()
                    .filter(|item| item.method_definition_index.is_none())
                    .cloned()
                    .collect();
                if non_synthesized.is_empty() {
                    non_synthesized = records
                        .iter()
                        .filter(|item| {
                            item.class_arguments.is_empty()
                                && item.method_arguments.is_empty()
                                && !item.name.contains('<')
                        })
                        .cloned()
                        .collect();
                }

                if !non_synthesized.is_empty()
                    && non_synthesized.iter().all(|item| {
                        item.name == non_synthesized[0].name
                            && item.image_name == non_synthesized[0].image_name
                    })
                {
                    return Some(
                        non_synthesized
                            .iter()
                            .find(|item| !item.signature.is_empty())
                            .cloned()
                            .unwrap_or_else(|| non_synthesized[0].clone()),
                    );
                }
            }
        }

        if let Some(record) = self.branch_thunks.get(&address) {
            return Some(record.clone());
        }

        // >128MB 大二进制中 LLD 生成的跨方法长跳 veneer（adrp x16/x17; add/ldr; br/braaz/brabz）：
        // 若当前地址不在方法表中，按镜像解码一次跳板目标并递归查找目标方法（防自环）。
        if let Some(image) = &self.image
            && let Some(veneer_target) = ScriptBranchThunks::try_branch_target(image, address)
            && veneer_target != address
            && (self.records.contains_key(&veneer_target)
                || self.branch_thunks.contains_key(&veneer_target))
        {
            return self.try_direct_record(method, operation, veneer_target);
        }

        None
    }

    fn select_canonical_record(
        &self,
        group: &[ScriptMethodRecord],
        usages: &[MethodKey],
    ) -> ScriptMethodRecord {
        // 如果同一入口指针同时服务于完全共享泛型占位（__Il2CppFullySharedGeneric*）与具体实例，
        // 机器码实际编译为 FGS ABI（开放 T 传指针、开放返回走 il2cppRetVal），必须以 FGS 记录排布 ABI。
        for candidate in group {
            if self.signatures.is_fully_shared_record(candidate) {
                return candidate.clone();
            }
        }

        // 优先精确匹配调用点 MethodInfo* 所指实例（当非 FGS 且实参匹配时）。
        if !usages.is_empty() {
            for usage in usages {
                for candidate in group {
                    if Self::exact_instance_match(usage, &candidate.method()) {
                        return candidate.clone();
                    }
                }
            }
        }

        // 其次优先已有 C++ 签名或引用共享规范形（<object>），确保开放引用位保持开放供 ProvenInstance 收窄。
        for candidate in group {
            if !candidate.signature.is_empty() {
                return candidate.clone();
            }
        }

        for candidate in group {
            if self.signatures.is_reference_shared_canonical(candidate) {
                return candidate.clone();
            }
        }

        group[0].clone()
    }

    fn all_same_method_definition(records: &[ScriptMethodRecord]) -> bool {
        if records.len() <= 1 {
            return true;
        }

        let first = &records[0];
        for current in &records[1..] {
            if let (Some(left_definition), Some(right_definition)) = (
                first.method_definition_index,
                current.method_definition_index,
            ) {
                if left_definition != right_definition {
                    return false;
                }
                continue;
            }

            if first.image_name != current.image_name
                || matches!(
                    (first.token, current.token),
                    (Some(left_token), Some(right_token)) if left_token != right_token
                )
                || !Self::same_definition_identity(&first.method(), &current.method())
            {
                return false;
            }
        }

        true
    }

    fn same_definition_identity(left: &MethodKey, right: &MethodKey) -> bool {
        SharedGenericUseFolding::method_definition_name(&left.name)
            == SharedGenericUseFolding::method_definition_name(&right.name)
            && Self::same_type_definition(&left.declaring_type, &right.declaring_type)
    }

    fn exact_instance_match(usage: &MethodKey, candidate: &MethodKey) -> bool {
        if !Self::same_definition_identity(usage, candidate) {
            return false;
        }

        let norm_usage_owner = PrintedGenericTypeKeys::normalize(usage.declaring_type.clone());
        let norm_cand_owner = PrintedGenericTypeKeys::normalize(candidate.declaring_type.clone());
        norm_usage_owner.arguments() == norm_cand_owner.arguments()
            && usage.arguments() == candidate.arguments()
    }

    fn same_type_definition(left: &TypeKey, right: &TypeKey) -> bool {
        let left_norm = PrintedGenericTypeKeys::normalize(left.clone());
        let right_norm = PrintedGenericTypeKeys::normalize(right.clone());
        TypeKey::same_definition(&left_norm, &right_norm)
    }

    /// <summary>
    /// AAPCS64 对 ≤16 字节复合类型的实参与返回用同一套分类：9–16 字节的非 HFA 值类型（Decimal、两颗引用的结构体、
    /// <c>long?</c> / <c>KeyValuePair&lt;int, string&gt;</c> 这类实参已定的泛型实例）按值占两个相邻通用寄存器。
    /// <see cref="IAbiLayoutClassifier.Classify"/> 对它们兜底成一枚指针，其后的实参与隐藏 <c>MethodInfo*</c> 就全错一格。
    /// 类型里还有没绑定的类型形参 / 完整共享占位时（共享实现按指针传）照旧。
    /// </summary>
    /// NOTE(port): 上面 doc 中的 `<summary>`/`<see>` 是 C# XML 文档字面（端口注释保留原文）。
    fn parameter_abi_type(abi: &dyn AbiLayoutClassifier, ty: &TypeConstraint) -> Aapcs64Type {
        abi.classify_parameter(ty)
    }

    /// <summary>
    /// 排寄存器用的形参类型。C++ 签名里按值传的泛型结构体名常常认不全：实参只写短名（<c>System_ValueTuple_Type__string__o</c>、
    /// <c>Unity_Collections_NativeSlice_Vertex__o</c>——Type、Vertex 在一个游戏里各有好几个），或者是没代换的 T（<c>System_Nullable_T__o</c>），
    /// 解出来是 Unknown 或光杆的泛型定义，只能按一枚指针排；9–16 字节的值本该占两个通用寄存器、>16 字节的传地址，其后的实参整排错一格
    /// （game_2 <c>Internal_TestPlanesAABB(ReadOnlySpan&lt;Plane&gt;, ref Bounds)</c> 把 span 的长度当成了 bounds 的地址，bounds 丢了）。
    /// 按记录认出的 metadata 方法定义里，同一个形参（泛型实例按记录的实参代换）是实参都已绑定的值类型时按它排。
    /// </summary>
    fn abi_shape(
        parameter: &ScriptParsedParameter,
        declared: Option<&TypeConstraint>,
    ) -> TypeConstraint {
        if Self::is_by_value_struct(&parameter.type_text)
            && !Self::is_bound_value_type(&parameter.ty)
            && declared.is_some_and(Self::is_bound_value_type)
        {
            declared.expect("declared checked above").clone()
        } else {
            parameter.ty.clone()
        }
    }

    /// <summary>
    /// 交给调用点的形参类型要和排寄存器用的（<see cref="AbiShape"/>）是同一个：C++ 签名里没代换的 <c>System_Nullable_T__o</c> 按实例代换成
    /// <c>Nullable&lt;int&gt;</c>。两边不一致时，寄存器按 8 字节的 <c>int?</c> 排了一格，降层却按「实参没绑定的 <c>Nullable&lt;T&gt;</c>」去拼两格，
    /// 把后面那格隐藏的 <c>MethodInfo*</c> 当成了第二格（g3 VoodooAnalyticsProvider：<c>AddIfNotNull&lt;int&gt;(d, "ad_count", info.AdCount)</c>
    /// 的实参成了 <c>insert(insert(default(Nullable&lt;object&gt;), 0, info.AdCount), 1, MethodInfo)</c>）。
    /// </summary>
    /// NOTE(port): C# 的 `ReferenceEquals(AbiShape(...), instantiated)` 在 Rust 里等价于
    /// 「`AbiShape` 的取值分支返回了 declared 本身」这一条件（见 `abi_shape`），故直接按同一条件判定。
    fn bound_shape(
        resolved: TypeConstraint,
        parameter: &ScriptParsedParameter,
        instantiated: Option<&TypeConstraint>,
    ) -> TypeConstraint {
        if let Some(instantiated) = instantiated
            && Self::is_by_value_struct(&parameter.type_text)
            && !Self::is_bound_value_type(&parameter.ty)
            && Self::is_bound_value_type(instantiated)
        {
            instantiated.clone()
        } else {
            resolved
        }
    }

    fn is_bound_value_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty: key, .. } if AbiTypeKeys::is_fully_bound(key)
            && !(key.arguments().is_empty() && key.name.contains('`')))
    }

    fn is_by_value_struct(cpp_type: &str) -> bool {
        let stripped = cpp_type.replace("const", "").trim().to_string();
        !stripped.contains('*') && stripped.ends_with("_o")
    }

    fn try_arguments(
        &self,
        record: &ScriptMethodRecord,
        signature: &ScriptParsedSignature,
        declared: &[TypeConstraint],
    ) -> Option<TryArgumentsOutput> {
        let mut runtime_method_stack: Option<i64> = None;
        let mut shared_generic_return_input: Option<i32> = None;
        let mut shared_generic_return_stack: Option<i64> = None;

        // NOTE(port): C# 的 `_fallback as IAbiLayoutClassifier ?? _signatures.Abi` ——
        // 前者落在 `fallback_abi` 接缝槽（见文件头），未填时用 signatures 的 Abi。
        let abi: &dyn AbiLayoutClassifier = match &self.fallback_abi {
            Some(abi) => abi.as_ref(),
            None => self.signatures.abi(),
        };

        let types: Vec<Aapcs64Type> = signature
            .parameters
            .iter()
            .enumerate()
            .map(|(index, parameter)| {
                Self::parameter_abi_type(abi, &Self::abi_shape(parameter, declared.get(index)))
            })
            .collect();

        // 寄存器用完的形参在栈上（HFA 放不进剩下的 v 寄存器时整颗上栈，之后的 HFA / 浮点也不再用 v）：按 NSAA 偏移给负下标，
        // 降层放出参区占位。以前只认全在寄存器里的签名，否则退回下面「浮点走 v、其余走 x」的猜测，sanandreas 的
        // DamageApplication(Vector3, Vector3, float, Vector3, ContactPoint, bool) 整个错位成 new Vector3(x1, …)。
        let abi_return = if call_abi::is_arm32() {
            abi.try_classify_value_type_return(&signature.return_type)
                .unwrap_or_else(Aapcs64Type::pointer)
        } else {
            Aapcs64Type::pointer()
        };
        let receiver = call_abi::receiver_input_index_for_return(
            signature.is_static,
            &types,
            &abi_return,
        );
        let (mapped, arguments) = call_abi::try_map_user_arguments_for_return(
            signature.is_static,
            &types,
            &abi_return,
        );
        let (mapped, arguments) = if mapped {
            (true, arguments)
        } else {
            call_abi::try_map_user_arguments_with_stack_for_return(
                signature.is_static,
                &types,
                &abi_return,
            )
        };

        if mapped {
            // 隐藏的 MethodInfo* 排在这些形参（和完全共享返回时的 il2cppRetVal）之后：寄存器用完时落在出参区，位移按同一份签名算。
            let returns_through_shared = self.signatures.returns_through_shared_buffer(record);
            runtime_method_stack = call_abi::runtime_method_stack_offset_for_return(
                signature.is_static,
                &types,
                returns_through_shared,
                &abi_return,
            );
            if returns_through_shared {
                shared_generic_return_input =
                    call_abi::shared_generic_return_input_index_for_return(
                        signature.is_static,
                        &types,
                        &abi_return,
                    );
                shared_generic_return_stack =
                    call_abi::shared_generic_return_stack_offset_for_return(
                        signature.is_static,
                        &types,
                        &abi_return,
                    );
            }
            return Some(TryArgumentsOutput {
                receiver,
                arguments,
                runtime_method_stack,
                shared_generic_return_input,
                shared_generic_return_stack,
            });
        }

        let mut general: i32 = if signature.is_static { 0 } else { 1 };
        let mut vector: i32 = 0;
        let mut result: Vec<i32> = Vec::new();
        for parameter in signature.parameters.iter() {
            if matches!(parameter.ty, TypeConstraint::Float { .. }) {
                if vector >= 8 {
                    return None;
                }
                result.push(8 + vector);
                vector += 1;
            } else {
                if general >= 8 {
                    return None;
                }
                result.push(general);
                general += 1;
            }
        }

        Some(TryArgumentsOutput {
            receiver,
            arguments: result,
            runtime_method_stack,
            shared_generic_return_input,
            shared_generic_return_stack,
        })
    }

    fn describe_type_constraint(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                format!(
                    "val {}{}",
                    key.full_name(),
                    if key.is_constructed() {
                        format!(
                            "<{}>",
                            key.arguments()
                                .iter()
                                .map(|argument| argument.name.as_ref())
                                .collect::<Vec<_>>()
                                .join(",")
                        )
                    } else {
                        String::new()
                    }
                )
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                format!(
                    "ref {}{}",
                    key.full_name(),
                    if key.is_constructed() {
                        format!(
                            "<{}>",
                            key.arguments()
                                .iter()
                                .map(|argument| argument.name.as_ref())
                                .collect::<Vec<_>>()
                                .join(",")
                        )
                    } else {
                        String::new()
                    }
                )
            }
            _ => ty.variant_name().to_string(),
        }
    }
}

impl ICallTargetResolver for ScriptCallTargetResolver {
    fn resolve_call(
        &self,
        method: &SsaMethod,
        operation: &SsaOperation,
    ) -> Option<ProvenFact<CallTargetBinding>> {
        let address = operation
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("target"))
            .and_then(|text| try_address(text));
        let Some(address) = address else {
            return self.fallback.resolve_call(method, operation);
        };

        // 解析优先级：精确 script.json 入口 / 多记录共享泛型或 ICF 按 MethodInfo* 消歧 / 4 字节分支 thunk > _fallback（PLT 数学函数 / metadata 事实）> 跨编译单元副本匹配。
        // 避免副本匹配抢在已识别的 PLT / 元数据目标之前误绑。
        let record = match self.try_direct_record(method, operation, address) {
            Some(record) => record,
            None => {
                if let Some(direct_fallback) = self.fallback.resolve_call(method, operation) {
                    return Some(direct_fallback);
                }

                let clones = self.method_clones.as_ref()?;
                let resolved = clones.try_resolve(address)?;
                if let Some(check) = &self.is_accessible_clone
                    && !check(&method.method.declaring_type.assembly, &resolved)
                {
                    return None;
                }
                resolved
            }
        };
        let record_method = record.method();

        let Some((signature, proof)) = self.signatures.try_get_call_signature(&record) else {
            return self.fallback.resolve_call(method, operation);
        };
        let instantiated = self.signatures.declared_parameters(&record, &signature);
        let Some(args) = self.try_arguments(&record, &signature, &instantiated) else {
            return self.fallback.resolve_call(method, operation);
        };
        let TryArgumentsOutput {
            receiver,
            arguments,
            runtime_method_stack,
            shared_generic_return_input,
            shared_generic_return_stack,
        } = args;

        // 经 branchThunk / methodClones 映回规范入口时，按规范地址查 metadata，
        // 才能拿回 out/ref 方向、枚举、char、T* 元素类型等托管形参事实（否则 _fallback 按克隆地址查不到）。
        let metadata_operation: std::borrow::Cow<'_, SsaOperation> =
            if record.address != address && operation.attributes.is_some() {
                let mut cloned = operation.clone();
                if let Some(attributes) = cloned.attributes.as_deref() {
                    let mut attributes = attributes.clone();
                    attributes.insert(
                        Arc::from("target"),
                        Arc::from(format!("0x{:X}", record.address)),
                    );
                    cloned.attributes = Some(Arc::new(attributes));
                }
                std::borrow::Cow::Owned(cloned)
            } else {
                std::borrow::Cow::Borrowed(operation)
            };
        let mut metadata = self.fallback.resolve_call(method, &metadata_operation);
        // 当地址发生 ICF 碰撞（如 SqlInt32..ctor 与 Nullable<int>..ctor 共址）且我们已按 MethodInfo* 选中了与
        // metadata 按地址返回不同的方法定义时，不可把另一个 ICF 碰撞方的 metadata 形参/返回类型混进来。
        if let Some(meta) = &metadata
            && let Some(meta_method) = &meta.value.method
            && !Self::same_definition_identity(meta_method, &record_method)
        {
            metadata = None;
        }
        let declared: Vec<TypeConstraint> = metadata
            .as_ref()
            .map(|meta| meta.value.parameter_types.iter().cloned().collect())
            .unwrap_or_default();

        if khymics_passes::cached_env!("IL2CPP_TRACE_CALLSIG") == Some("1") {
            eprintln!(
                "[callsig] {} 形参 [{}] 实例 [{}] metadata [{}]",
                record_method,
                signature
                    .parameters
                    .iter()
                    .map(|parameter| format!(
                        "{} → {}",
                        parameter.type_text,
                        Self::describe_type_constraint(&parameter.ty)
                    ))
                    .collect::<Vec<_>>()
                    .join(" | "),
                instantiated
                    .iter()
                    .map(Self::describe_type_constraint)
                    .collect::<Vec<_>>()
                    .join(" | "),
                declared
                    .iter()
                    .map(Self::describe_type_constraint)
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
        }

        // 泛型实例的 C++ 签名把枚举也写成 Il2CppObject*，按地址解出的调用不一定带得回来：记录认得出的方法定义里这一格是枚举（<c>NativeArray&lt;T&gt;(T[], Allocator)</c>）。
        let enums = self
            .signatures
            .declared_enum_parameters(&record, &signature);
        let mut bound_parameters: Vec<TypeConstraint> =
            Vec::with_capacity(signature.parameters.len());
        for index in 0..signature.parameters.len() {
            let parameter = &signature.parameters[index];
            let preferred_metadata: Option<TypeConstraint> = if index < enums.len()
                && matches!(enums[index], TypeConstraint::ManagedValue { .. })
                && (index >= declared.len()
                    || matches!(
                        declared[index],
                        TypeConstraint::Unknown { .. }
                            | TypeConstraint::ManagedReference { ty: None, .. }
                    )) {
                Some(enums[index].clone())
            } else if index < declared.len() {
                Some(declared[index].clone())
            } else {
                None
            };
            bound_parameters.push(Self::bound_shape(
                ScriptSignatureTypeModel::preferred(parameter.ty.clone(), preferred_metadata),
                parameter,
                instantiated.get(index),
            ));
        }

        let is_fully_shared_callee =
            FullySharedGenericAbi::is_fully_shared_generic_method(&record_method)
                || metadata
                    .as_ref()
                    .is_some_and(|meta| meta.value.is_fully_shared_callee);
        let mut shared_generic_pointer_param_mask: u64 = metadata
            .as_ref()
            .map(|meta| meta.value.shared_generic_pointer_param_mask)
            .unwrap_or(0);
        if is_fully_shared_callee && metadata.is_none() && shared_generic_pointer_param_mask == 0 {
            // NOTE(port): C# 的 `_signatures.Abi as IInstanceFieldLookup` ——接缝槽见文件头。
            let field_lookup: Option<&dyn IInstanceFieldLookup> = self
                .field_lookup
                .as_deref()
                .map(|lookup| lookup as &dyn IInstanceFieldLookup);
            let mask_count = bound_parameters.len().min(64);
            for p_idx in 0..mask_count {
                let p_type = &bound_parameters[p_idx];
                let condition = match p_type {
                    TypeConstraint::ManagedByRef { .. } => false,
                    TypeConstraint::ManagedReference {
                        ty: Some(r_key), ..
                    } => {
                        FullySharedGenericAbi::is_fully_shared_generic_type(r_key)
                            || (SharedGenericUseFolding::is_type_parameter(r_key)
                                && FullySharedGenericAbi::layout_varies_with_shared_lookup(
                                    r_key,
                                    field_lookup,
                                    Some(&record_method.declaring_type),
                                ))
                    }
                    TypeConstraint::ManagedValue { ty: v_key, .. } => {
                        FullySharedGenericAbi::layout_varies_with_shared_lookup(
                            v_key,
                            field_lookup,
                            Some(&record_method.declaring_type),
                        )
                    }
                    _ => false,
                };
                if condition {
                    shared_generic_pointer_param_mask |= 1u64 << p_idx;
                }
            }
        }

        let metadata_return_type: Option<TypeConstraint> = metadata
            .as_ref()
            .and_then(|meta| meta.value.return_type.clone());
        let preferred_return_metadata: Option<TypeConstraint> = match &metadata_return_type {
            Some(return_type)
                if !matches!(
                    return_type,
                    TypeConstraint::Unknown { .. }
                        | TypeConstraint::ManagedReference { ty: None, .. }
                ) =>
            {
                Some(return_type.clone())
            }
            _ => self
                .signatures
                .declared_enum_return(&record)
                .or_else(|| metadata_return_type.clone()),
        };

        let mut binding = CallTargetBinding::new(
            Some(record_method.clone()),
            record_method.name.clone(),
            CallDispatch::Direct,
            receiver,
            Arc::from(arguments),
        );
        binding.return_type = Some(ScriptSignatureTypeModel::preferred(
            signature.return_type.clone(),
            preferred_return_metadata,
        ));
        binding.parameter_types = Arc::from(bound_parameters);
        binding.runtime_method_stack_offset = runtime_method_stack;
        binding.shared_generic_return_input_index = shared_generic_return_input;
        binding.shared_generic_return_stack_offset = shared_generic_return_stack;
        binding.is_fully_shared_callee = is_fully_shared_callee;
        binding.shared_generic_pointer_param_mask = shared_generic_pointer_param_mask;

        Some(ProvenFact::new(
            binding,
            EvidenceConfidence::Fact,
            operation.evidence.union(&proof),
        ))
    }
}

fn try_address(value: &str) -> Option<u64> {
    let text = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(text, 16).ok()
}
