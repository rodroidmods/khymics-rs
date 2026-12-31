//! Port of `Khymics.Decompiler/Semantics/SharedGenericUseFolding.cs`（入口与谓词库）。
//!
//! `Apply` 精化主体（`TryRefine`、LINQ 见证、Unity 查询见证、集合构造收拢等）见文件后半
//! 第二个 impl 块；谓词助手（`IsTypeParameter`、`IsSystemObject`、`IsOpenType`、
//! `IsErasedResult`、`IsEnumerableLike`、`IsCollectionElementMethod`、
//! `IsSequenceReturningQuery`、`EnumerableOf`、`StripSharedSuffix`、
//! `MethodDefinitionName`、`ConcreteWitness` 等）逐字移植于首块。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext;

use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::shared_generic_placeholders;

#[derive(Clone, Debug)]
pub struct SharedGenericUseFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl SharedGenericUseFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct SharedGenericUseFolding;

impl SharedGenericUseFolding {
    pub fn apply(method: SemanticMethod) -> SharedGenericUseFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::ERASED_OR_SHARED) {
            return SharedGenericUseFoldingResult {
                method,
                folded: 0,
            };
        }
        Self::apply_full(method)
    }

    pub fn is_type_parameter(ty: &TypeKey) -> bool {
        super::fully_shared_generic_abi::is_type_parameter(ty)
    }

    pub fn is_system_object(ty: &TypeKey) -> bool {
        ty.name.as_ref() == "Object" && ty.namespace.as_ref() == "System"
    }

    pub fn is_unity_object(ty: &TypeKey) -> bool {
        ty.name.as_ref() == "Object" && ty.namespace.as_ref() == "UnityEngine"
    }

    pub fn has_open_generic_argument(ty: &TypeKey) -> bool {
        ty.is_constructed()
            && ty.arguments().iter().any(|argument| {
                Self::is_system_object(argument) || Self::is_type_parameter(argument)
            })
    }

    pub fn replace_open_argument(ty: &TypeKey, replacement: &TypeKey) -> TypeKey {
        TypeKey::with_generic_arguments(
            ty.assembly.clone(),
            ty.namespace.clone(),
            ty.name.clone(),
            Arc::from(
                ty.arguments()
                    .iter()
                    .map(|argument| {
                        if Self::is_system_object(argument) || Self::is_type_parameter(argument) {
                            replacement.clone()
                        } else {
                            argument.clone()
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
        )
    }

    fn open_argument_count(ty: &TypeKey) -> usize {
        ty.arguments()
            .iter()
            .filter(|argument| {
                Self::is_system_object(argument) || Self::is_type_parameter(argument)
            })
            .count()
    }

    /// 共享实现说不出具体类型的返回：未知、object、类型形参、完全共享占位，或实参里还带着这些的构造类型。
    pub fn is_open_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_system_object(key)
                    || Self::is_type_parameter(key)
                    || super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(key)
                    || FullySharedGenericAbi::is_fully_shared_generic_type(key)
                    || Self::has_open_generic_argument(key)
            }
            TypeConstraint::ManagedValue { ty: val_key, .. } => {
                Self::is_type_parameter(val_key)
                    || super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(val_key)
                    || FullySharedGenericAbi::is_fully_shared_generic_type(val_key)
                    || Self::has_open_generic_argument(val_key)
            }
            _ => false,
        }
    }

    /// 按隐藏 MethodInfo 证出的实例代换之后还是擦除的形状（未知、object、完全共享占位、构造实参里还有它们）。
    /// 类型形参不算：完全共享的 RGCTX 里实例化在调用方自己的 T 上。
    pub fn is_erased_result(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. }
            | TypeConstraint::Conflict { .. }
            | TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Self::holds_object(reference),
            TypeConstraint::ManagedValue { ty: value, .. } => Self::holds_object(value),
            _ => false,
        }
    }

    fn holds_object(key: &TypeKey) -> bool {
        if Self::is_system_object(key)
            || FullySharedGenericAbi::is_fully_shared_generic_type(key)
            || shared_generic_placeholders::enum_underlying(key).is_some()
        {
            return true;
        }
        // `T[]` 共享成 `object[]` / `Int32Enum[]` / `__Il2CppFullySharedGenericType[]`：数组看元素。
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            if key.name.len() > suffix.len() {
                let element = TypeKey::with_generic_arguments(
                    key.assembly.clone(),
                    key.namespace.clone(),
                    Arc::from(&key.name[..key.name.len() - suffix.len()]),
                    key.generic_arguments.clone(),
                );
                if Self::holds_object(&element) {
                    return true;
                }
            }
        }
        key.arguments().iter().any(Self::holds_object)
    }

    pub fn may_hold_shared_argument(ty: &TypeConstraint) -> bool {
        if Self::is_open_type(ty) {
            return true;
        }
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::holds_shared_argument(key, 0)
            }
            TypeConstraint::ManagedValue { ty: value, .. } => Self::holds_shared_argument(value, 0),
            TypeConstraint::Enum {
                ty: enumeration, ..
            } => Self::holds_shared_argument(enumeration, 0),
            _ => false,
        }
    }

    // 枚举按底层整数共享成 `Int32Enum` 一族，完全共享占位为 `__Il2CppFullySharedGenericType` 一族：均只说明这段代码是共用的。
    fn holds_shared_argument(key: &TypeKey, depth: i32) -> bool {
        if Self::is_system_object(key)
            || FullySharedGenericAbi::is_fully_shared_generic_type(key)
            || shared_generic_placeholders::enum_underlying(key).is_some()
            || super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(key)
        {
            return true;
        }
        // 没解出实参的泛型定义（降层只认出 IEnumerable`1）：实参是什么不知道，可能就是 T。
        if !key.is_constructed() && key.name.contains('`') {
            return true;
        }
        if depth < 8 {
            let rank = ManagedArrayType::rank_of_name(&key.name);
            if rank >= 1 {
                let suffix = ManagedArrayType::rank_suffix(rank);
                if key.name.len() > suffix.len() {
                    let element = TypeKey::with_generic_arguments(
                        key.assembly.clone(),
                        key.namespace.clone(),
                        Arc::from(&key.name[..key.name.len() - suffix.len()]),
                        key.generic_arguments.clone(),
                    );
                    if Self::holds_shared_argument(&element, depth + 1) {
                        return true;
                    }
                }
            }
            if key
                .arguments()
                .iter()
                .any(|argument| Self::holds_shared_argument(argument, depth + 1))
            {
                return true;
            }
        }
        false
    }

    /// 键的名字写着一个泛型方法实例：共享后缀（`_object` / `<object>`），或以 `<实参>` 收尾。
    fn names_generic_instance(name: &str) -> bool {
        Self::strip_shared_suffix(name) != name
            || (name.ends_with('>') && name.find('<').is_some_and(|index| index > 0))
    }

    pub fn strip_shared_suffix(name: &str) -> String {
        if name.ends_with("<object>") && name.len() > 8 {
            return name[..name.len() - 8].to_string();
        }
        if name.ends_with("_object_") && name.len() > 8 {
            return name[..name.len() - 8].to_string();
        }
        if name.ends_with("_object") && name.len() > 7 {
            return name[..name.len() - 7].to_string();
        }
        name.to_string()
    }

    /// 方法的定义名：去掉末尾的实例化实参表与反引号 arity。判断两处说的是不是同一个泛型方法定义时只比这个名字。
    pub fn method_definition_name(name: &str) -> String {
        let mut trimmed = Self::strip_shared_suffix(name);
        if trimmed.ends_with('>') {
            let bytes = trimmed.as_bytes();
            let mut depth = 0i32;
            let mut index = bytes.len().saturating_sub(1);
            loop {
                match bytes[index] {
                    b'>' => depth += 1,
                    b'<' => depth -= 1,
                    _ => {}
                }
                if depth == 0 && index > 0 {
                    trimmed = trimmed[..index].to_string();
                    break;
                }
                if index == 0 {
                    break;
                }
                index -= 1;
            }
        }
        let tick = trimmed.rfind('`');
        match tick {
            Some(tick)
                if tick > 0
                    && tick + 1 < trimmed.len()
                    && trimmed[tick + 1..].bytes().all(|b| b.is_ascii_digit()) =>
            {
                trimmed[..tick].to_string()
            }
            _ => trimmed,
        }
    }

    pub fn has_shared_object_suffix(name: Option<&str>) -> bool {
        match name {
            Some(name) if !name.is_empty() => {
                name.ends_with("<object>")
                    || name.ends_with("_object_")
                    || name.ends_with("_object")
            }
            _ => false,
        }
    }

    pub fn is_collection_element_method(name: &str) -> bool {
        let stem = match name.rfind('.') {
            Some(last) => &name[last + 1..],
            None => name,
        };
        let stem = match stem.find('`') {
            Some(tick) => &stem[..tick],
            None => stem,
        };
        matches!(
            stem,
            "Find"
                | "FindLast"
                | "First"
                | "FirstOrDefault"
                | "Last"
                | "LastOrDefault"
                | "Single"
                | "SingleOrDefault"
                | "ElementAt"
                | "get_Item"
        )
    }

    pub fn is_enumerable_like(ty: &TypeKey) -> bool {
        let stem = match ty.name.find('`') {
            Some(tick) => &ty.name[..tick],
            None => &ty.name,
        };
        matches!(
            stem,
            "List"
                | "IEnumerable"
                | "IList"
                | "ICollection"
                | "IReadOnlyList"
                | "IReadOnlyCollection"
                | "HashSet"
                | "IQueryable"
        )
    }

    pub fn is_sequence_returning_query(name: Option<&str>) -> bool {
        let name = Self::strip_shared_suffix(name.unwrap_or(""));
        matches!(
            name.as_str(),
            "Where"
                | "Select"
                | "SelectMany"
                | "Take"
                | "Skip"
                | "Distinct"
                | "Concat"
                | "Cast"
                | "OfType"
                | "Reverse"
                | "DefaultIfEmpty"
                | "AsEnumerable"
                | "Append"
                | "Prepend"
                | "Union"
                | "Intersect"
                | "Except"
                | "SkipWhile"
                | "TakeWhile"
                | "OrderBy"
                | "OrderByDescending"
                | "ThenBy"
                | "ThenByDescending"
        )
    }

    pub fn enumerable_of(element: TypeKey) -> TypeKey {
        TypeKey::with_generic_arguments(
            "mscorlib.dll",
            "System.Collections.Generic",
            "IEnumerable`1",
            Arc::from(vec![element]),
        )
    }

    pub fn is_array_returning_query(name: Option<&str>) -> bool {
        let name = Self::strip_shared_suffix(name.unwrap_or(""));
        matches!(
            name.as_str(),
            "GetComponents"
                | "GetComponentsInChildren"
                | "GetComponentsInParent"
                | "FindObjectsOfType"
                | "FindObjectsByType"
        )
    }

    pub fn concrete_witness(ty: Option<&TypeKey>) -> Option<TypeKey> {
        let key = ty?;
        if key.name.is_empty()
            // Open generic parameters are not witnesses. Treating `T` as a
            // concrete type lets a shared-generic fallback close an interface
            // as IEnumerable<T>, which then poisons get_Current/field typing
            // and leaves an Unknown local in otherwise recoverable code.
            || Self::is_type_parameter(key)
            // A backtick definition without arguments is equally open.
            || (key.name.contains('`') && key.arguments().is_empty())
            || Self::is_system_object(key)
            || Self::is_unity_object(key)
        {
            return None;
        }
        Some(key.clone())
    }

    /// Unity 把 `GetComponents<T>` 收成共享实例 `GetComponents<object>` 或干脆不带 method inst。
    /// 名字仍是那次查询，T 只能从使用点恢复。
    pub fn is_open_generic_query(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let name = Self::strip_shared_suffix(
            method
                .as_ref()
                .map(|m| m.name.as_ref())
                .unwrap_or_else(|| display_name.as_ref()),
        );
        Self::is_generic_query_name(&name)
            && !Self::has_concrete_method_argument(expression)
            && Self::is_query_arity(arguments)
    }

    fn is_generic_query_name(name: &str) -> bool {
        matches!(
            name,
            "GetComponent"
                | "GetComponents"
                | "GetComponentInChildren"
                | "GetComponentsInChildren"
                | "GetComponentInParent"
                | "GetComponentsInParent"
                | "AddComponent"
                | "FindObjectOfType"
                | "FindObjectsOfType"
                | "FindObjectsByType"
                | "FindFirstObjectByType"
                | "FindAnyObjectByType"
        )
    }

    fn is_query_arity(arguments: &[SemanticExpression]) -> bool {
        arguments.is_empty() || (arguments.len() == 1 && Self::is_inactive_flag(&arguments[0]))
    }

    fn is_inactive_flag(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Bool(_),
                ..
            }
        ) || matches!(&expression.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
                && matches!(
                    expression.kind,
                    SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::I8(_)
                            | khymics_core::ir::ConstValue::I16(_)
                            | khymics_core::ir::ConstValue::I32(_)
                            | khymics_core::ir::ConstValue::I64(_)
                            | khymics_core::ir::ConstValue::U8(_)
                            | khymics_core::ir::ConstValue::U16(_)
                            | khymics_core::ir::ConstValue::U32(_)
                            | khymics_core::ir::ConstValue::U64(_),
                        ..
                    }
                )
                && matches!(expression.ty, TypeConstraint::Integer { .. })
    }

    pub fn has_concrete_method_argument(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &expression.kind
        else {
            return false;
        };
        method.is_constructed()
            && method
                .arguments()
                .iter()
                .any(|argument| Self::concrete_witness(Some(argument)).is_some())
    }

    /// 方法实例恰好一个实参、而且是类型形参：隐藏 `MethodInfo*` 写明的、实例化在调用方类型形参上的那个 T。
    fn stated_type_parameter(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &expression.kind
        else {
            return None;
        };
        if method.arguments().len() == 1 && Self::is_type_parameter(&method.arguments()[0]) {
            Some(method.arguments()[0].clone())
        } else {
            None
        }
    }

    pub fn try_close_container(
        ty: &TypeConstraint,
        argument: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let closed_argument = Self::concrete_witness(Some(argument))?;
        let TypeConstraint::ManagedReference { ty: Some(key), .. } = ty else {
            return None;
        };
        // 返回就是 T 本身（T GetTimerData<T>(T p, ..) → T 是 TimerData<T>）：不闭合。
        if key == &closed_argument {
            return None;
        }
        if Self::has_open_generic_argument(key) && Self::open_argument_count(key) == 1 {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(Self::replace_open_argument(key, &closed_argument)),
                evidence: evidence.clone(),
            });
        }
        if !key.is_constructed() && Self::is_enumerable_like(key) {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(TypeKey::with_generic_arguments(
                    key.assembly.clone(),
                    key.namespace.clone(),
                    key.name.clone(),
                    Arc::from(vec![closed_argument]),
                )),
                evidence: evidence.clone(),
            });
        }
        None
    }

    pub fn is_shared_object_instantiation(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return false;
        };
        // MethodInfo 已带上 T 时，名字里的 `<object>` 只是共享入口印记，不算共享实例化。
        if Self::has_concrete_method_argument(expression) {
            return false;
        }
        if Self::has_shared_object_suffix(method.as_ref().map(|m| m.name.as_ref()))
            || Self::has_shared_object_suffix(Some(display_name.as_ref()))
        {
            return true;
        }
        method.as_ref().is_some_and(|method| {
            method.is_constructed()
                && !method.arguments().is_empty()
                && method.arguments().iter().all(Self::is_system_object)
        })
    }

    /// `GetRecords<Country_Record>` / `Foo<T>` 名字里的单实参。object / T 不是证据。
    pub fn try_parse_single_type_argument(name: Option<&str>) -> Option<TypeKey> {
        let name = name.filter(|n| !n.is_empty())?;
        let open = name.rfind('<')?;
        let close = name.rfind('>')?;
        if close <= open + 1 {
            return None;
        }
        let inner = &name[open + 1..close];
        if inner.contains(',') || matches!(inner, "object" | "Object" | "T" | "T1" | "T2") {
            return None;
        }
        let (ns, type_name) = match inner.rfind('.') {
            Some(dot) => (&inner[..dot], &inner[dot + 1..]),
            None => ("", inner),
        };
        if type_name.is_empty() {
            return None;
        }
        Self::concrete_witness(Some(&TypeKey::new("", ns, type_name)))
    }

    #[allow(dead_code)]
    fn _marker(_evidence: &EvidenceSet) {}
}

// ---------------------------------------------------------------------------
// Apply 主体（C# `Apply` / `CollectWitnesses` / `Rewrite` / `TryRefine` 等）
// ---------------------------------------------------------------------------

type SgDefinitions = indexmap::IndexMap<i32, std::sync::Arc<SemanticExpression>>;

impl SharedGenericUseFolding {
    fn apply_full(method: SemanticMethod) -> SharedGenericUseFoldingResult {
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
        let witnesses = Self::collect_witnesses(&method, &definitions);
        let enclosing = method.method.clone();
        let folded = std::cell::Cell::new(0i32);
        let mut rewritten: indexmap::IndexMap<i32, khymics_core::ir::SemanticBlock> =
            indexmap::IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(
                    statement,
                    &definitions,
                    &witnesses,
                    &enclosing,
                    &folded,
                );
                // C# `Statement with { ... }` always yields a fresh record for these kinds, and
                // `ReferenceEquals(next, statement)` is false for them; it never deep-compares
                // expression trees. Rust's `SemanticStatement: PartialEq` is structural — comparing
                // every statement's full expression tree was a huge hidden cost.
                let rewritten_kind = matches!(
                    &statement.kind,
                    khymics_core::ir::SemanticStatementKind::Assign { .. }
                        | khymics_core::ir::SemanticStatementKind::Expression { .. }
                        | khymics_core::ir::SemanticStatementKind::Return { value: Some(_), .. }
                        | khymics_core::ir::SemanticStatementKind::Throw { .. }
                        | khymics_core::ir::SemanticStatementKind::ConditionalBranch { .. }
                        | khymics_core::ir::SemanticStatementKind::StoreIntrinsic { .. }
                );
                if rewritten_kind {
                    changed = true;
                }
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    khymics_core::ir::SemanticBlock::with_exception_successors(
                        block.id,
                        std::sync::Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded.get() == 0 {
            SharedGenericUseFoldingResult::new(method, 0)
        } else {
            SharedGenericUseFoldingResult::new(
                super::semantic_reachability::SemanticReachability::keep_reachable(
                    &method, &rewritten,
                ),
                folded.get(),
            )
        }
    }

    fn managed_type(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    fn collect_witnesses(
        method: &SemanticMethod,
        definitions: &SgDefinitions,
    ) -> std::collections::HashMap<i32, TypeKey> {
        use khymics_core::ir::{SemanticExpressionKind, SemanticStatementKind};
        let mut writes: std::collections::HashMap<i32, Vec<std::sync::Arc<SemanticExpression>>> =
            std::collections::HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    writes.entry(*id).or_default().push(value.clone());
                }
            }
        }

        let mut from_locals: std::collections::HashMap<i32, Option<TypeKey>> =
            std::collections::HashMap::new();
        let mut from_fields: std::collections::HashMap<i32, Option<TypeKey>> =
            std::collections::HashMap::new();
        let mut from_calls: std::collections::HashMap<i32, Option<TypeKey>> =
            std::collections::HashMap::new();
        let mut from_predicates: std::collections::HashMap<i32, Option<TypeKey>> =
            std::collections::HashMap::new();

        // Delegate predicates: lambda parameter types are TSource witnesses.
        for (id, values) in &writes {
            for value in values {
                for lambda_node in khymics_core::ir::SemanticExpressionWalk::all(Some(value)) {
                    let SemanticExpressionKind::Lambda {
                        parameters, body, ..
                    } = &lambda_node.kind
                    else {
                        continue;
                    };
                    if parameters.len() != 1 {
                        continue;
                    }
                    let mut predicate_type =
                        Self::concrete_witness(Self::managed_type(&parameters[0].ty).as_ref());
                    if predicate_type.is_none() {
                        // Delegate signatures can be erased to Func`2<object,bool>;
                        // a field read through the parameter still carries the exact declaring type.
                        predicate_type = None;
                        for statement in body.iter() {
                            for node in
                                khymics_core::ir::SemanticExpressionWalk::all_statement(statement)
                            {
                                if let SemanticExpressionKind::Field {
                                    key,
                                    receiver: Some(receiver),
                                    ..
                                } = &node.kind
                                    && let SemanticExpressionKind::Parameter { index, .. } =
                                        &receiver.kind
                                    && *index
                                        == match &parameters[0].kind {
                                            SemanticExpressionKind::Parameter { index, .. } => {
                                                *index
                                            }
                                            _ => i32::MIN,
                                        }
                                    && let Some(concrete) =
                                        Self::concrete_witness(Some(&key.declaring_type))
                                {
                                    predicate_type = Some(concrete);
                                    break;
                                }
                            }
                            if predicate_type.is_some() {
                                break;
                            }
                        }
                    }
                    if let Some(concrete) = predicate_type {
                        Self::record(&mut from_predicates, *id, concrete);
                    }
                }
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in khymics_core::ir::SemanticExpressionWalk::all_statement(statement)
                {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(typed_values) = writes.get(id)
                        && !typed_values.is_empty()
                        && typed_values
                            .iter()
                            .all(|v| Self::is_shared_object_instantiation(v))
                        && let Some(local_type) =
                            Self::concrete_witness(Self::managed_type(&expression.ty).as_ref())
                    {
                        Self::record(&mut from_locals, *id, local_type);
                    }

                    if let SemanticExpressionKind::Call {
                        method: Some(callee),
                        receiver: Some(receiver_arc),
                        ..
                    } = &expression.kind
                        && let SemanticExpressionKind::Local { id: local_id, .. } =
                            &receiver_arc.kind
                        && let Some(call_values) = writes.get(local_id)
                        && !call_values.is_empty()
                        && call_values
                            .iter()
                            .all(|v| Self::is_shared_object_instantiation(v))
                        && let Some(call_type) =
                            Self::concrete_witness(Some(&callee.declaring_type))
                    {
                        Self::record(&mut from_calls, *local_id, call_type);
                    }

                    // 共享结果当作某次调用的实参：形参类型就是 T。
                    if let SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } = &expression.kind
                        && !arguments.is_empty()
                        && !parameter_types.is_empty()
                    {
                        let count = arguments.len().min(parameter_types.len());
                        for index in 0..count {
                            let argument = &arguments[index];
                            let SemanticExpressionKind::Local {
                                id: argument_id, ..
                            } = &argument.kind
                            else {
                                continue;
                            };
                            let Some(argument_values) = writes.get(argument_id) else {
                                continue;
                            };
                            if argument_values.is_empty()
                                || !argument_values
                                    .iter()
                                    .all(|v| Self::is_refinable_shared_query(v))
                            {
                                continue;
                            }
                            let SemanticExpressionKind::Call { .. } = &argument_values[0].kind
                            else {
                                continue;
                            };
                            let shared_call = argument_values[0].clone();
                            if let Some(argument_type) = Self::refine_from_storage_constraint(
                                &parameter_types[index],
                                &shared_call,
                            ) {
                                Self::record(&mut from_calls, *argument_id, argument_type);
                            }
                        }
                    }

                    // new List<T>(GetComponents())：T 在构造类型上。
                    if let SemanticExpressionKind::NewObject {
                        object_type,
                        arguments,
                        ..
                    } = &expression.kind
                        && object_type.arguments().len() == 1
                        && let Some(constructed) =
                            Self::concrete_witness(Some(&object_type.arguments()[0]))
                    {
                        for argument in arguments.iter() {
                            let SemanticExpressionKind::Local {
                                id: constructed_id, ..
                            } = &argument.kind
                            else {
                                continue;
                            };
                            let Some(constructed_values) = writes.get(constructed_id) else {
                                continue;
                            };
                            if constructed_values.is_empty()
                                || !constructed_values
                                    .iter()
                                    .all(|v| Self::is_refinable_shared_query(v))
                            {
                                continue;
                            }
                            Self::record(&mut from_calls, *constructed_id, constructed.clone());
                        }
                    }
                }

                // GetComponent<object>() 存进 CanvasGroup 字段：字段声明类型就是 T。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Field { .. })
                    && let SemanticExpressionKind::Local { id: stored_id, .. } = &value.kind
                    && let Some(stored_values) = writes.get(stored_id)
                    && !stored_values.is_empty()
                    && stored_values
                        .iter()
                        .all(|v| Self::is_refinable_shared_query(v))
                    && matches!(stored_values[0].kind, SemanticExpressionKind::Call { .. })
                    && let Some(stored_type) =
                        Self::refine_from_storage_constraint(&target.ty, &stored_values[0])
                {
                    Self::record(&mut from_fields, *stored_id, stored_type);
                }

                // RVButton = GetComponentsInChildren()[i]：查询结果还在局部里，T 在字段上。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Field { .. })
                {
                    for query_local in Self::query_locals(value, &writes, definitions) {
                        if let Some(query_values) = writes.get(&query_local)
                            && !query_values.is_empty()
                            && matches!(query_values[0].kind, SemanticExpressionKind::Call { .. })
                            && let Some(element_type) =
                                Self::refine_from_storage_constraint(&target.ty, &query_values[0])
                        {
                            Self::record(&mut from_fields, query_local, element_type);
                        }
                    }
                }
            }
        }

        let mut merged: std::collections::HashMap<i32, TypeKey> = std::collections::HashMap::new();
        let mut ids: Vec<i32> = Vec::new();
        for source in [&from_locals, &from_fields, &from_calls, &from_predicates] {
            for id in source.keys() {
                if !ids.contains(id) {
                    ids.push(*id);
                }
            }
        }
        for id in ids {
            if let Some(Some(local_type)) = from_locals.get(&id) {
                merged.insert(id, local_type.clone());
            } else if let Some(Some(field_type)) = from_fields.get(&id) {
                merged.insert(id, field_type.clone());
            } else if let Some(Some(call_type)) = from_calls.get(&id) {
                merged.insert(id, call_type.clone());
            } else if let Some(Some(predicate_type)) = from_predicates.get(&id) {
                merged.insert(id, predicate_type.clone());
            }
        }
        merged
    }

    fn record(found: &mut std::collections::HashMap<i32, Option<TypeKey>>, id: i32, ty: TypeKey) {
        match found.get(&id) {
            None => {
                found.insert(id, Some(ty));
            }
            Some(Some(existing)) => {
                if !TypeKey::same_definition(existing, &ty) {
                    found.insert(id, None);
                }
            }
            Some(None) => {}
        }
    }

    /// 表达式里出现的、定义式是一次共享查询的局部。
    fn query_locals(
        expression: &Arc<SemanticExpression>,
        writes: &std::collections::HashMap<i32, Vec<Arc<SemanticExpression>>>,
        definitions: &SgDefinitions,
    ) -> Vec<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<Arc<SemanticExpression>> = vec![expression.clone()];
        let mut result = Vec::new();
        while let Some(current) = pending.pop() {
            for node in khymics_core::ir::SemanticExpressionWalk::all(Some(&current)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && seen.insert(*id)
                {
                    if let Some(values) = writes.get(id)
                        && !values.is_empty()
                        && values.iter().all(|v| Self::is_refinable_shared_query(v))
                    {
                        result.push(*id);
                    }
                    if let Some(defined) = definitions.get(id) {
                        pending.push(defined.clone());
                    }
                }
            }
        }
        result
    }

    pub fn share_joined_uses(
        ids: &[i32],
        uses: &mut std::collections::HashMap<i32, TypeKey>,
        share_from: Option<&std::collections::HashMap<i32, TypeKey>>,
        leave_untouched: Option<&HashSet<i32>>,
    ) {
        let source = share_from.unwrap_or(uses);
        let mut joined: Option<TypeKey> = None;
        for id in ids {
            let Some(ty) = source.get(id) else {
                continue;
            };
            match &joined {
                None => joined = Some(ty.clone()),
                Some(existing) => {
                    if !TypeKey::same_definition(existing, ty) {
                        return;
                    }
                }
            }
        }
        let Some(joined) = joined else {
            return;
        };
        for id in ids {
            if leave_untouched.is_some_and(|set| set.contains(id))
                && (share_from.is_none() || !share_from.unwrap().contains_key(id))
            {
                continue;
            }
            if let Some(existing) = uses.get(id)
                && !TypeKey::same_definition(existing, &joined)
            {
                continue;
            }
            uses.insert(*id, joined.clone());
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &SgDefinitions,
        witnesses: &std::collections::HashMap<i32, TypeKey>,
        enclosing: &MethodKey,
        folded: &std::cell::Cell<i32>,
    ) -> SemanticStatement {
        use khymics_core::ir::SemanticStatementKind;
        let rebuild = |kind: SemanticStatementKind| SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                rebuild(SemanticStatementKind::Assign {
                    target: Self::rewrite_expression(
                        target,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                    value: Self::rewrite_expression(
                        value,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => Some(*id),
                            _ => None,
                        },
                        Self::managed_type(&target.ty),
                    ),
                })
            }
            SemanticStatementKind::Expression { value } => {
                rebuild(SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(
                        value,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                })
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                rebuild(SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(
                        value,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    )),
                })
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => rebuild(SemanticStatementKind::Throw {
                value: Self::rewrite_expression(
                    value,
                    definitions,
                    witnesses,
                    enclosing,
                    None,
                    folded,
                    None,
                    None,
                ),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            }),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => rebuild(SemanticStatementKind::ConditionalBranch {
                condition: Self::rewrite_expression(
                    condition,
                    definitions,
                    witnesses,
                    enclosing,
                    None,
                    folded,
                    None,
                    None,
                ),
                true_block: *true_block,
                false_block: *false_block,
            }),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => rebuild(SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Self::rewrite_all(arguments, definitions, witnesses, enclosing, folded),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            }),
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        definitions: &SgDefinitions,
        witnesses: &std::collections::HashMap<i32, TypeKey>,
        enclosing: &MethodKey,
        folded: &std::cell::Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    let arc = Arc::new(expression.clone());
                    (*Self::rewrite_expression(
                        &arc,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ))
                    .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
        witnesses: &std::collections::HashMap<i32, TypeKey>,
        enclosing: &MethodKey,
        receiver_use: Option<TypeKey>,
        folded: &std::cell::Cell<i32>,
        assigned_local: Option<i32>,
        assigned_type: Option<TypeKey>,
    ) -> Arc<SemanticExpression> {
        let mut current = match &expression.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
                dispatch,
                parameter_types,
                structure_return,
                inlined_accessor,
                inlined_field,
                hidden_method_info,
                runtime_method_stack_offset,
                generic_arguments_proven,
                instance_value_return,
                usage_instance,
                receiver_read,
                limited_argument,
                is_fully_shared_callee,
                shared_generic_pointer_param_mask,
            } => {
                let new_receiver = receiver.as_ref().map(|nested| {
                    Self::rewrite_expression(
                        nested,
                        definitions,
                        witnesses,
                        enclosing,
                        method.as_ref().map(|m| m.declaring_type.clone()),
                        folded,
                        None,
                        None,
                    )
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: method.clone(),
                        display_name: display_name.clone(),
                        receiver: new_receiver,
                        arguments: Self::rewrite_all(
                            arguments,
                            definitions,
                            witnesses,
                            enclosing,
                            folded,
                        ),
                        dispatch: *dispatch,
                        parameter_types: parameter_types.clone(),
                        structure_return: structure_return.clone(),
                        inlined_accessor: *inlined_accessor,
                        inlined_field: inlined_field.clone(),
                        hidden_method_info: hidden_method_info.clone(),
                        runtime_method_stack_offset: *runtime_method_stack_offset,
                        generic_arguments_proven: *generic_arguments_proven,
                        instance_value_return: instance_value_return.clone(),
                        usage_instance: usage_instance.clone(),
                        receiver_read: *receiver_read,
                        limited_argument: *limited_argument,
                        is_fully_shared_callee: *is_fully_shared_callee,
                        shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().map(|nested| {
                    Self::rewrite_expression(
                        nested,
                        definitions,
                        witnesses,
                        enclosing,
                        Some(key.declaring_type.clone()),
                        folded,
                        None,
                        None,
                    )
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expression(
                        left,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                    right: Self::rewrite_expression(
                        right,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expression(
                        operand,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let element = if object_type.arguments().len() == 1 {
                    Self::concrete_witness(Some(&object_type.arguments()[0]))
                } else {
                    None
                };
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|argument| {
                        let arc = Arc::new(argument.clone());
                        (*Self::rewrite_expression(
                            &arc,
                            definitions,
                            witnesses,
                            enclosing,
                            None,
                            folded,
                            None,
                            element.clone(),
                        ))
                        .clone()
                    })
                    .collect();
                let created = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: Arc::from(new_arguments),
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
                Self::refine_collection_construction(&created, definitions, folded)
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_all(
                        arguments,
                        definitions,
                        witnesses,
                        enclosing,
                        folded,
                    ),
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: structure_return.clone(),
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: float_registers.clone(),
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_expression(
                        array,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                    index: Self::rewrite_expression(
                        index,
                        definitions,
                        witnesses,
                        enclosing,
                        None,
                        folded,
                        None,
                        None,
                    ),
                    second: second.as_ref().map(|trailing| {
                        Self::rewrite_expression(
                            trailing,
                            definitions,
                            witnesses,
                            enclosing,
                            None,
                            folded,
                            None,
                            None,
                        )
                    }),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let new_body: Vec<khymics_core::ir::SemanticStatement> = body
                    .iter()
                    .map(|statement| {
                        Self::rewrite_statement(
                            statement,
                            definitions,
                            witnesses,
                            enclosing,
                            folded,
                        )
                    })
                    .collect();
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: Arc::from(new_body),
                        graph: graph.clone(),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => expression.clone(),
        };

        let stripped = Self::strip_confused_array_query_argument(&current);
        if !Arc::ptr_eq(&stripped, &current) {
            current = stripped;
            folded.set(folded.get() + 1);
        }

        current = Self::strip_leftover_shared_suffix(&current, folded);
        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && let Some(closed_container) = Self::close_constructed_container(&current)
        {
            current = closed_container;
            folded.set(folded.get() + 1);
        }

        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && let Some(closed_instance) = Self::close_collection_instance(&current, definitions)
        {
            current = closed_instance;
            folded.set(folded.get() + 1);
        }

        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && (Self::is_shared_object_instantiation(&current)
                || Self::is_instantiate(&current)
                || Self::is_open_generic_query(&current)
                || Self::is_linq_source_query(&current)
                || Self::is_array_confused_query(&current))
            && let Some(refined) = Self::try_refine(
                &current,
                assigned_local,
                assigned_type.as_ref(),
                receiver_use.as_ref(),
                witnesses,
                definitions,
                enclosing,
            )
        {
            folded.set(folded.get() + 1);
            return refined;
        }

        current
    }

    fn strip_leftover_shared_suffix(
        expression: &Arc<SemanticExpression>,
        folded: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if !Self::has_concrete_method_argument(expression) {
            return expression.clone();
        }
        if !Self::has_shared_object_suffix(method.as_ref().map(|m| m.name.as_ref()))
            && !Self::has_shared_object_suffix(Some(display_name.as_ref()))
        {
            return expression.clone();
        }
        folded.set(folded.get() + 1);
        let new_method = method.as_ref().map(|key| {
            let mut next = key.clone();
            next.name = Arc::from(Self::strip_shared_suffix(&key.name).as_str());
            next
        });
        Self::rebuild_call_parts(
            expression,
            new_method,
            Some(Arc::from(Self::strip_shared_suffix(display_name).as_str())),
            None,
            None,
        )
    }

    fn strip_confused_array_query_argument(
        expression: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        let Some(element) = Self::confused_array_query_element(expression) else {
            return expression.clone();
        };
        let mut new_method = method.clone();
        new_method.generic_arguments = Arc::from(vec![element]);
        Self::rebuild_call_parts(expression, Some(new_method), None, None, None)
    }

    fn confused_array_query_element(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_array_returning_query(Some(method.name.as_ref())) {
            return None;
        }
        if method.arguments().len() != 1 {
            return None;
        }
        let argument = &method.arguments()[0];
        if !argument.name.ends_with("[]") || argument.name.len() <= 2 {
            return None;
        }
        Some(TypeKey::with_generic_arguments(
            argument.assembly.clone(),
            argument.namespace.clone(),
            Arc::from(&argument.name[..argument.name.len() - 2]),
            argument.generic_arguments.clone(),
        ))
    }

    fn is_array_confused_query(expression: &SemanticExpression) -> bool {
        Self::confused_array_query_element(expression).is_some()
    }

    fn is_refinable_shared_query(expression: &SemanticExpression) -> bool {
        Self::is_shared_object_instantiation(expression)
            || Self::is_open_generic_query(expression)
            || Self::is_array_confused_query(expression)
    }

    fn is_instantiate(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let name = method
            .as_ref()
            .map(|m| Self::strip_shared_suffix(&m.name))
            .unwrap_or_else(|| Self::strip_shared_suffix(display_name));
        name == "Instantiate"
    }

    fn is_linq_source_query(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            ..
        } = &expression.kind
        else {
            return false;
        };
        receiver.is_none()
            && Self::is_linq_source_name(&Self::strip_shared_suffix(
                method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or_else(|| display_name.as_ref()),
            ))
    }

    fn is_linq_source_name(name: &str) -> bool {
        Self::is_sequence_returning_query(Some(name)) || Self::is_element_returning_query(name)
    }

    fn is_element_returning_query(name: &str) -> bool {
        matches!(
            name,
            "First"
                | "FirstOrDefault"
                | "Last"
                | "LastOrDefault"
                | "Single"
                | "SingleOrDefault"
                | "ElementAt"
                | "ElementAtOrDefault"
        )
    }

    fn is_multi_arity_linq_query(name: &str) -> bool {
        matches!(
            name,
            "Select"
                | "SelectMany"
                | "OrderBy"
                | "OrderByDescending"
                | "ThenBy"
                | "ThenByDescending"
                | "GroupBy"
                | "Join"
                | "GroupJoin"
                | "Zip"
                | "Aggregate"
                | "ToDictionary"
                | "ToLookup"
        )
    }

    fn is_preserved_return(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void")
    }

    fn try_refine(
        call: &Arc<SemanticExpression>,
        assigned_local: Option<i32>,
        assigned_type: Option<&TypeKey>,
        receiver_use: Option<&TypeKey>,
        witnesses: &std::collections::HashMap<i32, TypeKey>,
        definitions: &SgDefinitions,
        enclosing: &MethodKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: call_method,
            display_name,
            receiver: _receiver,
            arguments: _arguments,
            ..
        } = &call.kind
        else {
            return None;
        };

        // 隐藏 MethodInfo* 写明了这次调用的实例，实例化在调用方自己的类型形参上。写明了的就用写明的。
        let mut recovered = Self::stated_type_parameter(call);
        // 使用点（存进的局部 / 字段、拿它当接收者）只在返回类型还可能装着 T 时才说得出 T。
        let from_use = recovered.is_none()
            && (Self::may_hold_shared_argument(&call.ty) || Self::is_linq_source_query(call));
        if from_use
            && let Some(id) = assigned_local
            && let Some(from_uses) = witnesses.get(&id)
        {
            // A shared LINQ result local is itself IEnumerable<T>. The generic argument on Where/Select is TSource.
            recovered = if Self::is_linq_source_query(call) {
                Self::linq_witness(call, Some(from_uses))
            } else {
                Self::return_witness(call, Some(from_uses))
            };
        }

        if from_use {
            if recovered.is_none() {
                recovered = if Self::is_linq_source_query(call) {
                    Self::linq_witness(call, assigned_type)
                } else {
                    Self::refine_from_storage(assigned_type, call)
                };
            }
            if recovered.is_none() {
                recovered = if Self::is_linq_source_query(call) {
                    Self::linq_witness(call, receiver_use)
                } else {
                    Self::concrete_witness(Self::return_witness(call, receiver_use).as_ref())
                };
            }
        }

        if recovered.is_none() {
            recovered = Self::instantiate_witness(call, definitions);
        }
        if recovered.is_none() {
            recovered = Self::collection_element_witness(call, definitions, witnesses);
        }
        if recovered.is_none() {
            recovered = Self::enclosing_type_parameter(enclosing, call);
        }

        // 方法定义自己没有类型形参（按 metadata token 解析出来的键，泛型元数是 0、也不是构造过的实例）：没有 T 可补。
        if let Some(definition) = call_method
            && definition.token.is_some()
            && definition.generic_arity == 0
            && !definition.is_constructed()
            && !Self::names_generic_instance(&definition.name)
        {
            recovered = None;
        }

        let original_name = call_method
            .as_ref()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| display_name.clone());
        let name = Self::strip_shared_suffix(&original_name);
        if recovered.is_none() && name == original_name.as_ref() {
            return None;
        }

        // 多类型形参泛型方法（如 `Enumerable.Select<TSource, TResult>`）绝不能只写入 1 个推断类型实参（会触发 CS0305）。
        let multi_arity = call_method.as_ref().is_some_and(|existing| {
            existing.generic_arity > 1
                || existing.arguments().len() > 1
                || (_receiver.is_none() && Self::is_multi_arity_linq_query(&name))
        });

        let new_method = call_method.as_ref().map(|key| {
            let mut next = key.clone();
            next.name = Arc::from(Self::strip_shared_suffix(&key.name).as_str());
            if let (Some(ty), false) = (&recovered, multi_arity) {
                next.generic_arguments = Arc::from(vec![ty.clone()]);
            }
            next
        });
        let new_type = match &recovered {
            Some(recovered_type) if !Self::is_preserved_return(&call.ty) => {
                Self::result_type(call, recovered_type)
            }
            _ => call.ty.clone(),
        };
        Some(Self::rebuild_call_parts(
            call,
            new_method,
            Some(Arc::from(name.as_str())),
            Some(new_type),
            None,
        ))
    }

    // names_generic_instance / stated_type_parameter 定义于首 impl 块，此处不重定义。

    fn instantiate_witness(
        call: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        if !Self::is_instantiate(call) || arguments.is_empty() {
            return None;
        }
        // 第一个形参的类型写死了（`ResTools.Instantiate<T>(Transform parent, string path)`）：它的实参说明不了 T。
        if !parameter_types.is_empty()
            && let TypeConstraint::ManagedReference {
                ty: Some(declared), ..
            } = &parameter_types[0]
            && !Self::is_type_parameter(declared)
            && !Self::is_system_object(declared)
        {
            return None;
        }
        let argument = super::semantic_definitions::SemanticDefinitions::deref(
            &Arc::new(arguments[0].clone()),
            definitions,
        );
        Self::concrete_witness(Self::managed_type(&argument.ty).as_ref())
    }

    /// LINQ 的 TSource 是序列元素，不是 `List<T>` 本身。
    fn collection_element_witness(
        call: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
        witnesses: &std::collections::HashMap<i32, TypeKey>,
    ) -> Option<TypeKey> {
        if !Self::is_linq_source_query(call) {
            return None;
        }
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let sequence: Option<Arc<SemanticExpression>> = receiver.clone().or_else(|| {
            if arguments.is_empty() {
                None
            } else {
                Some(Arc::new(arguments[0].clone()))
            }
        });
        if let Some(sequence) = &sequence
            && let Some(from_sequence) =
                Self::collection_element(Self::managed_type(&sequence.ty).as_ref())
        {
            return Some(from_sequence);
        }

        // Static LINQ calls carry the element witness in the predicate even when
        // the source List/IEnumerable was emitted as an open shared-generic type.
        let skip = if receiver.is_none() { 1 } else { 0 };
        for argument in arguments.iter().skip(skip) {
            if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                && let Some(from_delegate) = witnesses.get(id)
            {
                return Some(from_delegate.clone());
            }
            let predicate = super::semantic_definitions::SemanticDefinitions::deref(
                &Arc::new(argument.clone()),
                definitions,
            );
            let SemanticExpressionKind::Lambda { parameters, .. } = &predicate.kind else {
                continue;
            };
            if parameters.len() != 1 {
                continue;
            }
            if let Some(from_predicate) =
                Self::concrete_witness(Self::managed_type(&parameters[0].ty).as_ref())
            {
                return Some(from_predicate);
            }
        }
        None
    }

    /// `list.Find / list[i]` 的元素类型。
    pub fn recover_collection_element(
        call: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let method_name = method
            .as_ref()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| display_name.clone());
        if !Self::is_collection_element_method(&method_name) {
            return None;
        }
        let _ = arguments;
        let derefed_receiver =
            super::semantic_definitions::SemanticDefinitions::deref(receiver, definitions);
        Self::collection_element(Self::managed_type(&derefed_receiver.ty).as_ref())
            .or_else(|| Self::collection_element(Self::managed_type(&receiver.ty).as_ref()))
            .or_else(|| Self::type_argument_of(&derefed_receiver))
            .or_else(|| Self::type_argument_of(call))
            .or_else(|| Self::predicate_element(call, definitions))
    }

    fn type_argument_of(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if let Some(method) = method
            && method.arguments().len() == 1
            && let Some(from_method) = Self::concrete_witness(Some(&method.arguments()[0]))
        {
            return Some(from_method);
        }
        Self::try_parse_single_type_argument(method.as_ref().map(|m| m.name.as_ref()))
            .or_else(|| Self::try_parse_single_type_argument(Some(display_name.as_ref())))
            .or_else(|| Self::collection_element(Self::managed_type(&expression.ty).as_ref()))
    }

    fn predicate_element(
        call: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }
        let argument = super::semantic_definitions::SemanticDefinitions::deref(
            &Arc::new(arguments[0].clone()),
            definitions,
        );
        if let SemanticExpressionKind::Lambda { parameters, .. } = &argument.kind
            && parameters.len() == 1
            && let Some(from_lambda) =
                Self::concrete_witness(Self::managed_type(&parameters[0].ty).as_ref())
        {
            return Some(from_lambda);
        }
        Self::collection_element(Self::managed_type(&argument.ty).as_ref()).or_else(|| {
            if let TypeConstraint::ManagedReference {
                ty: Some(predicate),
                ..
            } = &argument.ty
                && predicate.arguments().len() == 1
            {
                Self::concrete_witness(Some(&predicate.arguments()[0]))
            } else {
                None
            }
        })
    }

    pub fn collection_element(ty: Option<&TypeKey>) -> Option<TypeKey> {
        let key = ty?;
        if key.name.ends_with("[]") && key.name.len() > 2 {
            let element = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                Arc::from(&key.name[..key.name.len() - 2]),
                Arc::from(Vec::new()),
            );
            return Self::concrete_witness(Some(&element));
        }
        if key.arguments().len() == 1 && Self::is_enumerable_like(key) {
            return Self::concrete_witness(Some(&key.arguments()[0]));
        }
        None
    }

    fn close_constructed_container(
        call: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return None;
        };
        if method.arguments().len() != 1 {
            return None;
        }
        let argument = Self::concrete_witness(Some(&method.arguments()[0]))?;
        let closed = Self::try_close_container(&call.ty, &argument, &call.evidence)?;
        Some(Self::rebuild_call_parts(
            call,
            None,
            None,
            Some(closed),
            None,
        ))
    }

    /// `List<T>.Find / get_Item` 在共享实例上声明返回 object。接收者已经是 `List<T>` 时，元素类型就是 T。
    fn close_collection_instance(
        call: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(receiver),
            ..
        } = &call.kind
        else {
            return None;
        };
        if Self::is_preserved_return(&call.ty) {
            return None;
        }
        let method_name = method
            .as_ref()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| display_name.clone());
        if !Self::is_collection_element_method(&method_name) {
            return None;
        }

        let recovered = Self::recover_collection_element(call, definitions)?;

        let derefed_receiver =
            super::semantic_definitions::SemanticDefinitions::deref(receiver, definitions);

        if let Some(closed) = Self::try_close_container(&call.ty, &recovered, &call.evidence) {
            return Some(Self::rebuild_call_parts(
                call,
                None,
                None,
                Some(closed),
                None,
            ));
        }

        if let TypeConstraint::ManagedReference {
            ty: Some(returned), ..
        } = &call.ty
            && !Self::is_system_object(returned)
            && !Self::is_type_parameter(returned)
        {
            return None;
        }

        if let Some(callee) = method
            && !callee.declaring_type.name.is_empty()
            && !Self::is_enumerable_like(&callee.declaring_type)
            && Self::collection_element(Some(&callee.declaring_type)).is_none()
        {
            return None;
        }

        let receiver_type =
            Self::managed_type(&derefed_receiver.ty).or_else(|| Self::managed_type(&receiver.ty));
        let new_method = method.as_ref().map(|key| {
            let mut next = key.clone();
            next.declaring_type = Self::closed_collection_host(
                &key.declaring_type,
                receiver_type.as_ref(),
                &recovered,
            );
            next
        });
        Some(Self::rebuild_call_parts(
            call,
            new_method,
            None,
            Some(TypeConstraint::ManagedReference {
                ty: Some(recovered),
                evidence: call.evidence.clone(),
            }),
            None,
        ))
    }

    /// 共享泛型的 `Find / get_Item` 经常只剩方法名，声明类型是空的。主机用接收者上已经收好的 `List<T>`。
    fn closed_collection_host(
        declaring: &TypeKey,
        receiver_type: Option<&TypeKey>,
        element: &TypeKey,
    ) -> TypeKey {
        if Self::is_enumerable_like(declaring) {
            return TypeKey::with_generic_arguments(
                declaring.assembly.clone(),
                declaring.namespace.clone(),
                declaring.name.clone(),
                Arc::from(vec![element.clone()]),
            );
        }
        if let Some(host) = receiver_type
            && (Self::is_enumerable_like(host) || Self::collection_element(Some(host)).is_some())
        {
            return host.clone();
        }
        declaring.clone()
    }

    fn refine_collection_construction(
        created: &Arc<SemanticExpression>,
        definitions: &SgDefinitions,
        folded: &std::cell::Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &created.kind
        else {
            return created.clone();
        };
        if !Self::is_enumerable_like(object_type)
            || object_type.arguments().len() != 1
            || Self::concrete_witness(Some(&object_type.arguments()[0])).is_some()
            || arguments.is_empty()
        {
            return created.clone();
        }
        let Some(element) = Self::collection_element_from(&arguments[0], definitions) else {
            return created.clone();
        };

        folded.set(folded.get() + 1);
        let constructed = TypeKey::with_generic_arguments(
            object_type.assembly.clone(),
            object_type.namespace.clone(),
            object_type.name.clone(),
            Arc::from(vec![element]),
        );
        let new_ty = match &created.ty {
            TypeConstraint::ManagedReference { evidence, .. } => TypeConstraint::ManagedReference {
                ty: Some(constructed.clone()),
                evidence: evidence.clone(),
            },
            _ => TypeConstraint::ManagedReference {
                ty: Some(constructed.clone()),
                evidence: created.evidence.clone(),
            },
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: constructed,
                arguments: arguments.clone(),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: new_ty,
            evidence: created.evidence.clone(),
        })
    }

    fn collection_element_from(
        argument: &SemanticExpression,
        definitions: &SgDefinitions,
    ) -> Option<TypeKey> {
        let mut current = Arc::new(argument.clone());
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = definitions.get(id)
        {
            current = defined.clone();
        }

        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && Self::has_concrete_method_argument(&current)
            && let SemanticExpressionKind::Call {
                method: Some(method),
                ..
            } = &current.kind
            && !method.arguments().is_empty()
        {
            return Self::concrete_witness(Some(&method.arguments()[0]));
        }

        if let Some(key) = Self::managed_type(&current.ty)
            && key.name.ends_with("[]")
            && key.name.len() > 2
        {
            let element = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                Arc::from(&key.name[..key.name.len() - 2]),
                Arc::from(Vec::new()),
            );
            return Self::concrete_witness(Some(&element));
        }

        None
    }

    fn result_type(call: &Arc<SemanticExpression>, recovered: &TypeKey) -> TypeConstraint {
        if Self::is_array_returning_query(call_method_name(call).as_deref())
            && let Some(array) =
                khymics_core::ir::ManagedArrayType::try_create(&TypeConstraint::ManagedReference {
                    ty: Some(recovered.clone()),
                    evidence: call.evidence.clone(),
                })
        {
            return TypeConstraint::ManagedReference {
                ty: Some(array),
                evidence: call.evidence.clone(),
            };
        }

        if Self::is_sequence_returning_query(call_method_name(call).as_deref()) {
            return TypeConstraint::ManagedReference {
                ty: Some(Self::enumerable_of(recovered.clone())),
                evidence: call.evidence.clone(),
            };
        }

        // 返回是元素装着共享实参的数组（Array.Empty<T>() 共享成 Object[]）：结果是 T 的数组，不是 T 本身。
        if let TypeConstraint::ManagedReference {
            ty: Some(returned), ..
        } = &call.ty
            && ManagedArrayType::rank_of_name(&returned.name) == 1
        {
            let suffix = ManagedArrayType::rank_suffix(1);
            let element = TypeKey::with_generic_arguments(
                returned.assembly.clone(),
                returned.namespace.clone(),
                Arc::from(&returned.name[..returned.name.len() - suffix.len()]),
                returned.generic_arguments.clone(),
            );
            if Self::holds_shared_argument(&element, 0)
                && let Some(elements) =
                    ManagedArrayType::try_create(&TypeConstraint::ManagedReference {
                        ty: Some(recovered.clone()),
                        evidence: call.evidence.clone(),
                    })
            {
                return TypeConstraint::ManagedReference {
                    ty: Some(elements),
                    evidence: call.evidence.clone(),
                };
            }
        }

        if let Some(closed) = Self::try_close_container(&call.ty, recovered, &call.evidence) {
            return closed;
        }

        // 声明返回的是值类型（结构体）：它不是 T 本身——除非那颗「值类型」就是共享占位。
        if let TypeConstraint::ManagedValue { ty: structure, .. } = &call.ty
            && !SemanticMethodContext::is_bare_type_parameter(structure)
            && shared_generic_placeholders::enum_underlying(structure).is_none()
            && structure.name.as_ref() != super::fully_shared_generic_abi::ANY_TYPE_NAME
            && structure.name.as_ref() != super::fully_shared_generic_abi::STRUCT_TYPE_NAME
        {
            return if Self::has_open_generic_argument(structure)
                && Self::open_argument_count(structure) == 1
            {
                TypeConstraint::ManagedValue {
                    ty: Self::replace_open_argument(structure, recovered),
                    evidence: call.ty.evidence().clone(),
                }
            } else {
                call.ty.clone()
            };
        }

        Self::close_container_over_parameter(&call.ty, recovered, &call.evidence).unwrap_or_else(
            || TypeConstraint::ManagedReference {
                ty: Some(recovered.clone()),
                evidence: call.evidence.clone(),
            },
        )
    }

    /// 实参是类型形参时 `TryCloseContainer` 不收，但声明返回容器时整次调用就定成 T 会错。声明返回 object / T 本身时这里给不出。
    pub fn close_container_over_parameter(
        ty: &TypeConstraint,
        argument: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedReference {
            ty: Some(container),
            ..
        } = ty
        else {
            return None;
        };
        if Self::is_system_object(container)
            || Self::is_type_parameter(container)
            // 声明返回 T，已经按实例代换过了：它就是实参本身。
            || container == argument
        {
            return None;
        }

        if Self::has_open_generic_argument(container) && Self::open_argument_count(container) == 1 {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(Self::replace_open_argument(container, argument)),
                evidence: evidence.clone(),
            });
        }
        if !container.is_constructed() && Self::is_enumerable_like(container) {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(TypeKey::with_generic_arguments(
                    container.assembly.clone(),
                    container.namespace.clone(),
                    container.name.clone(),
                    Arc::from(vec![argument.clone()]),
                )),
                evidence: evidence.clone(),
            });
        }
        Some(ty.clone())
    }

    fn linq_witness(call: &Arc<SemanticExpression>, use_key: Option<&TypeKey>) -> Option<TypeKey> {
        if Self::is_sequence_returning_query_for_call(call) {
            Self::collection_element(use_key)
        } else {
            Self::refine_from_storage(use_key, call)
        }
    }

    fn is_sequence_returning_query_for_call(call: &Arc<SemanticExpression>) -> bool {
        Self::is_sequence_returning_query(call_method_name(call).as_deref())
    }

    fn refine_from_storage_constraint(
        stored: &TypeConstraint,
        call: &Arc<SemanticExpression>,
    ) -> Option<TypeKey> {
        Self::refine_from_storage(Self::managed_type(stored).as_ref(), call)
    }

    fn refine_from_storage(
        stored: Option<&TypeKey>,
        call: &Arc<SemanticExpression>,
    ) -> Option<TypeKey> {
        let key = stored?;
        if Self::is_array_returning_query_for_call(call)
            && key.name.ends_with("[]")
            && key.name.len() > 2
        {
            let element = TypeKey::with_generic_arguments(
                key.assembly.clone(),
                key.namespace.clone(),
                Arc::from(&key.name[..key.name.len() - 2]),
                key.generic_arguments.clone(),
            );
            return Self::concrete_witness(Some(&element));
        }
        Self::concrete_witness(Self::return_witness(call, Some(key)).as_ref())
    }

    fn is_array_returning_query_for_call(call: &Arc<SemanticExpression>) -> bool {
        Self::is_array_returning_query(call_method_name(call).as_deref())
    }

    /// 使用点见证的是整颗返回值。返回本身就是 T（擦成 object / 类型形参）时见证就是 T；
    /// 返回是装着 T 的数组或泛型类型时，只有见证是同一形状才说得出 T。
    fn return_witness(
        call: &Arc<SemanticExpression>,
        use_key: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        match (use_key, Self::managed_type(&call.ty)) {
            (Some(witness), Some(returned)) => Self::unify(&returned, witness, 0),
            (Some(witness), None) => Some(witness.clone()),
            _ => None,
        }
    }

    fn unify(returned: &TypeKey, witness: &TypeKey, depth: i32) -> Option<TypeKey> {
        if depth > 4
            || Self::is_system_object(returned)
            || Self::is_type_parameter(returned)
            || !Self::is_generic_shape(returned)
        {
            // 顶层：返回本身就是 T，见证照旧整颗用。下降到元素 / 实参之后取出来的要够格。
            return if depth == 0 {
                Some(witness.clone())
            } else {
                Self::concrete_witness(Some(witness))
            };
        }

        if returned.name.ends_with("[]") {
            return if witness.name.ends_with("[]") && witness.name.len() > 2 {
                let ret_elem = TypeKey::with_generic_arguments(
                    returned.assembly.clone(),
                    returned.namespace.clone(),
                    Arc::from(&returned.name[..returned.name.len() - 2]),
                    returned.generic_arguments.clone(),
                );
                let wit_elem = TypeKey::with_generic_arguments(
                    witness.assembly.clone(),
                    witness.namespace.clone(),
                    Arc::from(&witness.name[..witness.name.len() - 2]),
                    witness.generic_arguments.clone(),
                );
                Self::unify(&ret_elem, &wit_elem, depth + 1)
            } else {
                None
            };
        }

        if !TypeKey::same_definition(returned, witness) || witness.arguments().is_empty() {
            return None;
        }

        // 没解出实参的定义（List`1）：每个位置都可能是 T；解出了的（List<object>）只有擦掉的位置是。
        let slots: Vec<usize> = if returned.arguments().is_empty() {
            (0..witness.arguments().len()).collect()
        } else {
            (0..returned.arguments().len().min(witness.arguments().len()))
                .filter(|index| Self::holds_shared_argument(&returned.arguments()[*index], 0))
                .collect()
        };
        if slots.len() != 1 {
            return None;
        }
        let slot = slots[0];
        if returned.arguments().is_empty() {
            Self::concrete_witness(Some(&witness.arguments()[slot]))
        } else {
            Self::unify(
                &returned.arguments()[slot],
                &witness.arguments()[slot],
                depth + 1,
            )
        }
    }

    fn is_generic_shape(ty: &TypeKey) -> bool {
        (ty.name.ends_with("[]") && ty.name.len() > 2) || ty.name.contains('`')
    }

    fn enclosing_type_parameter(
        enclosing: &MethodKey,
        call: &Arc<SemanticExpression>,
    ) -> Option<TypeKey> {
        if !Self::is_shared_generic_context(enclosing) {
            return None;
        }
        if Self::is_linq_source_query(call) {
            return None;
        }
        if !Self::is_shared_object_instantiation(call)
            && !Self::has_type_parameter_argument(call)
            && !Self::is_open_generic_query(call)
        {
            return None;
        }
        Some(TypeKey::new("", "", "T"))
    }

    fn is_shared_generic_context(method: &MethodKey) -> bool {
        method.generic_arity > 0
            || Self::has_shared_object_suffix(Some(&method.name))
            || Self::has_shared_object_suffix(Some(&method.declaring_type.name))
            || (method.is_constructed() && method.arguments().iter().all(Self::is_system_object))
    }

    fn has_type_parameter_argument(call: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return false;
        };
        method.is_constructed() && method.arguments().iter().any(Self::is_type_parameter)
    }

    fn rebuild_call_parts(
        call: &Arc<SemanticExpression>,
        method: Option<MethodKey>,
        display_name: Option<Arc<str>>,
        ty: Option<TypeConstraint>,
        _unused: Option<()>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method: old_method,
            display_name: old_display,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &call.kind
        else {
            return call.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.or_else(|| old_method.clone()),
                display_name: display_name.unwrap_or_else(|| old_display.clone()),
                receiver: receiver.clone(),
                arguments: arguments.clone(),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: ty.unwrap_or_else(|| call.ty.clone()),
            evidence: call.evidence.clone(),
        })
    }
}

fn call_method_name(call: &Arc<SemanticExpression>) -> Option<String> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return None;
    };
    Some(
        method
            .as_ref()
            .map(|m| m.name.to_string())
            .unwrap_or_else(|| display_name.to_string()),
    )
}
