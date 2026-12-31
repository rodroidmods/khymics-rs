//! Port of `Khymics.Decompiler/Structuring/UsagePageRecovery.cs` (740 lines):
//! jump table 常把 `adrp` 页基址和 `ldr [page, #off]` 拆到不同前驱。
//! 中段 case 里页寄存器变成 `Default`，但同一方法里别处已经出现过页常量。
//!
//! 只在 usage / GOT 表对 `page+off` 唯一命中时才恢复，不猜类型名。
//! 基址必须是未绑定的页寄存器：已经是字段、数组、TypeInfo 的接收者不动，
//! 避免把 `Il2CppArray.max_length@24` 收成某个 GOT 槽。
//! ARM64 `adrp` 的页在 4K 对齐的高地址；这里只收 `>= 0x1000`
//! 的常量当候选页，循环计数不会参与。2020–6000 的 usage 槽寻址都是这套。
//!
//! TypeInfo / 静态字段也常被拆到兄弟臂：`load.unknown(type, static_fields)`
//! 或 `load.unknown(obj, instOff)` 的基址是 `Default`。只在同一局部
//! 被赋过唯一一份 `metadata.type:` 或字段、且位移对得上时才补。
//! TypeInfo 只认 1 参 ldr 或画像里的 `Il2CppClass.static_fields`；
//! 字段认 1 参或多参，但 `page+off` 能唯一命中 usage 时不抢。
//!
//! NOTE(port): C# 里 `IInstanceFieldLookup` 的两个下行转型（`IUsageAddressLookup` /
//! `IStaticFieldLookup`）在 Rust trait object 上无法表达，`seed` / `seed_type_infos`
//! 因此显式接收 `usages` / `statics` 两个 lookup 面（同
//! `structured_componentwise_vector_pass.rs` 的 `with_lookups` 惯例）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::runtime_structure_queries::RuntimeStructureQueries;
use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_definitions::SemanticDefinitions;
use crate::semantics::semantic_resolvers::{
    IStaticFieldLookup, IUsageAddressLookup, MetadataUsageBinding,
};

use super::structured_ast::StructuredStatement;

/// C# `internal static class UsagePageRecovery`。
pub struct UsagePageRecovery;

impl UsagePageRecovery {
    pub const MINIMUM_PAGE: u64 = 0x1000;

    pub fn collect(statement: &StructuredStatement, pages: &mut HashSet<u64>) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                Self::collect_statement(sem, pages);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect(child, pages);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_expression(condition, pages);
                Self::collect(then, pages);
                if let Some(els) = otherwise {
                    Self::collect(els, pages);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::collect_expression(condition, pages);
                Self::collect(body, pages);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect(body, pages);
                Self::collect_expression(condition, pages);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                Self::collect_statement(initializer, pages);
                Self::collect_expression(condition, pages);
                Self::collect_statement(iterator, pages);
                Self::collect(body, pages);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_expression(selector, pages);
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { matches, body, .. } = arm {
                        for item in matches.iter() {
                            Self::collect_expression(item, pages);
                        }
                        Self::collect(body, pages);
                    }
                }
                Self::collect(default, pages);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect(body, pages);
                Self::collect(handler, pages);
            }
            _ => {}
        }
    }

    pub fn collect_method(method: &SemanticMethod, pages: &mut HashSet<u64>) {
        for block in &method.blocks {
            for statement in block.statements.iter() {
                Self::collect_statement(statement, pages);
            }
        }
    }

    pub fn seed(
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        statements: &[SemanticStatement],
    ) {
        let Some(usages) = usages else {
            return;
        };
        if pages.is_empty() {
            return;
        }
        for statement in statements {
            Self::seed_statement(statement, usages, statics, pages, reaching);
        }
    }

    pub fn seed_expression(
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        expression: &Arc<SemanticExpression>,
    ) {
        let statement = SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: expression.clone(),
            },
            evidence: expression.evidence.clone(),
        };
        Self::seed(
            usages,
            statics,
            pages,
            reaching,
            std::slice::from_ref(&statement),
        );
    }

    pub fn collect_type_infos(
        statement: &StructuredStatement,
        unique: &mut IndexMap<i32, Option<Arc<SemanticExpression>>>,
        lambda_written: &HashSet<i32>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                Self::collect_type_infos_statement(sem, unique, lambda_written);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_type_infos(child, unique, lambda_written);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_type_infos(then, unique, lambda_written);
                if let Some(els) = otherwise {
                    Self::collect_type_infos(els, unique, lambda_written);
                }
            }
            StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
                Self::collect_type_infos(body, unique, lambda_written);
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                Self::collect_type_infos_statement(initializer, unique, lambda_written);
                Self::collect_type_infos_statement(iterator, unique, lambda_written);
                Self::collect_type_infos(body, unique, lambda_written);
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for arm in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = arm {
                        Self::collect_type_infos(body, unique, lambda_written);
                    }
                }
                Self::collect_type_infos(default, unique, lambda_written);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_type_infos(body, unique, lambda_written);
                Self::collect_type_infos(handler, unique, lambda_written);
            }
            _ => {}
        }
    }

    pub fn seed_type_infos(
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        unique: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        statements: &[SemanticStatement],
    ) {
        if unique.is_empty() {
            return;
        }
        let static_fields = statics.and_then(|face| face.static_fields_displacement());
        for statement in statements {
            Self::seed_bound_statement(statement, unique, reaching, static_fields, usages, pages);
        }
    }

    pub fn seed_type_infos_expression(
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        unique: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        expression: &Arc<SemanticExpression>,
    ) {
        let statement = SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: expression.clone(),
            },
            evidence: expression.evidence.clone(),
        };
        Self::seed_type_infos(
            usages,
            statics,
            pages,
            unique,
            reaching,
            std::slice::from_ref(&statement),
        );
    }

    pub fn try_unique_page(
        usages: &(dyn IUsageAddressLookup + Send + Sync),
        pages: &HashSet<u64>,
        offset: i64,
    ) -> Option<u64> {
        if offset < 0 {
            return None;
        }
        let mut hit: Option<MetadataUsageBinding> = None;
        let mut found = 0u64;
        for candidate in pages.iter() {
            let Some(binding) = usages.find_usage_at(candidate.wrapping_add(offset as u64)) else {
                continue;
            };
            if let Some(existing) = &hit
                && !Self::same_usage(existing, &binding)
            {
                return None;
            }
            hit = Some(binding);
            found = *candidate;
        }
        if hit.is_none() {
            return None;
        }
        Some(found)
    }

    pub fn is_unbound_page_base(
        expression: &Arc<SemanticExpression>,
        reaching: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let current = SemanticDefinitions::deref(expression, reaching);
        match &current.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref() == "Default" || name.as_ref() == "Uninitialized"
            }
            SemanticExpressionKind::Local { .. } => {
                matches!(
                    current.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            }
            _ => false,
        }
    }

    pub fn is_bound_seed(expression: &SemanticExpression) -> bool {
        Self::is_type_info(expression)
            || matches!(expression.kind, SemanticExpressionKind::Field { .. })
    }

    pub fn is_type_info(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("metadata.type:") || name.starts_with("typeof:")
            }
            _ => false,
        }
    }

    fn seed_statement(
        statement: &SemanticStatement,
        usages: &(dyn IUsageAddressLookup + Send + Sync),
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::seed_expression_inner(target, usages, statics, pages, reaching);
                Self::seed_expression_inner(value, usages, statics, pages, reaching);
            }
            SemanticStatementKind::Expression { value } => {
                Self::seed_expression_inner(value, usages, statics, pages, reaching);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::seed_expression_inner(value, usages, statics, pages, reaching);
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::seed_expression_inner(value, usages, statics, pages, reaching);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::seed_expression_inner(argument, usages, statics, pages, reaching);
                }
            }
            _ => {}
        }
    }

    fn seed_expression_inner(
        expression: &SemanticExpression,
        usages: &(dyn IUsageAddressLookup + Send + Sync),
        statics: Option<&(dyn IStaticFieldLookup + Send + Sync)>,
        pages: &HashSet<u64>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() >= 2
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let Some(offset) = SemanticConstants::try_int64(&arguments[1])
            && !RuntimeStructureQueries::is_klass_pointer_displacement(offset, statics)
            && Self::is_unbound_page_base(&Arc::new(arguments[0].clone()), reaching)
            && let Some(page) = Self::try_unique_page(usages, pages, offset)
        {
            reaching.insert(
                *id,
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::U64(page),
                        written_to_register: false,
                    },
                    ty: arguments[0].ty.clone(),
                    evidence: expression.evidence.clone(),
                }),
            );
        }

        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::seed_expression_inner(left, usages, statics, pages, reaching);
                Self::seed_expression_inner(right, usages, statics, pages, reaching);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::seed_expression_inner(operand, usages, statics, pages, reaching);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::seed_expression_inner(receiver, usages, statics, pages, reaching);
                }
                for argument in arguments.iter() {
                    Self::seed_expression_inner(argument, usages, statics, pages, reaching);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::seed_expression_inner(receiver, usages, statics, pages, reaching);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::seed_expression_inner(array, usages, statics, pages, reaching);
                Self::seed_expression_inner(index, usages, statics, pages, reaching);
                if let Some(trailing) = second {
                    Self::seed_expression_inner(trailing, usages, statics, pages, reaching);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::seed_expression_inner(argument, usages, statics, pages, reaching);
                }
            }
            _ => {}
        }
    }

    fn collect_statement(statement: &SemanticStatement, pages: &mut HashSet<u64>) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if let Some(assigned) = Self::try_page_constant(value) {
                    pages.insert(assigned);
                }
                Self::collect_expression(target, pages);
                Self::collect_expression(value, pages);
            }
            SemanticStatementKind::Expression { value } => {
                Self::collect_expression(value, pages);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::collect_expression(value, pages);
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::collect_expression(value, pages);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_expression(argument, pages);
                }
            }
            _ => {}
        }
    }

    fn collect_expression(expression: &SemanticExpression, pages: &mut HashSet<u64>) {
        // 只收「当作 load 页基址」或「赋给局部」的常量。比较立即数、
        // IEEE 比特型、调用实参不是 adrp 页，拉进来会让 page+off 误歧义。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && !arguments.is_empty()
            && let Some(page) = Self::try_page_constant(&arguments[0])
        {
            pages.insert(page);
        }

        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::collect_expression(left, pages);
                Self::collect_expression(right, pages);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::collect_expression(operand, pages);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::collect_expression(receiver, pages);
                }
                for argument in arguments.iter() {
                    Self::collect_expression(argument, pages);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::collect_expression(receiver, pages);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::collect_expression(array, pages);
                Self::collect_expression(index, pages);
                if let Some(trailing) = second {
                    Self::collect_expression(trailing, pages);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_expression(argument, pages);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_expression(argument, pages);
                }
            }
            _ => {}
        }
    }

    fn try_page_constant(expression: &SemanticExpression) -> Option<u64> {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return None;
        };
        match raw {
            ConstValue::U64(unsigned) if *unsigned >= Self::MINIMUM_PAGE => Some(*unsigned),
            ConstValue::I64(signed) if *signed >= Self::MINIMUM_PAGE as i64 => Some(*signed as u64),
            ConstValue::U32(unsigned) if (*unsigned as u64) >= Self::MINIMUM_PAGE => {
                Some(*unsigned as u64)
            }
            ConstValue::I32(signed) if *signed >= Self::MINIMUM_PAGE as i32 => {
                Some(*signed as u32 as u64)
            }
            _ => None,
        }
    }

    fn same_usage(left: &MetadataUsageBinding, right: &MetadataUsageBinding) -> bool {
        left.kind == right.kind
            && left.display_name == right.display_name
            && left.ty == right.ty
            && left.method == right.method
            && left.field == right.field
            && left.constant == right.constant
    }

    fn collect_type_infos_statement(
        statement: &SemanticStatement,
        unique: &mut IndexMap<i32, Option<Arc<SemanticExpression>>>,
        lambda_written: &HashSet<i32>,
    ) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
            return;
        };
        let local_id = *local_id;

        // lambda 体里还有这里看不见的写（任何一次调用都可能经委托改写它）：给它赋值、拿它赋值的这次定义都不是唯一的值。
        if CoreWalk::all_statement(statement).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if lambda_written.contains(id))
        }) {
            unique.insert(local_id, None);
            return;
        }

        if Self::is_bound_seed(value) {
            Self::note_bound(unique, local_id, value.clone());
            return;
        }

        // 多出来的 1 参 ldr 不改对象：兄弟臂里的 TypeInfo / 字段顺着传。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && arguments.len() == 1
            && let SemanticExpressionKind::Local { id: source_id, .. } = &arguments[0].kind
            && let Some(Some(inner)) = unique.get(source_id)
        {
            let inner = inner.clone();
            Self::note_bound(unique, local_id, inner);
        }
    }

    fn seed_bound_statement(
        statement: &SemanticStatement,
        unique: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        static_fields: Option<i64>,
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        pages: &HashSet<u64>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::seed_bound_expression(target, unique, reaching, static_fields, usages, pages);
                Self::seed_bound_expression(value, unique, reaching, static_fields, usages, pages);
            }
            SemanticStatementKind::Expression { value } => {
                Self::seed_bound_expression(value, unique, reaching, static_fields, usages, pages);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::seed_bound_expression(value, unique, reaching, static_fields, usages, pages);
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::seed_bound_expression(value, unique, reaching, static_fields, usages, pages);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::seed_bound_expression(
                        argument,
                        unique,
                        reaching,
                        static_fields,
                        usages,
                        pages,
                    );
                }
            }
            _ => {}
        }
    }

    fn seed_bound_expression(
        expression: &SemanticExpression,
        unique: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &mut IndexMap<i32, Arc<SemanticExpression>>,
        static_fields: Option<i64>,
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        pages: &HashSet<u64>,
    ) {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && (name.as_ref() == "load.unknown" || name.as_ref() == "load.compound")
            && !arguments.is_empty()
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
        {
            let local_id = *id;
            if Self::is_unbound_page_base(&Arc::new(arguments[0].clone()), reaching)
                && let Some(Some(bound)) = unique.get(&local_id)
                && Self::bound_seed_applies(bound, expression, static_fields, usages, pages)
            {
                reaching.insert(local_id, bound.clone());
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::seed_bound_expression(left, unique, reaching, static_fields, usages, pages);
                Self::seed_bound_expression(right, unique, reaching, static_fields, usages, pages);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::seed_bound_expression(
                    operand,
                    unique,
                    reaching,
                    static_fields,
                    usages,
                    pages,
                );
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::seed_bound_expression(
                        receiver,
                        unique,
                        reaching,
                        static_fields,
                        usages,
                        pages,
                    );
                }
                for argument in arguments.iter() {
                    Self::seed_bound_expression(
                        argument,
                        unique,
                        reaching,
                        static_fields,
                        usages,
                        pages,
                    );
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::seed_bound_expression(
                    receiver,
                    unique,
                    reaching,
                    static_fields,
                    usages,
                    pages,
                );
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::seed_bound_expression(array, unique, reaching, static_fields, usages, pages);
                Self::seed_bound_expression(index, unique, reaching, static_fields, usages, pages);
                if let Some(trailing) = second {
                    Self::seed_bound_expression(
                        trailing,
                        unique,
                        reaching,
                        static_fields,
                        usages,
                        pages,
                    );
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::seed_bound_expression(
                        argument,
                        unique,
                        reaching,
                        static_fields,
                        usages,
                        pages,
                    );
                }
            }
            _ => {}
        }
    }

    fn bound_seed_applies(
        bound: &SemanticExpression,
        load: &SemanticExpression,
        static_fields: Option<i64>,
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        pages: &HashSet<u64>,
    ) -> bool {
        if Self::is_type_info(bound) {
            return Self::type_info_seed_applies(load, static_fields);
        }
        matches!(bound.kind, SemanticExpressionKind::Field { .. })
            && Self::field_seed_applies(load, usages, pages)
    }

    fn type_info_seed_applies(load: &SemanticExpression, static_fields: Option<i64>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        if arguments.len() == 1 {
            return true;
        }
        arguments.len() >= 2
            && static_fields.is_some_and(|displacement| {
                SemanticConstants::try_int64(&arguments[1])
                    .is_some_and(|offset| offset == displacement)
            })
    }

    fn field_seed_applies(
        load: &SemanticExpression,
        usages: Option<&(dyn IUsageAddressLookup + Send + Sync)>,
        pages: &HashSet<u64>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return false;
        };
        if arguments.len() == 1 {
            return true;
        }
        if arguments.len() < 2 {
            return false;
        }
        let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
            return false;
        };
        if offset < 0 {
            return false;
        }
        match usages {
            None => true,
            Some(usages) => Self::try_unique_page(usages, pages, offset).is_none(),
        }
    }

    fn note_bound(
        unique: &mut IndexMap<i32, Option<Arc<SemanticExpression>>>,
        local_id: i32,
        bound: Arc<SemanticExpression>,
    ) {
        match unique.get(&local_id) {
            None => {
                unique.insert(local_id, Some(bound));
            }
            Some(existing) => {
                let stale = match existing {
                    None => true,
                    Some(existing) => !Self::same_bound(existing, &bound),
                };
                if stale {
                    unique.insert(local_id, None);
                }
            }
        }
    }

    fn same_bound(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        if Self::is_type_info(left) && Self::is_type_info(right) {
            return match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::RuntimeIntrinsic { name: a, .. },
                    SemanticExpressionKind::RuntimeIntrinsic { name: b, .. },
                ) => a == b,
                _ => false,
            };
        }
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Field {
                    key: ka,
                    is_static: sa,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: kb,
                    is_static: sb,
                    ..
                },
            ) => ka == kb && sa == sb,
            _ => false,
        }
    }
}
