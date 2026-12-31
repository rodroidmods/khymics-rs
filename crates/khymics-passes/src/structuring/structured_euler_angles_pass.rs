//! Port of `Khymics.Decompiler/Structuring/StructuredEulerAnglesPass.cs` (256 lines):
//! 晚到的 `Quaternion.Euler`。语义层看见实参时分量常常还是一次打包存储或一串栈上写；
//! 到这里分量才拼回 `new Vector3(…)`、逐分量向量运算才整颗还原成运算符，留下的
//! `Quaternion.Internal_FromEulerRad(…)` 才看得出是度数乘 Deg2Rad。
//!
//! NOTE(port): C# `context.FieldLookup as ITrivialConstructorLookup` /
//! `as IMethodDeclarationLookup` 在 Rust 无 trait 对象向下转型：两面由
//! `with_lookups` 槽位持有（默认 `None`，等价于转型失败）；管道装配把同一
//! 适配器的各面分开传入后即接回。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::FieldKey;

use crate::semantics::euler_degrees::EulerDegrees;
use crate::semantics::float_bit_pattern_folding::IMethodDeclarationLookup;
use crate::semantics::quaternion_euler_folding::QuaternionEulerFolding;
use crate::semantics::semantic_resolvers::ITrivialConstructorLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredEulerAnglesPass : IStructuredResugaringPass`。
pub struct StructuredEulerAnglesPass {
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
}

impl Default for StructuredEulerAnglesPass {
    fn default() -> Self {
        Self {
            constructors: None,
            methods: None,
        }
    }
}

impl StructuredEulerAnglesPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 槽位装配（见文件头 NOTE(port)）。
    pub fn with_lookups(
        mut self,
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
        methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
    ) -> Self {
        self.constructors = constructors;
        self.methods = methods;
        self
    }
}

impl IStructuredResugaringPass for StructuredEulerAnglesPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let constructors_face = self
            .constructors
            .clone()
            .or_else(|| context.trivial_constructors.clone());
        let constructors = constructors_face.as_deref();
        let methods_face = self
            .methods
            .clone()
            .or_else(|| context.method_declarations.clone());
        let methods = methods_face.as_deref();
        let radians = radian_locals(&body);
        let degree_locals = degree_locals(&body, &radians, constructors);
        let changed = Cell::new(false);
        let result = StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
                    return expression;
                };
                if arguments.len() != 1 || !QuaternionEulerFolding::is_from_euler_rad(&expression) {
                    return expression;
                }
                let argument_arc = Arc::new(arguments[0].clone());
                let Some(degrees) = degrees(&argument_arc, &radians, &degree_locals, constructors)
                else {
                    return expression;
                };
                let degree_values: Vec<SemanticExpression> =
                    degrees.iter().map(|d| (**d).clone()).collect();
                match QuaternionEulerFolding::euler(&degree_values, &expression, methods) {
                    Some(rewritten) => {
                        changed.set(true);
                        rewritten
                    }
                    None => expression,
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        if !changed.get() {
            return body;
        }
        if degree_locals.is_empty() {
            return Box::new(result);
        }
        // 换成度数的局部：每次定义去掉乘的 Deg2Rad（读它的调用上面都已换成 Euler）。
        let mapped = StructuredExpressionMap::map(
            &result,
            &|expression: Arc<SemanticExpression>| expression,
            Some(&|statement: &SemanticStatement| {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && degree_locals.contains(id)
                    && let Some(degrees) = EulerDegrees::component(value, None)
                {
                    return SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: degrees,
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
                statement.clone()
            }),
        );
        Box::new(mapped)
    }
}

fn captured_locals(body: &StructuredStatement) -> HashSet<i32> {
    let mut captured = HashSet::new();
    for node in StructuredExpressionWalk::all(body) {
        if let SemanticExpressionKind::Lambda {
            body: lambda_body, ..
        } = &node.kind
        {
            for statement in lambda_body.iter() {
                for root in CoreWalk::roots(statement) {
                    for inner in CoreWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                            captured.insert(*id);
                        }
                    }
                }
            }
        }
    }
    captured
}

/// C# `DegreeLocals`。
fn degree_locals(
    body: &StructuredStatement,
    radians: &HashMap<i32, Arc<SemanticExpression>>,
    constructors: Option<&(dyn ITrivialConstructorLookup + Send + Sync)>,
) -> HashSet<i32> {
    let occurrences = StructuredExpressionWalk::count_locals(body);
    let captured = captured_locals(body);
    let mut definitions: HashMap<i32, i32> = HashMap::new();
    let mut placeholders: HashMap<i32, i32> = HashMap::new();
    for statement in StructuredExpressionWalk::semantics(body) {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            if EulerDegrees::component(value, None).is_some() {
                *definitions.entry(*id).or_insert(0) += 1;
            } else if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
                && matches!(name.as_ref(), "Uninitialized" | "Default")
                && arguments.is_empty()
            {
                *placeholders.entry(*id).or_insert(0) += 1;
            }
        }
    }

    let calls: Vec<Arc<SemanticExpression>> = StructuredExpressionWalk::all(body)
        .into_iter()
        .filter(|node| {
            matches!(&node.kind, SemanticExpressionKind::Call { arguments, .. } if arguments.len() == 1 && matches!(arguments[0].kind, SemanticExpressionKind::NewObject { .. }))
                && QuaternionEulerFolding::is_from_euler_rad(node)
        })
        .collect();
    let mut lanes: HashMap<i32, i32> = HashMap::new();
    for call in &calls {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            continue;
        };
        let created = Arc::new(arguments[0].clone());
        for lane in lanes_of(&created, constructors) {
            if let SemanticExpressionKind::Local { id, .. } = &lane.kind {
                *lanes.entry(*id).or_insert(0) += 1;
            }
        }
    }

    let mut candidates: HashSet<i32> = definitions
        .keys()
        .copied()
        .filter(|id| {
            !radians.contains_key(id)
                && !captured.contains(id)
                && lanes.get(id).copied().unwrap_or(0) > 0
                && definitions.get(id).copied().unwrap_or(0)
                    + placeholders.get(id).copied().unwrap_or(0)
                    + lanes.get(id).copied().unwrap_or(0)
                    == occurrences.get(id).copied().unwrap_or(0)
        })
        .collect();
    while !candidates.is_empty() {
        let mut failed: HashSet<i32> = HashSet::new();
        for call in &calls {
            let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
                continue;
            };
            let argument_arc = Arc::new(arguments[0].clone());
            if degrees(&argument_arc, radians, &candidates, constructors).is_none() {
                for node in CoreWalk::all(Some(&argument_arc)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind
                        && candidates.contains(id)
                    {
                        failed.insert(*id);
                    }
                }
            }
        }
        if failed.is_empty() {
            break;
        }
        candidates.retain(|id| !failed.contains(id));
    }
    candidates
}

/// C# `Degrees`。
fn degrees(
    argument: &SemanticExpression,
    radians: &HashMap<i32, Arc<SemanticExpression>>,
    degree_locals: &HashSet<i32>,
    constructors: Option<&(dyn ITrivialConstructorLookup + Send + Sync)>,
) -> Option<Vec<Arc<SemanticExpression>>> {
    if let Some(whole) = EulerDegrees::whole(argument) {
        return Some(vec![whole]);
    }
    let radian = |local: &SemanticExpression| -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return None;
        };
        match radians.get(id) {
            Some(found) => Some(found.clone()),
            None if degree_locals.contains(id) => Some(Arc::new(local.clone())),
            None => None,
        }
    };
    let SemanticExpressionKind::NewObject { .. } = &argument.kind else {
        return None;
    };
    let created = Arc::new(argument.clone());
    let lanes = lanes_of(&created, constructors);
    if lanes.len() != 3 {
        return None;
    }
    let pitch = EulerDegrees::component(&lanes[0], Some(&radian))?;
    let yaw = EulerDegrees::component(&lanes[1], Some(&radian))?;
    let roll = EulerDegrees::component(&lanes[2], Some(&radian))?;
    Some(vec![pitch, yaw, roll])
}

/// C# `Lanes`。
fn lanes_of(
    created: &SemanticExpression,
    constructors: Option<&(dyn ITrivialConstructorLookup + Send + Sync)>,
) -> Vec<Arc<SemanticExpression>> {
    let SemanticExpressionKind::NewObject {
        object_type,
        arguments,
        members,
        ..
    } = &created.kind
    else {
        return Vec::new();
    };
    let member_keys: Vec<FieldKey> = if members.is_empty() {
        if !matches!(arguments.len(), 1 | 2) {
            return arguments.iter().map(|a| Arc::new(a.clone())).collect();
        }
        let Some(assigned) = constructors
            .and_then(|c| c.trivial_constructor_fields(object_type, arguments.len() as i32))
        else {
            return arguments.iter().map(|a| Arc::new(a.clone())).collect();
        };
        if assigned.len() != arguments.len() {
            return arguments.iter().map(|a| Arc::new(a.clone())).collect();
        }
        assigned.iter().cloned().collect()
    } else {
        members.iter().cloned().collect()
    };

    fn lane(
        name: &str,
        member_keys: &[FieldKey],
        arguments: &[SemanticExpression],
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        match member_keys.iter().position(|m| m.name.as_ref() == name) {
            Some(at) => Arc::new(arguments[at].clone()),
            None => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(0f32),
                    written_to_register: false,
                },
                TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
                evidence.clone(),
            )),
        }
    }

    if member_keys
        .iter()
        .all(|m| matches!(m.name.as_ref(), "x" | "y" | "z"))
    {
        vec![
            lane("x", &member_keys, arguments, &created.evidence),
            lane("y", &member_keys, arguments, &created.evidence),
            lane("z", &member_keys, arguments, &created.evidence),
        ]
    } else {
        Vec::new()
    }
}

/// C# `RadianLocals`。
fn radian_locals(body: &StructuredStatement) -> HashMap<i32, Arc<SemanticExpression>> {
    let captured = captured_locals(body);
    let occurrences = StructuredExpressionWalk::count_locals(body);
    let mut radians: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    let mut blocks: Vec<&StructuredStatement> = Vec::new();
    collect_blocks(body, &mut blocks);
    for block in blocks {
        let StructuredStatement::Block { statements, .. } = block else {
            continue;
        };
        for index in 0..statements.len() {
            let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = &statements[index]
            else {
                continue;
            };
            let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::Binary { .. } = &value.kind else {
                continue;
            };
            if captured.contains(local_id) {
                continue;
            }
            let Some(degrees) = EulerDegrees::component(value, None) else {
                continue;
            };
            let degrees_ok = match &degrees.kind {
                SemanticExpressionKind::Local { id: held, .. } => !captured.contains(held),
                SemanticExpressionKind::Parameter { .. } => true,
                _ => false,
            };
            if !degrees_ok {
                continue;
            }
            let reads: Vec<i32> = statements[index + 1..]
                .iter()
                .map(|item| {
                    StructuredExpressionWalk::count_locals(item)
                        .get(local_id)
                        .copied()
                        .unwrap_or(0)
                })
                .collect();
            let last_positive = reads.iter().rposition(|count| *count > 0);
            let span_len = last_positive.map(|p| p + 1).unwrap_or(0);
            let total: i32 = reads.iter().sum();
            if 1 + total == occurrences.get(local_id).copied().unwrap_or(0) {
                let span = &statements[index + 1..index + 1 + span_len];
                let same_degrees = same_predicate(degrees.clone());
                // `target` 本身即局部表达式；C# `Same(local)` 比 Id。
                let same_l = same_predicate(target.clone());
                if !span.iter().any(|item| {
                    StructuredLocalWrites::writes_same(item, &same_l)
                        || StructuredLocalWrites::writes_same(item, &same_degrees)
                        || labelled(item)
                }) {
                    radians.insert(*local_id, degrees);
                }
            }
        }
    }
    radians
}

/// C# `Same(variable)` 谓词。
fn same_predicate(variable: Arc<SemanticExpression>) -> impl Fn(&SemanticExpression) -> bool {
    move |expression: &SemanticExpression| match (&variable.kind, &expression.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn labelled(statement: &StructuredStatement) -> bool {
    if matches!(statement, StructuredStatement::Label { .. }) {
        return true;
    }
    children_refs(statement).iter().any(|child| labelled(child))
}

fn collect_blocks<'a>(
    statement: &'a StructuredStatement,
    output: &mut Vec<&'a StructuredStatement>,
) {
    if matches!(statement, StructuredStatement::Block { .. }) {
        output.push(statement);
    }
    for child in children_refs(statement) {
        collect_blocks(child, output);
    }
}

/// C# 私有 `Children`（本趟口径，与 `StructuredBlocks.Children` 在 Try 面不同：
/// Try 只 Body/Handler）。
fn children_refs(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    body.as_ref()
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try { body, handler, .. } => {
            vec![body.as_ref(), handler.as_ref()]
        }
        _ => Vec::new(),
    }
}
