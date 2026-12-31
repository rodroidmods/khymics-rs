//! Port of `Khymics.Decompiler/Structuring/StructuredComponentwiseVectorPass.cs`
//! (2643 lines): 逐分量写出的向量运算写回运算符——`new Vector3(p.x + f.x * 0.5f, …)`
//! → `p + f * 0.5f`。收的类型：值类型、实例字段全是同宽浮点、有一个平凡构造器按布局
//! 顺序逐个写这些字段（`ITrivialConstructorLookup`），并且 metadata 里它自己声明了用到
//! 的那个运算符（`IOperatorDeclarationLookup`）。构造之前先把分量局部拼回向量
//! （`Regrouping` / Webs 文件的 `WebRegrouping`）。
//!
//! partial 布局：本文件声明 `StructuredComponentwiseVectorPass` 本体（`Census`/`Count`/
//! `Aliases`/`Constructed`、`ForwardShuffledLanes`/`ForwardAdjacentConstructedLanes`/
//! `NoMutationBeforeLastUse`、`Regrouping`、`Functions`、`Lifter` 与主 `Rewrite`）；
//! `.Webs.cs` 的成员在兄弟模块 `structured_componentwise_vector_pass_webs` 里以
//! `pub(crate)` 的 `SplitVectorTemporary` / `WebRegrouping` / `ComponentMath` 落地，
//! 主文件调用之（`SplitVectorTemporary::project` 亦由本文件 `IsComponent` /
//! `Lifter::component_of_operator` 调用）。
//!
//! NOTE(port): C# `context.FieldLookup as ITrivialConstructorLookup` /
//! `as IOperatorDeclarationLookup` / `as IMethodDeclarationLookup` 在 Rust 无 trait 对象
//! 向下转型：`fields` 面回落到 `context.field_lookup`，其余三面由本趟结构体槽位持有
//! （`with_lookups` 接线，默认 `None`）。三面任一缺失时 `rewrite_core` 按 C# 原式返回
//! 原体（`fields is not ITrivialConstructorLookup` 等判据的等价面）；管道装配把同一
//! 适配器的各面分开传入后即接回。

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExprMap, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use crate::semantics::by_ref_field_address_folding::ByRefFieldAddressFolding;
use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::known_vector_constants::KnownVectorConstants;
use crate::semantics::operator_declarations::{
    IMethodDeclarationLookup, IOperatorDeclarationLookup,
};
use crate::semantics::semantic_dump::SemanticDump;
use crate::semantics::semantic_resolvers::{IInstanceFieldLookup, ITrivialConstructorLookup};

use super::float_polynomial::FloatPolynomial;
use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_componentwise_vector_pass_webs::{
    ComponentMath, SplitVectorTemporary, WebRegrouping,
};
use super::structured_dump::StructuredDump;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IStructuredResugaringPass, IValueFunctionTemplates, StructuredResugaringContext,
    ValueFunctionTemplate,
};
use super::value_function_templates::ValueFunctionTemplates;

/// 一趟最多拼回的分量组数：每拼一组重新普查一次方法体，防的是病态大方法里反复普查的开销。
const MAX_REGROUPS: usize = 64;

/// owned 值（`&Arc<SemanticExpression>` → `SemanticExpression`）。
fn owned(expression: &Arc<SemanticExpression>) -> SemanticExpression {
    (**expression).clone()
}

/// 值的 `Arc` 包裹面（集合元素是值、子表达式多为 `Arc` 的场所用）。
fn arc_of(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    Arc::new(expression.clone())
}

fn field_expr(
    key: FieldKey,
    receiver: Option<Arc<SemanticExpression>>,
    is_static: bool,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        },
        ty,
        evidence,
    ))
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    ))
}

/// C# `new SemanticExpression.Call(method, displayName, receiver, arguments, dispatch, type, evidence, parameterTypes?)`。
fn call_expr(
    method: MethodKey,
    display_name: &str,
    receiver: Option<Arc<SemanticExpression>>,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
    parameter_types: Vec<TypeConstraint>,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Call {
            method: Some(method),
            display_name: Arc::from(display_name),
            receiver,
            arguments: Arc::from(arguments),
            dispatch: CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
            inlined_accessor: InlinedAccessorKind::None,
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: false,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        ty,
        evidence,
    ))
}

/// C# `new SemanticExpression.NewObject(objectType, arguments, type, evidence)`（成员表为空）。
fn new_object_expr(
    object_type: TypeKey,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::NewObject {
            object_type,
            arguments: Arc::from(arguments),
            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
            members: Arc::from(Vec::<FieldKey>::new()),
            collection_items: Arc::from(Vec::new()),
        },
        ty,
        evidence,
    ))
}

fn semantic_stmt(statement: SemanticStatement, evidence: EvidenceSet) -> StructuredStatement {
    StructuredStatement::Semantic {
        statement,
        evidence,
    }
}

fn assign_semantic(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
        Some(*id)
    } else {
        None
    }
}

fn is_local_id(expression: &SemanticExpression, id: i32) -> bool {
    local_id_of(expression) == Some(id)
}

fn float_width(ty: &TypeConstraint) -> Option<i32> {
    if let TypeConstraint::Float { width, .. } = ty {
        Some(*width)
    } else {
        None
    }
}

fn const_to_f64(value: &ConstValue) -> Option<f64> {
    match value {
        ConstValue::F32(v) => Some(*v as f64),
        ConstValue::F64(v) => Some(*v),
        _ => None,
    }
}

/// 裸块的语句表（非块为 `None`）。
fn block_statements(statement: &StructuredStatement) -> Option<&[StructuredStatement]> {
    if let StructuredStatement::Block { statements, .. } = statement {
        Some(statements)
    } else {
        None
    }
}

/// 节点地址身份（C# 引用相等在块身份上的等价面，见 `if_join_resugar_pass_holes` 口径）。
fn stmt_addr(statement: &StructuredStatement) -> usize {
    statement as *const StructuredStatement as usize
}

/// `StructuredBlocks.Children` 的引用面（裸块本身、两臂、循环/using 体、switch 各臂与
/// default、try 体/处理块/子句/finally），按出现顺序。
fn children_refs<'a>(statement: &'a StructuredStatement) -> Vec<&'a StructuredStatement> {
    match statement {
        StructuredStatement::Block { .. } => vec![statement],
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
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            is_finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
                if let Some(finally_block) = finally {
                    children.push(finally_block.as_ref());
                } else if *is_finally {
                    children.push(handler.as_ref());
                }
                return children;
            }
            children.push(handler.as_ref());
            if let Some(finally_block) = finally
                && !std::ptr::eq(finally_block.as_ref(), handler.as_ref())
            {
                children.push(finally_block.as_ref());
            }
            children
        }
        _ => Vec::new(),
    }
}

/// `block with { Statements = … }`。
fn block_with(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => block.clone(),
    }
}

/// `IL2CPP_TRACE_TEMPLATES=1`（C# 静态只读字段）。
fn trace_templates() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_TEMPLATES") == Some("1"))
}

/// C# `StructuredComponentwiseVectorPass : IStructuredResugaringPass`。
pub struct StructuredComponentwiseVectorPass {
    /// 见文件头 NOTE(port)：各查找面槽位（默认全 `None`）。
    fields: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
    constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
    operators: Option<Arc<dyn IOperatorDeclarationLookup + Send + Sync>>,
    methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
}

impl Default for StructuredComponentwiseVectorPass {
    fn default() -> Self {
        Self {
            fields: None,
            constructors: None,
            operators: None,
            methods: None,
        }
    }
}

impl StructuredComponentwiseVectorPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// NOTE(port): 槽位接线面（C# 无对应构造——C# 经 `context.FieldLookup` 向下转型
    /// 取三面；Rust 侧由装配点把同一适配器的各面分开传入）。
    pub fn with_lookups(
        fields: Option<Arc<dyn IInstanceFieldLookup + Send + Sync>>,
        constructors: Option<Arc<dyn ITrivialConstructorLookup + Send + Sync>>,
        operators: Option<Arc<dyn IOperatorDeclarationLookup + Send + Sync>>,
        methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
    ) -> Self {
        Self {
            fields,
            constructors,
            operators,
            methods,
        }
    }

    /// 收成属性要本游戏 metadata 里有那个取值器（裁剪过的游戏里没有的源码没调过）；
    /// 查不了 metadata 时照旧。C# `DeclaresGetter(IMethodDeclarationLookup?, TypeKey, string)`。
    pub(crate) fn declares_getter(
        methods: Option<&dyn IMethodDeclarationLookup>,
        owner: &TypeKey,
        getter: &str,
    ) -> bool {
        match methods {
            None => true,
            Some(methods) => methods.declares_method(owner, getter, false, &[]),
        }
    }
}

impl IStructuredResugaringPass for StructuredComponentwiseVectorPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(self.rewrite_core(*body, context))
    }
}

impl StructuredComponentwiseVectorPass {
    fn rewrite_core(
        &self,
        body: StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        // NOTE(port): C# `context.FieldLookup is ITrivialConstructorLookup constructors
        // && is IOperatorDeclarationLookup operators` 的等价面（见文件头 NOTE）。
        let fields_from_context = context.field_lookup.as_deref();
        let fields_slot = self.fields.as_deref();
        let fields: &dyn IInstanceFieldLookup = match (fields_slot, fields_from_context) {
            (Some(fields), _) => fields,
            (None, Some(fields)) => fields,
            (None, None) => return body,
        };
        let constructors_face = self
            .constructors
            .clone()
            .or_else(|| context.trivial_constructors.clone());
        let Some(constructors) = constructors_face.as_deref() else {
            return body;
        };
        let operators_face = self.operators.clone().or_else(|| context.operators.clone());
        let Some(operators) = operators_face.as_deref() else {
            return body;
        };
        let methods_face = self
            .methods
            .clone()
            .or_else(|| context.operator_method_declarations.clone());
        let methods = methods_face.as_deref();
        let methods_plain: Option<&dyn IMethodDeclarationLookup> =
            methods.map(|m| m as &dyn IMethodDeclarationLookup);

        let declaring = context.semantic.method.declaring_type.clone();
        let functions =
            TemplateFunctions::new(context.functions.clone(), context.semantic.method.clone());
        let numbering = RefCell::new(StructuredLocalNumbering::new(&body));
        let mut body = body;
        let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
        let mut rounds = 0usize;
        let mut t_census = 0u128;
        let mut t_forward = 0u128;
        let mut t_split = 0u128;
        let mut t_regroup = 0u128;
        let mut t_merge = 0u128;
        let mut t_first = 0u128;
        let mut t_new_total = 0u128;
        let mut t_web = 0u128;
        let mut t_try_block = 0u128;
        let mut t_try_templates = 0u128;
        let mut t_reread = 0u128;
        let mut t_component = 0u128;
        let mut t_nested = 0u128;
        let mut t_slot = 0u128;
        let mut t_vtemplates = 0u128;
        let mut t_extend = 0u128;
        let mut t_bind = 0u128;
        let mut t_shape = 0u128;
        let mut n_try_block = 0u64;
        let mut n_try_templates = 0u64;
        let mut n_reread = 0u64;
        let mut n_component = 0u64;
        let mut n_nested = 0u64;
        let mut n_slot = 0u64;
        let mut n_vtemplates = 0u64;
        let mut n_extend = 0u64;
        let mut n_bind = 0u64;
        let mut n_shape = 0u64;
        let mut final_census: Option<Census> = None;
        for _round in 0..MAX_REGROUPS {
            rounds += 1;
            let t0 = std::time::Instant::now();
            let census = Self::count(&body);
            let aliases = Self::aliases(&census);
            let constructed = Self::constructed(&census);
            let lifter = Lifter::new(
                fields,
                constructors,
                operators,
                methods_plain,
                declaring.clone(),
                &aliases,
                &constructed,
                &functions,
            );
            t_census += t0.elapsed().as_micros();
            let t0 = std::time::Instant::now();
            if let Some(forwarded) = Self::forward_shuffled_lanes(&body, &census, &lifter) {
                t_forward += t0.elapsed().as_micros();
                body = forwarded;
                continue;
            }
            t_forward += t0.elapsed().as_micros();

            let t0 = std::time::Instant::now();
            if let Some(rejoined) = SplitVectorTemporary::new(&lifter, &body, &census).rewrite() {
                t_split += t0.elapsed().as_micros();
                body = rejoined;
                continue;
            }
            t_split += t0.elapsed().as_micros();

            let t0 = std::time::Instant::now();
            let grouping = Regrouping::new(&lifter, &body, &census, &numbering);
            let t_new = t0.elapsed().as_micros();
            let t1 = std::time::Instant::now();
            if let Some(without_scalar) = grouping.merge_lane_scalars(&body) {
                t_merge += t1.elapsed().as_micros();
                t_regroup += t0.elapsed().as_micros();
                body = without_scalar;
                continue;
            }
            t_merge += t1.elapsed().as_micros();

            let t2 = std::time::Instant::now();
            if let Some(regrouped) = grouping.rewrite_first(&body) {
                t_first += t2.elapsed().as_micros();
                t_regroup += t0.elapsed().as_micros();
                body = regrouped;
                continue;
            }
            t_first += t2.elapsed().as_micros();
            t_regroup += t0.elapsed().as_micros();
            t_new_total += t_new;
            let (micros, counts) = grouping.take_timers();
            t_try_block += micros[0];
            t_try_templates += micros[1];
            t_reread += micros[2];
            t_component += micros[3];
            t_nested += micros[4];
            t_slot += micros[5];
            t_vtemplates += micros[6];
            t_extend += micros[7];
            t_bind += micros[8];
            t_shape += micros[9];
            n_try_block += counts[0];
            n_try_templates += counts[1];
            n_reread += counts[2];
            n_component += counts[3];
            n_nested += counts[4];
            n_slot += counts[5];
            n_vtemplates += counts[6];
            n_extend += counts[7];
            n_bind += counts[8];
            n_shape += counts[9];
            drop(grouping);

            let t0 = std::time::Instant::now();
            if let Some(webbed) = WebRegrouping::new(&lifter, &body, &census, &numbering).rewrite()
            {
                t_web += t0.elapsed().as_micros();
                body = webbed;
                continue;
            }
            t_web += t0.elapsed().as_micros();

            final_census = Some(census);
            break;
        }
        if trace {
            eprintln!(
                "[component rounds={rounds}] census={:.1}ms forward={:.1}ms split={:.1}ms regroup={:.1}ms (new={:.1} merge={:.1} first={:.1}) web={:.1}ms",
                t_census as f64 / 1000.0,
                t_forward as f64 / 1000.0,
                t_split as f64 / 1000.0,
                t_regroup as f64 / 1000.0,
                t_new_total as f64 / 1000.0,
                t_merge as f64 / 1000.0,
                t_first as f64 / 1000.0,
                t_web as f64 / 1000.0,
            );
            if t_first > 50_000 {
                eprintln!(
                    "[component first-detail] {} try_block={:.1}ms(n={}) try_templates={:.1}ms(n={}) reread={:.1}ms(n={}) component={:.1}ms(n={}) nested={:.1}ms(n={}) | slot={:.1}ms(n={}) vtemplates={:.1}ms(n={}) extend={:.1}ms(n={}) bind={:.1}ms(n={}) shape={:.1}ms(n={})",
                    context.semantic.method,
                    t_try_block as f64 / 1000.0, n_try_block,
                    t_try_templates as f64 / 1000.0, n_try_templates,
                    t_reread as f64 / 1000.0, n_reread,
                    t_component as f64 / 1000.0, n_component,
                    t_nested as f64 / 1000.0, n_nested,
                    t_slot as f64 / 1000.0, n_slot,
                    t_vtemplates as f64 / 1000.0, n_vtemplates,
                    t_extend as f64 / 1000.0, n_extend,
                    t_bind as f64 / 1000.0, n_bind,
                    t_shape as f64 / 1000.0, n_shape,
                );
            }
        }

        let final_census = final_census.unwrap_or_else(|| Self::count(&body));
        let final_aliases = Self::aliases(&final_census);
        let final_constructed = Self::constructed(&final_census);
        let lifter = Lifter::new(
            fields,
            constructors,
            operators,
            methods_plain,
            declaring.clone(),
            &final_aliases,
            &final_constructed,
            &functions,
        );
        let changed = Cell::new(false);
        let t0 = std::time::Instant::now();
        let result = StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                let lifted = lifter
                    .try_lift(&expression)
                    .or_else(|| lifter.try_scalar(&expression));
                match lifted {
                    Some(lifted) => {
                        changed.set(true);
                        lifted
                    }
                    None => expression,
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let t_map = t0.elapsed().as_micros();
        let source = if changed.get() { result } else { body };
        let source_aliases = if changed.get() {
            Self::aliases(&Self::count(&source))
        } else {
            final_aliases
        };
        let t0 = std::time::Instant::now();
        let folded = ComponentMath::fold(source, &context.semantic, &source_aliases, methods_plain);
        let t_fold = t0.elapsed().as_micros();
        if trace {
            eprintln!(
                "[component final] map={:.1}ms fold={:.1}ms",
                t_map as f64 / 1000.0,
                t_fold as f64 / 1000.0
            );
        }
        folded
    }
}

/// 方法体里各局部被写的次数、只写一次时写的值，以及写过的形参。写包括整颗赋值；值类型局部 /
/// 形参里的字段写（逐层，`p.z = 5` 改的就是 p）、for / foreach / using / catch 的定义、
/// 按地址交给调用（ref / out 实参，值类型接收者上可能改 this 的实例调用）都按两次算。
///
/// C# `internal sealed record Census(...)`，公开面供 `structured_integer_bits_pass` /
/// `structured_remainder_pass` 改用本普查（其 `CensusLocal` 镜像的 `Count` 等价物：
/// `StructuredComponentwiseVectorPass::count(&body)`，`values` 同为
/// `HashMap<i32, Arc<SemanticExpression>>`）。
pub struct Census {
    pub writes: HashMap<i32, i32>,
    pub values: HashMap<i32, Arc<SemanticExpression>>,
    pub parameters: HashSet<i32>,
    /// 按语句先后，局部有读排在定义之前的（循环上一圈的值）。
    pub read_before_definition: HashSet<i32>,
    /// 只赋值一次的局部定义的那一句，它读到的局部里哪些的写全都排在这句之前（汇合之后不再变的 `curPos2`）。
    pub settled_at_definition: HashMap<i32, HashSet<i32>>,
    /// 方法体内是否存在可能改写堆字段的调用、存储或间接写。
    pub has_heap_mutation: bool,
    /// 方法体内被直接赋值写过的字段名集合。
    pub written_field_names: HashSet<String>,
}

impl Census {
    /// 按语句先后，局部没有读排在定义之前的。
    pub fn reads_follow_definition(&self, id: i32) -> bool {
        !self.read_before_definition.contains(&id)
    }
}

impl StructuredComponentwiseVectorPass {
    /// C# `internal static Census Count(StructuredStatement.Block body)`。
    pub fn count(body: &StructuredStatement) -> Census {
        let mut census = Census {
            writes: HashMap::new(),
            values: HashMap::new(),
            parameters: HashSet::new(),
            read_before_definition: HashSet::new(),
            settled_at_definition: HashMap::new(),
            has_heap_mutation: false,
            written_field_names: HashSet::new(),
        };
        census_visit(&mut census, body);
        census_order(&mut census, body);
        census_final_sweep(&mut census, body);
        census
    }
}

fn census_write(
    census: &mut Census,
    target: &SemanticExpression,
    value: Option<&Arc<SemanticExpression>>,
    times: i32,
) {
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => {
            *census.writes.entry(*id).or_insert(0) += times;
            if let Some(value) = value {
                census.values.insert(*id, value.clone());
            }
        }
        SemanticExpressionKind::Parameter { index, .. } => {
            census.parameters.insert(*index);
        }
        SemanticExpressionKind::Field { key, .. } => {
            census.written_field_names.insert(key.name.to_string());
            if let Some(root) = StructuredLocalWrites::stack_root(target) {
                census_write(census, &root, None, 2);
            } else {
                census.has_heap_mutation = true;
            }
        }
        SemanticExpressionKind::ArrayElement { .. }
        | SemanticExpressionKind::Dereference { .. } => {
            census.has_heap_mutation = true;
        }
        _ => {}
    }
}

fn census_write_assign(census: &mut Census, statement: &SemanticStatement, times: i32) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
        // C# For 的初值/步进按 `Write(target, value)`：初值 times=1 带值，步进 times=2 且不带值。
        let value = if times == 1 { Some(value) } else { None };
        census_write(census, target, value, times);
    }
}

// 值类型局部上调实例方法按引用拿 this，可能改它（`v.Normalize()`、`e.MoveNext()`）。读成员的取值不算；Unity 数学值类型上有返回值的
// 实例方法（`m.MultiplyVector(v)`、`q.ToEulerAngles()`）按 API 契约只算不改——会改接收者的（Normalize、Set、Scale）都没有返回值。
fn census_receivers(census: &mut Census, statement: &SemanticStatement) {
    if matches!(
        statement.kind,
        SemanticStatementKind::StoreIntrinsic { .. } | SemanticStatementKind::MemoryFence { .. }
    ) {
        census.has_heap_mutation = true;
    }

    CoreWalk::for_each_statement(statement, &mut |node| {
        // 值类型局部上调实例方法按引用拿 this，可能改它（两条判据相互独立，C# 同式）。
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            inlined_accessor: InlinedAccessorKind::None,
            method: Some(method),
            ..
        } = &node.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            && !method.name.starts_with("get_")
            && !method.name.starts_with("op_")
            && !(census_call_returns_value(&node.ty)
                && method.declaring_type.namespace.as_ref() == "UnityEngine"
                && matches!(
                    method.declaring_type.name.as_ref(),
                    "Vector2" | "Vector3" | "Vector4" | "Quaternion" | "Color" | "Matrix4x4"
                ))
        {
            let mutated = (**receiver).clone();
            census_write(census, &mutated, None, 2);
        }
        match &node.kind {
            SemanticExpressionKind::Call {
                inlined_accessor, ..
            } if *inlined_accessor != InlinedAccessorKind::Getter
                && !KnownPureCalls::is_pure(node)
                && !KnownPureCalls::is_read_only(node) =>
            {
                census.has_heap_mutation = true;
            }
            SemanticExpressionKind::NewObject { .. }
                if !KnownPureCalls::is_pure_new_object(node) =>
            {
                census.has_heap_mutation = true;
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                ) =>
            {
                let operand = (**operand).clone();
                census_write(census, &operand, None, 2);
            }
            SemanticExpressionKind::AddressOf { target } => {
                let target = (**target).clone();
                census_write(census, &target, None, 2);
                census.has_heap_mutation = true;
            }
            _ => {}
        }
    });
}

/// C# `!(node.Type is not (Unknown or ManagedValue { Type: { Namespace: "System", Name: "Void" } }))`。
fn census_call_returns_value(ty: &TypeConstraint) -> bool {
    !matches!(ty, TypeConstraint::Unknown { .. })
        && !matches!(
            ty,
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void"
        )
}

fn census_visit(census: &mut Census, statement: &StructuredStatement) {
    if let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
    {
        census_receivers(census, semantic);
    }

    match statement {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } => {
            census_write(census, target, Some(value), 1);
        }
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                census_visit(census, item);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            census_visit(census, then);
            if let Some(otherwise) = otherwise {
                census_visit(census, otherwise);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            census_visit(census, body);
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            census_write_assign(census, initializer, 1);
            for extra in extra_initializers.iter() {
                census_write_assign(census, extra, 1);
            }
            census_write_assign(census, iterator, 2);
            for extra in extra_iterators.iter() {
                census_write_assign(census, extra, 2);
            }
            census_visit(census, body);
        }
        StructuredStatement::ForEach { item, body, .. } => {
            if let Some(item) = item {
                let item = (**item).clone();
                census_write(census, &item, None, 2);
            }
            census_visit(census, body);
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            ..
        } => {
            census_write(census, resource, Some(initializer), 1);
            census_visit(census, body);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    census_visit(census, body);
                }
            }
            census_visit(census, default);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            catches,
            finally,
            ..
        } => {
            census_visit(census, body);
            if let Some(caught) = exception {
                let caught = (**caught).clone();
                census_write(census, &caught, None, 2);
            }
            census_visit(census, handler);
            if !catches.is_empty() {
                for clause in catches.iter() {
                    if let Some(clause_exception) = &clause.exception {
                        let clause_exception = (**clause_exception).clone();
                        census_write(census, &clause_exception, None, 2);
                    }
                    census_visit(census, &clause.body);
                }
            }
            if let Some(fin) = finally {
                census_visit(census, fin);
            }
        }
        _ => {}
    }
}

struct CensusOrder {
    defined: HashSet<i32>,
    early_reads: HashSet<i32>,
    written: HashMap<i32, i32>,
    settled: HashMap<i32, HashSet<i32>>,
}

fn census_order(census: &mut Census, body: &StructuredStatement) {
    let mut order = CensusOrder {
        defined: HashSet::new(),
        early_reads: HashSet::new(),
        written: HashMap::new(),
        settled: HashMap::new(),
    };
    census_order_visit(census, &mut order, body);
    census.read_before_definition = order.early_reads;
    census.settled_at_definition = order.settled;
}

fn census_order_visit(census: &Census, order: &mut CensusOrder, statement: &StructuredStatement) {
    if let StructuredStatement::Semantic {
        statement: semantic,
        ..
    } = statement
    {
        let assigned = if let SemanticStatementKind::Assign { target, .. } = &semantic.kind {
            local_id_of(target)
        } else {
            None
        };
        let mut reads: Vec<i32> = Vec::new();
        match &semantic.kind {
            SemanticStatementKind::Assign { target, value }
                if local_id_of(target).is_some() =>
            {
                CoreWalk::for_each(Some(value), &mut |node| {
                    if let Some(id) = local_id_of(node) {
                        reads.push(id);
                    }
                });
            }
            _ => {
                CoreWalk::for_each_statement(semantic, &mut |node| {
                    if let Some(id) = local_id_of(node) {
                        reads.push(id);
                    }
                });
            }
        }
        for read in &reads {
            if !order.defined.contains(read) {
                order.early_reads.insert(*read);
            }
        }
        if let Some(id) = assigned {
            let settled: HashSet<i32> = reads
                .iter()
                .copied()
                .filter(|read| {
                    order.written.get(read).copied().unwrap_or(0)
                        == census.writes.get(read).copied().unwrap_or(0)
                })
                .collect();
            order.settled.insert(id, settled);
            *order.written.entry(id).or_insert(0) += 1;
            order.defined.insert(id);
        }
        return;
    }

    match statement {
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                census_order_visit(census, order, item);
            }
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            CoreWalk::for_each(Some(condition), &mut |read| {
                if let Some(id) = local_id_of(read)
                    && !order.defined.contains(&id)
                {
                    order.early_reads.insert(id);
                }
            });
            let before = order.defined.clone();
            census_order_visit(census, order, then);
            let after_then = order.defined.clone();
            order.defined = before;
            if let Some(otherwise) = otherwise {
                census_order_visit(census, order, otherwise);
                order.defined = order.defined.intersection(&after_then).copied().collect();
            }
        }
        _ => {
            // 其余复合语句里的定义不算「排在前面」：里面的读一律算早读，保守。
            StructuredExpressionWalk::for_each(statement, &mut |read| {
                if let Some(id) = local_id_of(read)
                    && !order.defined.contains(&id)
                {
                    order.early_reads.insert(id);
                }
            });
        }
    }
}

fn census_final_sweep(census: &mut Census, body: &StructuredStatement) {
    StructuredExpressionWalk::for_each(body, &mut |node| {
        match &node.kind {
            SemanticExpressionKind::Call {
                method,
                parameter_types,
                arguments,
                receiver,
                ..
            } => {
                let unresolved = method.is_none() && parameter_types.is_empty();
                for (slot, argument) in arguments.iter().enumerate() {
                    if (unresolved
                        && !matches!(
                            argument.ty,
                            TypeConstraint::Integer { .. }
                                | TypeConstraint::Float { .. }
                                | TypeConstraint::ManagedReference { .. }
                                | TypeConstraint::Enum { .. }
                        ))
                        || (!parameter_types.is_empty()
                            && slot < parameter_types.len()
                            && matches!(parameter_types[slot], TypeConstraint::ManagedByRef { .. }))
                    {
                        census_write(census, argument, None, 2);
                    }
                }

                if let Some(receiver) = receiver
                    && let Some(root) = StructuredLocalWrites::stack_root(receiver)
                    && !ByRefFieldAddressFolding::is_read_only_instance_method(node)
                {
                    census_write(census, &root, None, 2);
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                if !parameter_types.is_empty() {
                    for (slot, argument) in arguments.iter().enumerate() {
                        if slot < parameter_types.len()
                            && matches!(parameter_types[slot], TypeConstraint::ManagedByRef { .. })
                        {
                            census_write(census, argument, None, 2);
                        }
                    }
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                CoreWalk::for_each_ref(node, &mut |captured| {
                    if local_id_of(captured).is_some() {
                        let captured = captured.clone();
                        census_write(census, &captured, None, 2);
                    }
                });
            }
            _ => {}
        }
    });
}

impl StructuredComponentwiseVectorPass {
    /// 只赋值一次、值是一次字段读的局部（`float z = lerpBombPos.z;`）：字段的接收者也只赋值一次（或是从没被写过的形参）时，
    /// 局部在哪儿用都等于那次字段读（BombGen：`new Vector3(p.x + (q.x - p.x) * 0.5f, …, z + (q.z - z) * 0.5f)`）。
    /// 作为 byref 实参传出去过、字段被写过的局部不算（被调方可能写它）。
    /// 对堆字段（接收者非栈值类型），方法内若存在堆修改或同名字段写，绝不可跨语句当作别名重读。
    fn aliases(census: &Census) -> HashMap<i32, Arc<SemanticExpression>> {
        fn field_safe(census: &Census, field: &SemanticExpression) -> bool {
            StructuredLocalWrites::stack_root(field).is_some()
                || KnownPureCalls::is_constant_field(field)
                || (!census.has_heap_mutation
                    && !matches!(&field.kind, SemanticExpressionKind::Field { key, .. } if census.written_field_names.contains(key.name.as_ref())))
        }

        fn stable(census: &Census, receiver: &SemanticExpression) -> bool {
            match &receiver.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    census.writes.get(id).copied().unwrap_or(0) <= 1
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    !census.parameters.contains(index)
                }
                // Vector3.up 背后的 static readonly：读到的值与在哪儿读无关。
                SemanticExpressionKind::Field { .. } => KnownPureCalls::is_constant_field(receiver),
                // 稳定的值上的纯取值访问器（`bounds.center`）。
                SemanticExpressionKind::Call {
                    receiver: Some(owner),
                    ..
                } if InlinedAccessorPurity::is_pure_load(receiver) => stable(census, owner),
                _ => false,
            }
        }

        // 只读稳定的值、只做浮点四则：局部在哪儿用都等于这一式（`float dy = t.y - s.y;`）。局部要在定义之后才读：循环里读在定义之前的是上一圈的值，而式子读到的是这一圈的。
        fn pure(census: &Census, value: &SemanticExpression, self_id: i32) -> bool {
            match &value.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Local { id, .. } => {
                    *id != self_id
                        && (stable(census, value)
                            || census
                                .settled_at_definition
                                .get(&self_id)
                                .is_some_and(|settled| settled.contains(id)))
                        && census.reads_follow_definition(*id)
                }
                SemanticExpressionKind::Parameter { .. } => stable(census, value),
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    field_safe(census, value)
                        && (pure(census, receiver, self_id) || stable(census, receiver))
                }
                SemanticExpressionKind::Field { .. } => KnownPureCalls::is_constant_field(value),
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                    pure(census, left, self_id) && pure(census, right, self_id)
                }
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                    pure(census, operand, self_id)
                }
                SemanticExpressionKind::Call { arguments, .. }
                    if ValueFunctionTemplates::is_math(value) =>
                {
                    arguments
                        .iter()
                        .all(|argument| pure(census, argument, self_id))
                }
                _ => false,
            }
        }

        census
            .values
            .iter()
            .filter(|(id, value)| {
                census.writes.get(*id).copied().unwrap_or(0) == 1
                    && ((matches!(
                        &value.kind,
                        SemanticExpressionKind::Field {
                            is_static: false,
                            receiver: Some(_),
                            ..
                        }
                    ) && field_safe(census, value)
                        && match &value.kind {
                            SemanticExpressionKind::Field {
                                receiver: Some(receiver),
                                ..
                            } => {
                                stable(census, receiver)
                                    || (matches!(
                                        receiver.kind,
                                        SemanticExpressionKind::Local { .. }
                                    ) && pure(census, receiver, **id))
                            }
                            _ => false,
                        })
                        || (matches!(
                            value.kind,
                            SemanticExpressionKind::Binary { .. }
                                | SemanticExpressionKind::Unary { .. }
                        ) && census.reads_follow_definition(**id)
                            && pure(census, value, **id)))
            })
            .map(|(id, value)| (*id, value.clone()))
            .collect()
    }

    /// 只赋值一次、值是一次构造的局部：它的分量就是构造的实参。
    fn constructed(census: &Census) -> HashMap<i32, Arc<SemanticExpression>> {
        census
            .values
            .iter()
            .filter(|(id, value)| {
                census.writes.get(*id).copied().unwrap_or(0) == 1
                    && matches!(&value.kind, SemanticExpressionKind::NewObject { members, .. } if members.is_empty())
            })
            .map(|(id, value)| (*id, value.clone()))
            .collect()
    }

    /// 只赋值一次、实参全是稳定的读、到处只读成员的构造（lane 重排留下的 `Vector2 v = new Vector2(r.x, r.z)`：`rev64` 之后按 lane 乘）：
    /// 读成员就是读对应的实参，这颗值不存在。实参要算的（`new Vector2(Mathf.Repeat(…), …)`）是源码里的值，不动。
    fn forward_shuffled_lanes(
        body: &StructuredStatement,
        census: &Census,
        lifter: &Lifter,
    ) -> Option<StructuredStatement> {
        fn stable(census: &Census, value: &SemanticExpression) -> bool {
            match &value.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Local { id, .. } => {
                    census.writes.get(id).copied().unwrap_or(0) <= 1
                        && census.reads_follow_definition(*id)
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    !census.parameters.contains(index)
                }
                // 只算值类型局部 / 形参里的字段：堆上的字段（`this.a.x`）过了几句可能就变了。
                SemanticExpressionKind::Field { .. } => {
                    match StructuredLocalWrites::stack_root(value) {
                        Some(root) => stable(census, &root),
                        None => false,
                    }
                }
                _ => false,
            }
        }

        let mut shuffles: HashMap<i32, (Arc<SemanticExpression>, Vec<Arc<str>>)> = HashMap::new();
        for (id, created) in Self::constructed(census) {
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &created.kind
            else {
                continue;
            };
            if census.reads_follow_definition(id)
                && arguments.iter().all(|argument| stable(census, argument))
                && let Some(shape) = lifter.shape(object_type)
                && shape.names.len() == arguments.len()
            {
                shuffles.insert(id, (created.clone(), shape.names.clone()));
            }
        }

        let mut mentions: HashMap<i32, i32> = HashMap::new();
        let mut members: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(body) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *mentions.entry(*id).or_insert(0) += 1;
                }
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    key,
                } => {
                    if let Some(owner_id) = local_id_of(receiver)
                        && let Some(shuffle) = shuffles.get(&owner_id)
                        && shuffle
                            .1
                            .iter()
                            .any(|name| name.as_ref() == key.name.as_ref())
                    {
                        *members.entry(owner_id).or_insert(0) += 1;
                    }
                }
                _ => {}
            }
        }

        // 提及数比成员读多一次：多的那次是定义。
        let forwarded: HashMap<i32, (Arc<SemanticExpression>, Vec<Arc<str>>)> = shuffles
            .into_iter()
            .filter(|(id, _)| {
                members.get(id).copied().unwrap_or(0) >= 1
                    && mentions.get(id).copied().unwrap_or(0)
                        == members.get(id).copied().unwrap_or(0) + 1
            })
            .collect();
        if !forwarded.is_empty() {
            return Some(StructuredExpressionMap::map(
                body,
                &|expression: Arc<SemanticExpression>| {
                    let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        key,
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    let Some(owner_id) = local_id_of(receiver) else {
                        return expression;
                    };
                    let Some(shuffle) = forwarded.get(&owner_id) else {
                        return expression;
                    };
                    let Some(slot) = shuffle
                        .1
                        .iter()
                        .position(|name| name.as_ref() == key.name.as_ref())
                    else {
                        return expression;
                    };
                    let SemanticExpressionKind::NewObject { arguments, .. } = &shuffle.0.kind
                    else {
                        return expression;
                    };
                    Arc::new(arguments[slot].clone())
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            ));
        }

        Self::forward_adjacent_constructed_lanes(body, census, lifter, &mentions, &|value| {
            stable(census, value)
        })
    }
}

impl StructuredComponentwiseVectorPass {
    /// 紧邻一句的单赋值合成向量构造（例如 8 字节宽读收成的 `Vector2 v = new Vector2(this.c.g, this.c.b)`）：
    /// 实参虽含堆字段读而不能跨方法任意前推，但若 `v` 全方法只在紧跟的下一句里按成员读（每个成员最多读一次），
    /// 且按 ECMA-334 左到右求值序在所有成员读之前不存在任何写内存 / 副作用求值，将各成员读换回对应实参并删去合成局部
    /// 与原执行完全等价。
    fn forward_adjacent_constructed_lanes(
        body: &StructuredStatement,
        census: &Census,
        lifter: &Lifter,
        mentions: &HashMap<i32, i32>,
        stable: &dyn Fn(&SemanticExpression) -> bool,
    ) -> Option<StructuredStatement> {
        fn stable_or_safe_field(
            stable: &dyn Fn(&SemanticExpression) -> bool,
            value: &Arc<SemanticExpression>,
        ) -> bool {
            if stable(value) {
                return true;
            }
            if !matches!(value.kind, SemanticExpressionKind::Field { .. }) {
                return false;
            }
            let mut root: Arc<SemanticExpression> = value.clone();
            while let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } = &root.kind
            {
                root = receiver.clone();
            }
            matches!(
                root.kind,
                SemanticExpressionKind::Field {
                    is_static: true,
                    ..
                }
            ) || matches!(
                &root.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) || (matches!(root.ty, TypeConstraint::ManagedValue { .. }) && stable(&root))
        }

        let mut candidates: HashMap<i32, (Arc<SemanticExpression>, Vec<Arc<str>>)> = HashMap::new();
        for (id, created) in Self::constructed(census) {
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &created.kind
            else {
                continue;
            };
            if census.reads_follow_definition(id)
                && arguments
                    .iter()
                    .all(|argument| stable_or_safe_field(stable, &arc_of(argument)))
                && let Some(shape) = lifter.shape(object_type)
                && shape.names.len() == arguments.len()
            {
                candidates.insert(id, (created.clone(), shape.names.clone()));
            }
        }

        if candidates.is_empty() {
            return None;
        }

        let changed = Cell::new(false);
        let rewritten = adjacent_rewrite_block(body, &candidates, mentions, &changed);
        if changed.get() { Some(rewritten) } else { None }
    }

    /// 按 ECMA-334 左到右求值序扫描 `statement`：在访问完 `local_id` 的全部 `total_uses` 次使用之前，
    /// 不得经过任何可能写内存的调用、构造或内建。
    ///
    /// C# `NoMutationBeforeLastUse(SemanticStatement, int, int)`。
    fn no_mutation_before_last_use(
        statement: &SemanticStatement,
        local_id: i32,
        total_uses: i32,
    ) -> bool {
        let seen = Cell::new(0i32);
        let clean = Cell::new(true);
        fn visit_expr(
            expression: &SemanticExpression,
            local_id: i32,
            total_uses: i32,
            seen: &Cell<i32>,
            clean: &Cell<bool>,
        ) {
            if !clean.get() || seen.get() >= total_uses {
                return;
            }
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if *id == local_id {
                        seen.set(seen.get() + 1);
                    }
                }
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Unknown { .. } => {}
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => visit_expr(receiver, local_id, total_uses, seen, clean),
                SemanticExpressionKind::Field { .. } => {}
                SemanticExpressionKind::Unary { operator, operand } => {
                    visit_expr(operand, local_id, total_uses, seen, clean);
                    if seen.get() < total_uses
                        && matches!(
                            operator.as_ref(),
                            "pre_inc" | "post_inc" | "pre_dec" | "post_dec"
                        )
                    {
                        clean.set(false);
                    }
                }
                SemanticExpressionKind::Binary { left, right, .. } => {
                    visit_expr(left, local_id, total_uses, seen, clean);
                    visit_expr(right, local_id, total_uses, seen, clean);
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    extra_indices,
                } => {
                    visit_expr(array, local_id, total_uses, seen, clean);
                    visit_expr(index, local_id, total_uses, seen, clean);
                    if let Some(second) = second {
                        visit_expr(second, local_id, total_uses, seen, clean);
                    }
                    for extra in extra_indices.iter() {
                        visit_expr(extra, local_id, total_uses, seen, clean);
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        visit_expr(receiver, local_id, total_uses, seen, clean);
                    }
                    for argument in arguments.iter() {
                        visit_expr(argument, local_id, total_uses, seen, clean);
                    }
                    if seen.get() < total_uses
                        && !KnownPureCalls::is_pure(expression)
                        && !KnownPureCalls::is_read_only(expression)
                        && !matches!(
                            &expression.kind,
                            SemanticExpressionKind::Call {
                                inlined_accessor: InlinedAccessorKind::Getter,
                                ..
                            }
                        )
                    {
                        clean.set(false);
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    for argument in arguments.iter() {
                        visit_expr(argument, local_id, total_uses, seen, clean);
                    }
                    if seen.get() < total_uses && !KnownPureCalls::is_pure_new_object(expression) {
                        clean.set(false);
                    }
                }
                SemanticExpressionKind::NewArray {
                    length,
                    extra_lengths,
                    elements,
                    ..
                } => {
                    visit_expr(length, local_id, total_uses, seen, clean);
                    for extra in extra_lengths.iter() {
                        visit_expr(extra, local_id, total_uses, seen, clean);
                    }
                    for element in elements.iter() {
                        visit_expr(element, local_id, total_uses, seen, clean);
                    }
                    if seen.get() < total_uses {
                        clean.set(false);
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => {
                    for argument in arguments.iter() {
                        visit_expr(argument, local_id, total_uses, seen, clean);
                    }
                    if seen.get() < total_uses
                        && !matches!(
                            name.as_ref(),
                            "Default"
                                | "Uninitialized"
                                | "ssa.select"
                                | "cselect"
                                | "load.compound_part"
                        )
                    {
                        clean.set(false);
                    }
                }
                _ => {
                    if seen.get() < total_uses {
                        clean.set(false);
                    }
                }
            }
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                // 赋值目标的接收者 / 下标在右侧之前求值
                match &target.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } => visit_expr(receiver, local_id, total_uses, &seen, &clean),
                    SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second,
                        extra_indices,
                    } => {
                        visit_expr(array, local_id, total_uses, &seen, &clean);
                        visit_expr(index, local_id, total_uses, &seen, &clean);
                        if let Some(second) = second {
                            visit_expr(second, local_id, total_uses, &seen, &clean);
                        }
                        for extra in extra_indices.iter() {
                            visit_expr(extra, local_id, total_uses, &seen, &clean);
                        }
                    }
                    _ => {}
                }
                visit_expr(value, local_id, total_uses, &seen, &clean);
            }
            SemanticStatementKind::Expression { value } => {
                visit_expr(value, local_id, total_uses, &seen, &clean);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                visit_expr(value, local_id, total_uses, &seen, &clean);
            }
            SemanticStatementKind::Throw { value, .. } => {
                visit_expr(value, local_id, total_uses, &seen, &clean);
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                visit_expr(condition, local_id, total_uses, &seen, &clean);
            }
            _ => return false,
        }

        clean.get() && seen.get() == total_uses
    }
}

fn adjacent_rewrite_block(
    block: &StructuredStatement,
    candidates: &HashMap<i32, (Arc<SemanticExpression>, Vec<Arc<str>>)>,
    mentions: &HashMap<i32, i32>,
    changed: &Cell<bool>,
) -> StructuredStatement {
    let Some(statements) = block_statements(block) else {
        return block.clone();
    };
    let mut list: Vec<StructuredStatement> = statements
        .iter()
        .map(|statement| adjacent_rewrite_statement(statement, candidates, mentions, changed))
        .collect();
    let mut index = 0usize;
    while index + 1 < list.len() {
        let def_local_id = match &list[index] {
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } => local_id_of(target),
            _ => None,
        };
        let Some(def_local_id) = def_local_id else {
            index += 1;
            continue;
        };
        let Some(candidate) = candidates.get(&def_local_id) else {
            index += 1;
            continue;
        };
        let (next_stmt, next_evidence) = match &list[index + 1] {
            StructuredStatement::Semantic {
                statement,
                evidence,
            } => (statement.clone(), evidence.clone()),
            _ => {
                index += 1;
                continue;
            }
        };
        if matches!(next_stmt.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            index += 1;
            continue;
        }

        let mut next_mentions = 0i32;
        let mut member_reads = 0i32;
        let mut used_slots: HashSet<usize> = HashSet::new();
        let mut duplicate_slot = false;
        for node in CoreWalk::all_statement(&next_stmt) {
            if is_local_id(&node, def_local_id) {
                next_mentions += 1;
            } else if let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } = &node.kind
                && local_id_of(receiver) == Some(def_local_id)
                && let Some(slot) = candidate
                    .1
                    .iter()
                    .position(|name| name.as_ref() == key.name.as_ref())
            {
                member_reads += 1;
                if !used_slots.insert(slot) {
                    duplicate_slot = true;
                }
            }
        }

        if duplicate_slot
            || member_reads == 0
            || next_mentions != member_reads
            || mentions.get(&def_local_id).copied().unwrap_or(0) != member_reads + 1
            || !StructuredComponentwiseVectorPass::no_mutation_before_last_use(
                &next_stmt,
                def_local_id,
                member_reads,
            )
        {
            index += 1;
            continue;
        }

        let candidate_created = candidate.0.clone();
        let candidate_names = candidate.1.clone();
        let replaced =
            CoreExprMap::map_statement(&next_stmt, &|expression: Arc<SemanticExpression>| {
                let SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    key,
                } = &expression.kind
                else {
                    return expression;
                };
                let Some(owner_id) = local_id_of(receiver) else {
                    return expression;
                };
                if owner_id != def_local_id {
                    return expression;
                }
                let Some(slot) = candidate_names
                    .iter()
                    .position(|name| name.as_ref() == key.name.as_ref())
                else {
                    return expression;
                };
                let SemanticExpressionKind::NewObject { arguments, .. } = &candidate_created.kind
                else {
                    return expression;
                };
                Arc::new(arguments[slot].clone())
            });
        list[index + 1] = semantic_stmt(replaced, next_evidence);
        list.remove(index);
        changed.set(true);
        // index-- 的等价面：删掉定义句后留在同一位置看下一句（原句已前移）。
    }
    block_with(block, list)
}

fn adjacent_rewrite_statement(
    statement: &StructuredStatement,
    candidates: &HashMap<i32, (Arc<SemanticExpression>, Vec<Arc<str>>)>,
    mentions: &HashMap<i32, i32>,
    changed: &Cell<bool>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => {
            adjacent_rewrite_block(statement, candidates, mentions, changed)
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(adjacent_rewrite_block(then, candidates, mentions, changed)),
            otherwise: otherwise.as_ref().map(|otherwise| {
                Box::new(adjacent_rewrite_block(
                    otherwise, candidates, mentions, changed,
                ))
            }),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => StructuredStatement::For {
            initializer: initializer.clone(),
            condition: condition.clone(),
            iterator: iterator.clone(),
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(
                cases
                    .iter()
                    .map(|case| match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(adjacent_rewrite_block(
                                body, candidates, mentions, changed,
                            )),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(adjacent_rewrite_block(
                default, candidates, mentions, changed,
            )),
            evidence: evidence.clone(),
        },
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => StructuredStatement::Try {
            body: Box::new(adjacent_rewrite_block(body, candidates, mentions, changed)),
            handler: Box::new(adjacent_rewrite_block(
                handler, candidates, mentions, changed,
            )),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        },
        other => other.clone(),
    }
}

/// 一次拼回去的一组：类型 + 每个分量局部 + 它在构造里的式子。
struct Member {
    index: usize,
    local: Arc<SemanticExpression>,
    /// 分量式：C# `Value`。
    value: Arc<SemanticExpression>,
}

struct Group {
    ty: TypeKey,
    vector_type: TypeConstraint,
    names: Vec<Arc<str>>,
    keys: Vec<FieldKey>,
    scalar: TypeConstraint,
    members: Vec<Option<Member>>,
}

/// 分量局部在某块里的定义（一次定义一处）：块的地址身份 + 所在块的借用（原先逐写克隆整块，
/// 大块上每个局部赋值都深拷一遍全部语句 → O(n²)）。
struct LaneWrite<'b> {
    block_addr: usize,
    block: &'b StructuredStatement,
    index: usize,
    local: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
}

/// C# `private sealed class Regrouping(Lifter Lifter, StructuredStatement.Block Root, Census Census, StructuredLocalNumbering Numbering)`。
struct Regrouping<'a> {
    lifter: &'a Lifter<'a>,
    #[allow(dead_code)] // C# Root 字段原样保留（本文件未读）
    root: &'a StructuredStatement,
    census: &'a Census,
    numbering: &'a RefCell<StructuredLocalNumbering>,
    mentions: HashMap<i32, i32>,
    gotos: IndexMap<Arc<str>, i32>,
    in_lambdas: HashSet<i32>,
    timer_micros: std::cell::Cell<[u128; 10]>,
    timer_counts: std::cell::Cell<[u64; 10]>,
}

impl<'a> Regrouping<'a> {
    fn new(
        lifter: &'a Lifter<'a>,
        root: &'a StructuredStatement,
        census: &'a Census,
        numbering: &'a RefCell<StructuredLocalNumbering>,
    ) -> Self {
        let mut mentions: HashMap<i32, i32> = HashMap::new();
        let mut in_lambdas: HashSet<i32> = HashSet::new();
        StructuredExpressionWalk::for_each(root, &mut |node| {
            if let Some(id) = local_id_of(node) {
                *mentions.entry(id).or_insert(0) += 1;
            }
            if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                CoreWalk::for_each_ref(node, &mut |captured| {
                    if let Some(id) = local_id_of(captured) {
                        in_lambdas.insert(id);
                    }
                });
            }
        });
        let mut gotos: IndexMap<Arc<str>, i32> = IndexMap::new();
        StructuredLabels::count_gotos(root, &mut gotos);
        Self {
            lifter,
            root,
            census,
            numbering,
            mentions,
            gotos,
            in_lambdas,
            timer_micros: std::cell::Cell::new([0; 10]),
            timer_counts: std::cell::Cell::new([0; 10]),
        }
    }

    fn add_timer(&self, slot: usize, micros: u128) {
        let mut micros_arr = self.timer_micros.get();
        micros_arr[slot] += micros;
        self.timer_micros.set(micros_arr);
        let mut counts = self.timer_counts.get();
        counts[slot] += 1;
        self.timer_counts.set(counts);
    }

    fn take_timers(&self) -> ([u128; 10], [u64; 10]) {
        let micros = self.timer_micros.replace([0; 10]);
        let counts = self.timer_counts.replace([0; 10]);
        (micros, counts)
    }

    /// C# `RewriteFirst(Block)`：先拼整组，拼不成的分量才往字段上代；再下到嵌套块。
    fn rewrite_first(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let t0 = std::time::Instant::now();
        let block_result = self.try_block(block);
        self.add_timer(0, t0.elapsed().as_micros());
        if let Some(done) = block_result {
            return Some(done);
        }
        let t0 = std::time::Instant::now();
        let reread_result = self.try_heap_reread(block);
        self.add_timer(2, t0.elapsed().as_micros());
        if let Some(done) = reread_result {
            return Some(done);
        }
        let t0 = std::time::Instant::now();
        let component_result = self.try_heap_component(block);
        self.add_timer(3, t0.elapsed().as_micros());
        if let Some(done) = component_result {
            return Some(done);
        }
        let statements = block_statements(block)?;
        let t0 = std::time::Instant::now();
        for (index, item) in statements.iter().enumerate() {
            if let Some(changed) = self.nested(item) {
                self.add_timer(4, t0.elapsed().as_micros());
                let mut list: Vec<StructuredStatement> = statements.to_vec();
                list[index] = changed;
                return Some(block_with(block, list));
            }
        }
        self.add_timer(4, t0.elapsed().as_micros());
        None
    }

    fn nested(&self, statement: &StructuredStatement) -> Option<StructuredStatement> {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_first(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                if let Some(then_done) = self.rewrite_first(then) {
                    return Some(StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(then_done),
                        otherwise: otherwise.clone(),
                        evidence: evidence.clone(),
                    });
                }
                if let Some(otherwise) = otherwise
                    && let Some(other_done) = self.rewrite_first(otherwise)
                {
                    return Some(StructuredStatement::If {
                        condition: condition.clone(),
                        then: then.clone(),
                        otherwise: Some(Box::new(other_done)),
                        evidence: evidence.clone(),
                    });
                }
                None
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => self
                .rewrite_first(body)
                .map(|body_done| StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(body_done),
                    evidence: evidence.clone(),
                }),
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => self
                .rewrite_first(body)
                .map(|body_done| StructuredStatement::DoWhile {
                    body: Box::new(body_done),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                }),
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => self
                .rewrite_first(body)
                .map(|body_done| StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(body_done),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => self
                .rewrite_first(body)
                .map(|body_done| StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(body_done),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }),
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => self
                .rewrite_first(body)
                .map(|body_done| StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(body_done),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }),
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                for (index, case) in cases.iter().enumerate() {
                    if let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } = case
                        && let Some(arm) = self.rewrite_first(body)
                    {
                        let mut arms: Vec<StructuredStatement> = cases.to_vec();
                        arms[index] = StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(arm),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        };
                        return Some(StructuredStatement::Switch {
                            selector: selector.clone(),
                            cases: Arc::from(arms),
                            default: default.clone(),
                            evidence: evidence.clone(),
                        });
                    }
                }
                self.rewrite_first(default)
                    .map(|fallback| StructuredStatement::Switch {
                        selector: selector.clone(),
                        cases: cases.clone(),
                        default: Box::new(fallback),
                        evidence: evidence.clone(),
                    })
            }
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => {
                if let Some(try_body) = self.rewrite_first(body) {
                    return Some(StructuredStatement::Try {
                        body: Box::new(try_body),
                        handler: handler.clone(),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    });
                }
                self.rewrite_first(handler)
                    .map(|handler_done| StructuredStatement::Try {
                        body: body.clone(),
                        handler: Box::new(handler_done),
                        evidence: evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    })
            }
            _ => None,
        }
    }

    /// 候选的分量局部：只赋值一次、不在 lambda 里出现的浮点局部，连同它的值与宽度。
    fn candidate(
        &self,
        statement: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, i32)> {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        let width = float_width(&target.ty)?;
        if self.census.writes.get(id).copied().unwrap_or(0) == 1 && !self.in_lambdas.contains(id) {
            Some((target.clone(), value.clone(), width))
        } else {
            None
        }
    }

    fn try_block(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block)?;
        let mut open: HashMap<String, Group> = HashMap::new();
        for (index, item) in statements.iter().enumerate() {
            let Some((local, value, width)) = self.candidate(item) else {
                continue;
            };
            let t_slot = std::time::Instant::now();
            let slot_info = self.lifter.slot(&value);
            self.add_timer(5, t_slot.elapsed().as_micros());
            let Some(slot_info) = slot_info else {
                continue;
            };
            let t_shape = std::time::Instant::now();
            let shape = self.lifter.shape(&slot_info.ty);
            self.add_timer(9, t_shape.elapsed().as_micros());
            let Some(shape) = shape else {
                continue;
            };
            if float_width(&shape.scalar) != Some(width) {
                continue;
            }
            // 同一模板的同一分量又出现一次时后到的顶替先到的。
            let group = open
                .entry(slot_info.skeleton.clone())
                .or_insert_with(|| Group {
                    ty: slot_info.ty.clone(),
                    vector_type: slot_info.vector_type.clone(),
                    names: shape.names.clone(),
                    keys: shape.keys.clone(),
                    scalar: shape.scalar.clone(),
                    members: (0..shape.names.len()).map(|_| None).collect(),
                });
            group.members[slot_info.slot] = Some(Member {
                index,
                local: local.clone(),
                value: value.clone(),
            });
            if group.members.iter().all(|member| member.is_some()) {
                let parts: Vec<Arc<SemanticExpression>> = group
                    .members
                    .iter()
                    .map(|member| member.as_ref().unwrap().value.clone())
                    .collect();
                let evidence = statements[index].evidence().clone();
                if trace_templates() {
                    let traced = self.lifter.vector(
                        &parts,
                        &group.ty,
                        &group.names,
                        &group.scalar,
                        &group.vector_type,
                        &evidence,
                    );
                    eprintln!(
                        "[regroup] {} => {}",
                        slot_info.skeleton,
                        match &traced {
                            None => "提不成".to_string(),
                            Some(traced) => SemanticDump::expression(traced),
                        }
                    );
                }
                let lifted = self.lifter.vector(
                    &parts,
                    &group.ty,
                    &group.names,
                    &group.scalar,
                    &group.vector_type,
                    &evidence,
                );
                let group = open.remove(&slot_info.skeleton).unwrap();
                if let Some(lifted) = lifted
                    && (matches!(
                        lifted.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) || matches!(
                        &lifted.kind,
                        SemanticExpressionKind::Field {
                            is_static: false,
                            receiver: Some(_),
                            ..
                        }
                    ) || matches!(&lifted.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select"))
                    && let Some(rewritten) = self.try_rewrite(block, &group, &lifted)
                {
                    return Some(rewritten);
                }
            }
        }
        let t_templates = std::time::Instant::now();
        let result = self.try_templates(block);
        self.add_timer(1, t_templates.elapsed().as_micros());
        result
    }

    /// 不是逐分量的运算（叉积、矩阵乘向量）：一个局部一个局部地认纯值函数模板的各分量。
    fn try_templates(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block)?;
        struct Open {
            template: Arc<ValueFunctionTemplate>,
            group: Group,
            bindings: HashMap<(i32, String), Arc<SemanticExpression>>,
        }
        fn same_template(a: &ValueFunctionTemplate, b: &ValueFunctionTemplate) -> bool {
            // NOTE(port): C# `open[at].Template == template`（引用相等）的等价面：同方法键。
            TypeKey::same_definition(&a.method.declaring_type, &b.method.declaring_type)
                && a.method.name == b.method.name
                && a.method.token == b.method.token
        }
        let mut open: Vec<Open> = Vec::new();
        for (index, item) in statements.iter().enumerate() {
            let Some((local, value, width)) = self.candidate(item) else {
                continue;
            };
            let t_vt = std::time::Instant::now();
            let templates = self.lifter.vector_templates(&value);
            self.add_timer(6, t_vt.elapsed().as_micros());
            for template in &templates {
                let TypeConstraint::ManagedValue { ty: type_key, .. } = &template.returns else {
                    continue;
                };
                let Some(shape) = self.lifter.shape(type_key) else {
                    continue;
                };
                if float_width(&shape.scalar) != Some(width) {
                    continue;
                }
                let vector_type = template.returns.clone();
                let mut joined = false;
                for slot in 0..shape.names.len() {
                    if joined {
                        break;
                    }
                    let mut at = 0usize;
                    while at <= open.len() && !joined {
                        // 先并进已有的组（那一格还空、绑定相容），都不行再另起一组。
                        let t_ext = std::time::Instant::now();
                        let extended = if at < open.len() {
                            if same_template(&open[at].template, template)
                                && open[at].group.members[slot].is_none()
                            {
                                self.lifter.extend(template, slot, &value, &open[at].bindings)
                            } else {
                                None
                            }
                        } else {
                            self.lifter.extend(template, slot, &value, &HashMap::new())
                        };
                        self.add_timer(7, t_ext.elapsed().as_micros());
                        let Some(extended) = extended else {
                            at += 1;
                            continue;
                        };
                        if at < open.len() {
                            open[at].group.members[slot] = Some(Member {
                                index,
                                local: local.clone(),
                                value: value.clone(),
                            });
                            open[at].bindings = extended;
                        } else {
                            let mut group = Group {
                                ty: type_key.clone(),
                                vector_type: vector_type.clone(),
                                names: shape.names.clone(),
                                keys: shape.keys.clone(),
                                scalar: shape.scalar.clone(),
                                members: (0..shape.names.len()).map(|_| None).collect(),
                            };
                            group.members[slot] = Some(Member {
                                index,
                                local: local.clone(),
                                value: value.clone(),
                            });
                            open.push(Open {
                                template: template.clone(),
                                group,
                                bindings: extended,
                            });
                            at = open.len() - 1;
                        }
                        joined = true;
                        if open[at].group.members.iter().all(|member| member.is_some()) {
                            let finished = open.remove(at);
                            let group = finished.group;
                            let evidence = statements[index].evidence().clone();
                            let t_bind = std::time::Instant::now();
                            let bound = self.lifter.bind(template, &finished.bindings, &evidence);
                            self.add_timer(8, t_bind.elapsed().as_micros());
                            if let Some(arguments) = bound
                                && let Some(rewritten) = self.try_rewrite(
                                    block,
                                    &group,
                                    &Lifter::invoke(template, &arguments, &vector_type, &evidence),
                                )
                            {
                                return Some(rewritten);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn try_rewrite(
        &self,
        block: &StructuredStatement,
        group: &Group,
        lifted: &Arc<SemanticExpression>,
    ) -> Option<StructuredStatement> {
        let members: Vec<&Member> = group.members.iter().filter_map(|m| m.as_ref()).collect();
        let statements = block_statements(block)?;
        let first = members.iter().map(|m| m.index).min()?;
        let last = members.iter().map(|m| m.index).max()?;
        let evidence = statements[first].evidence().clone();
        let reads: Vec<Arc<SemanticExpression>> = CoreWalk::all(Some(lifted));
        let roots: Vec<Arc<SemanticExpression>> = reads
            .iter()
            .filter(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                )
            })
            .cloned()
            .collect();
        let heap = reads.iter().any(|node| {
            matches!(node.kind, SemanticExpressionKind::ArrayElement { .. })
                || matches!(&node.kind, SemanticExpressionKind::Call { .. } if InlinedAccessorPurity::is_pure_load(node))
                || matches!(&node.kind, SemanticExpressionKind::Field { .. } if StructuredLocalWrites::stack_root(node).is_none())
        });
        let indices: HashSet<usize> = members.iter().map(|m| m.index).collect();
        for index in (first + 1)..last {
            if indices.contains(&index) {
                continue;
            }
            let statement = &statements[index];
            let blocked = (heap
                && Self::writes_memory(statement)
                && !Lifter::writes_only_other_fields(statement, &reads))
                || (StructuredExpressionWalk::all(statement)
                    .iter()
                    .any(|node| roots.iter().any(|root| Self::same(node, root)))
                    && (match statement {
                        StructuredStatement::Semantic {
                            statement: semantic,
                            ..
                        } => roots.iter().any(|root| {
                            StructuredLocalWrites::writes_statement_same(
                                semantic,
                                &|node: &SemanticExpression| Self::same(node, root),
                            ) || StructuredLocalWrites::hands_out(semantic, root)
                        }),
                        _ => true,
                    }));
            if blocked {
                if trace_templates() {
                    eprintln!(
                        "[regroup] 中间的语句挡住：{}",
                        StructuredDump::render(&StructuredStatementFactory::block(vec![
                            statement.clone()
                        ]))
                        .lines()
                        .next()
                        .unwrap_or("")
                    );
                }
                return None;
            }
        }

        // 只有最后一次读之前的标签才会绕过整颗值那一句去读它。
        let mut last_read = first;
        for at in 0..statements.len() {
            if at > first
                && members.iter().any(|member| {
                    let id = local_id_of(&member.local).unwrap_or(i32::MIN);
                    StructuredExpressionWalk::count_locals(&statements[at]).contains_key(&id)
                })
            {
                last_read = at;
            }
        }
        let mentions_after = |member: &Member| -> i32 {
            let id = local_id_of(&member.local).unwrap_or(i32::MIN);
            statements[member.index + 1..]
                .iter()
                .map(|statement| {
                    StructuredExpressionWalk::count_locals(statement)
                        .get(&id)
                        .copied()
                        .unwrap_or(0)
                })
                .sum()
        };
        if Self::entered_from_outside(&statements[first + 1..=last_read], &self.gotos)
            || members.iter().any(|member| {
                let id = local_id_of(&member.local).unwrap_or(i32::MIN);
                self.mentions.get(&id).copied().unwrap_or(0) != 1 + mentions_after(member)
            })
        {
            if trace_templates() {
                let detail: Vec<String> = members
                    .iter()
                    .map(|member| {
                        let id = local_id_of(&member.local).unwrap_or(i32::MIN);
                        format!(
                            "#{} 提及 {}，后面 {}",
                            id,
                            self.mentions.get(&id).copied().unwrap_or(0),
                            mentions_after(member)
                        )
                    })
                    .collect();
                eprintln!("[regroup] label follows or value is read elsewhere: {}", detail.join(", "));
            }
            return None;
        }

        let first_id = local_id_of(&members[0].local)?;
        let new_id = self.numbering.borrow_mut().allocate(first_id)?;
        let empty_name: Option<Arc<str>> = None;
        let vector = SemanticExpression::local(
            new_id,
            empty_name,
            group.vector_type.clone(),
            evidence.clone(),
        );
        let vector_arc = Arc::new(vector);
        let mut components: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (slot, member) in members.iter().enumerate() {
            let id = local_id_of(&member.local)?;
            components.insert(
                id,
                field_expr(
                    group.keys[slot].clone(),
                    Some(vector_arc.clone()),
                    false,
                    member.local.ty.clone(),
                    member.local.evidence.clone(),
                ),
            );
        }
        let mut output: Vec<StructuredStatement> = Vec::new();
        for (index, statement) in statements.iter().enumerate() {
            if index == first {
                output.push(semantic_stmt(
                    assign_semantic(vector_arc.clone(), lifted.clone(), &evidence),
                    evidence.clone(),
                ));
            } else if !indices.contains(&index) {
                output.push(StructuredExpressionMap::map(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        if let Some(id) = local_id_of(&expression)
                            && let Some(read) = components.get(&id)
                        {
                            read.clone()
                        } else {
                            expression
                        }
                    },
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                ));
            }
        }
        Some(block_with(block, output))
    }

    /// 这段语句里的标签有从段外跳进来的（绕过了整颗值那一句）。跳出去的 goto 读不到后面的分量，不算。
    fn entered_from_outside(
        range: &[StructuredStatement],
        gotos: &IndexMap<Arc<str>, i32>,
    ) -> bool {
        let mut labels: Vec<Arc<str>> = Vec::new();
        let mut inside: IndexMap<Arc<str>, i32> = IndexMap::new();
        for statement in range {
            StructuredLabels::collect_labels(statement, &mut labels);
            StructuredLabels::count_gotos(statement, &mut inside);
        }
        labels.iter().any(|label| {
            gotos.get(label).copied().unwrap_or(0) != inside.get(label).copied().unwrap_or(0)
        })
    }

    fn same(node: &SemanticExpression, root: &SemanticExpression) -> bool {
        match (&node.kind, &root.kind) {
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

    /// 语句可能写内存：不是「给局部赋一个只有读与算术的值」（没有调用、分配、内建）。
    fn writes_memory(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::writes_memory)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                !Self::only_computes(condition)
                    || Self::writes_memory(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|other| Self::writes_memory(other))
            }
            StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(target.kind, SemanticExpressionKind::Local { .. }) => {
                !Self::only_computes(value)
            }
            _ => true,
        }
    }

    fn only_computes(value: &SemanticExpression) -> bool {
        !CoreWalk::any_ref(value, &mut |node| {
            !(matches!(
                node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized")
                || matches!(&node.kind, SemanticExpressionKind::NewObject { .. } if KnownPureCalls::is_pure(node))
                || matches!(&node.kind, SemanticExpressionKind::Call { .. } if InlinedAccessorPurity::is_pure_load(node) || ValueFunctionTemplates::is_math(node) || KnownPureCalls::is_pure(node) || KnownPureCalls::is_pure_value_getter(node)))
        })
    }
}

impl<'a> Regrouping<'a> {
    /// 读堆上一颗向量的一个分量存进局部，另几路直接读字段：局部的读都在这块里、下一次可能写内存之前时，读局部就是读字段。
    fn try_heap_component(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block)?;
        for (index, item) in statements.iter().enumerate() {
            let Some((local, value, _width)) = self.candidate(item) else {
                continue;
            };
            let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key: member_key,
            } = &value.kind
            else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
                continue;
            };
            let Some(shape) = self.lifter.shape(owner) else {
                continue;
            };
            if !shape
                .names
                .iter()
                .any(|name| name.as_ref() == member_key.name.as_ref())
            {
                continue;
            }
            if StructuredLocalWrites::stack_root(&value).is_some()
                || !Lifter::is_side_effect_free(&value)
            {
                continue;
            }
            let local_id = local_id_of(&local)?;
            let roots: Vec<Arc<SemanticExpression>> = CoreWalk::all(Some(&value))
                .into_iter()
                .filter(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                })
                .collect();
            let mut remaining = self.mentions.get(&local_id).copied().unwrap_or(0) - 1;
            let mut last = index;
            for at in (index + 1)..statements.len() {
                if remaining <= 0 {
                    break;
                }
                let statement = &statements[at];
                let mut mentions_root = false;
                let mut local_reads = 0i32;
                StructuredExpressionWalk::for_each(statement, &mut |node| {
                    if is_local_id(node, local_id) {
                        local_reads += 1;
                    }
                    if !mentions_root && roots.iter().any(|root| Self::same(node, root)) {
                        mentions_root = true;
                    }
                });
                let blocked = Self::writes_memory(statement)
                    || match statement {
                        StructuredStatement::Semantic {
                            statement: semantic,
                            ..
                        } => roots.iter().any(|root| {
                            StructuredLocalWrites::writes_statement_same(
                                semantic,
                                &|node: &SemanticExpression| Self::same(node, root),
                            )
                        }),
                        _ => mentions_root,
                    };
                if blocked {
                    break;
                }
                remaining -= local_reads;
                last = at;
            }
            if remaining != 0
                || !self.completes_a_group(statements, index + 1, last, local_id, &value)
            {
                continue;
            }
            let mut output: Vec<StructuredStatement> = Vec::new();
            for (at, statement) in statements.iter().enumerate() {
                if at == index {
                    continue;
                }
                if at > index && at <= last {
                    output.push(StructuredExpressionMap::map(
                        statement,
                        &|expression: Arc<SemanticExpression>| {
                            if is_local_id(&expression, local_id) {
                                value.clone()
                            } else {
                                expression
                            }
                        },
                        None::<&fn(&SemanticStatement) -> SemanticStatement>,
                    ));
                } else {
                    output.push(statement.clone());
                }
            }
            return Some(block_with(block, output));
        }
        None
    }

    /// 代回字段之后，读它的那句和段里另一句是同一个向量运算的不同分量；或者读它的构造整颗提得起来。
    fn completes_a_group(
        &self,
        statements: &[StructuredStatement],
        first: usize,
        last: usize,
        local: i32,
        value: &Arc<SemanticExpression>,
    ) -> bool {
        fn forwarded(
            local: i32,
            value: &Arc<SemanticExpression>,
            expression: &Arc<SemanticExpression>,
        ) -> Arc<SemanticExpression> {
            SemanticExpressionRewrite::expression(
                expression.clone(),
                &|node: Arc<SemanticExpression>| {
                    if is_local_id(&node, local) {
                        value.clone()
                    } else {
                        node
                    }
                },
                false,
            )
        }
        fn reads(local: i32, expression: &Arc<SemanticExpression>) -> bool {
            CoreWalk::any_ref(expression, &mut |node| is_local_id(node, local))
        }

        if statements.is_empty() || first > last {
            return false;
        }
        let mut plain_slots: Vec<Option<SlotInfo>> = Vec::with_capacity(last - first + 1);
        for at in first..=last {
            plain_slots.push(
                self.candidate(&statements[at])
                    .filter(|(_, theirs, _)| !reads(local, theirs))
                    .and_then(|(_, theirs, _)| self.lifter.slot(&theirs)),
            );
        }
        for at in first..=last {
            if let Some((_, own, _)) = self.candidate(&statements[at])
                && reads(local, &own)
                && let Some(slot_info) = self.lifter.slot(&forwarded(local, value, &own))
            {
                for (offset, other) in (first..=last).enumerate() {
                    if other != at
                        && let Some(second) = &plain_slots[offset]
                        && second.slot != slot_info.slot
                        && second.skeleton == slot_info.skeleton
                    {
                        return true;
                    }
                }
            }
            for created in StructuredExpressionWalk::all(&statements[at]) {
                if matches!(created.kind, SemanticExpressionKind::NewObject { .. })
                    && reads(local, &created)
                    && self
                        .lifter
                        .try_lift(&forwarded(local, value, &created))
                        .is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    /// 整颗读进局部之后又从堆上重读一个分量：下一次可能写内存之前，重读的就是局部的那个分量。
    fn try_heap_reread(&self, block: &StructuredStatement) -> Option<StructuredStatement> {
        let statements = block_statements(block)?;
        for (index, item) in statements.iter().enumerate() {
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind:
                            SemanticStatementKind::Assign {
                                target,
                                value: whole,
                            },
                        ..
                    },
                ..
            } = item
            else {
                continue;
            };
            let Some(copy_id) = local_id_of(target) else {
                continue;
            };
            if !matches!(&target.ty, TypeConstraint::ManagedValue { ty, .. } if self.lifter.shape(ty).is_some())
            {
                continue;
            }
            if !matches!(
                whole.kind,
                SemanticExpressionKind::ArrayElement { .. } | SemanticExpressionKind::Field { .. }
            ) {
                continue;
            }
            if StructuredLocalWrites::stack_root(whole).is_some()
                || !Lifter::is_side_effect_free(whole)
            {
                continue;
            }
            let copy = target.clone();
            let roots: Vec<Arc<SemanticExpression>> = CoreWalk::all(Some(whole))
                .into_iter()
                .filter(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    )
                })
                .collect();
            fn is_reread(expression: &SemanticExpression, whole: &SemanticExpression) -> bool {
                matches!(&expression.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if StructuralEquality::equal_expression(receiver, whole))
            }
            let mut changed = false;
            let mut output: Vec<StructuredStatement> = statements.to_vec();
            for at in (index + 1)..statements.len() {
                let statement = &statements[at];
                let writes_memory = Self::writes_memory(statement);
                let mut mentions_copy = false;
                let mut mentions_roots = false;
                let mut has_reread = false;
                StructuredExpressionWalk::for_each(statement, &mut |node| {
                    if is_local_id(node, copy_id) {
                        mentions_copy = true;
                    }
                    if !mentions_roots && roots.iter().any(|root| Self::same(node, root)) {
                        mentions_roots = true;
                    }
                    if !has_reread && is_reread(node, whole) {
                        has_reread = true;
                    }
                });
                if !writes_memory && has_reread {
                    let (mapped, did) = map_reread(statement, whole, &copy);
                    if did {
                        output[at] = mapped;
                        changed = true;
                    }
                }
                // 写内存的这句，右边先于写求值：只要右边只算值，这里的重读还是那一颗。
                if let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target: store_target,
                                    value: written,
                                },
                            ..
                        },
                    ..
                } = statement
                    && !matches!(store_target.kind, SemanticExpressionKind::Local { .. })
                    && Self::only_computes(written)
                    && CoreWalk::any_ref(written, &mut |node| is_reread(node, whole))
                {
                    let rewritten = SemanticExpressionRewrite::expression(
                        written.clone(),
                        &|expression: Arc<SemanticExpression>| {
                            if is_reread(&expression, whole) {
                                let SemanticExpressionKind::Field { key, .. } = &expression.kind
                                else {
                                    return expression;
                                };
                                field_expr(
                                    key.clone(),
                                    Some(copy.clone()),
                                    false,
                                    expression.ty.clone(),
                                    expression.evidence.clone(),
                                )
                            } else {
                                expression
                            }
                        },
                        false,
                    );
                    let evidence = statement.evidence().clone();
                    output[at] = semantic_stmt(
                        assign_semantic(store_target.clone(), rewritten, &evidence),
                        evidence,
                    );
                    changed = true;
                }
                let stop = writes_memory
                    || (mentions_copy
                        && (match statement {
                            StructuredStatement::Semantic {
                                statement: semantic,
                                ..
                            } => StructuredLocalWrites::writes_statement(semantic, copy_id),
                            _ => true,
                        }))
                    || (mentions_roots
                        && (match statement {
                            StructuredStatement::Semantic {
                                statement: semantic,
                                ..
                            } => roots.iter().any(|root| {
                                StructuredLocalWrites::writes_statement_same(
                                    semantic,
                                    &|node: &SemanticExpression| Self::same(node, root),
                                )
                            }),
                            _ => true,
                        }));
                if stop {
                    break;
                }
            }
            if changed {
                return Some(block_with(block, output));
            }
        }
        None
    }
}

fn map_reread(
    statement: &StructuredStatement,
    whole: &SemanticExpression,
    copy: &Arc<SemanticExpression>,
) -> (StructuredStatement, bool) {
    let changed = Cell::new(false);
    let mapped = StructuredExpressionMap::map(
        statement,
        &|expression: Arc<SemanticExpression>| {
            let reread = matches!(&expression.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if StructuralEquality::equal_expression(receiver, whole));
            if reread {
                changed.set(true);
                let SemanticExpressionKind::Field { key, .. } = &expression.kind else {
                    return expression;
                };
                field_expr(
                    key.clone(),
                    Some(copy.clone()),
                    false,
                    expression.ty.clone(),
                    expression.evidence.clone(),
                )
            } else {
                expression
            }
        },
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    );
    (mapped, changed.get())
}

fn is_placeholder(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Uninitialized")
}

/// 声明处的零初始化 `Default()`：纯的零值。
fn is_zero_default(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
}

fn mentions(expression: &Arc<SemanticExpression>, id: i32) -> bool {
    CoreWalk::any(Some(expression), &mut |node| is_local_id(node, id))
}

impl<'a> Regrouping<'a> {
    /// 向量的一个分量另有一份标量局部、总同向量一起赋值：把两句并成向量的一句赋值。
    pub(crate) fn merge_lane_scalars(
        &self,
        body: &StructuredStatement,
    ) -> Option<StructuredStatement> {
        let mut writes: HashMap<i32, Vec<LaneWrite<'_>>> = HashMap::new();
        let mut reads: HashMap<(usize, usize), HashSet<i32>> = HashMap::new();
        let mut window_facts: HashMap<(usize, usize), WindowFacts> = HashMap::new();
        fn collect<'b>(
            block: &'b StructuredStatement,
            writes: &mut HashMap<i32, Vec<LaneWrite<'b>>>,
            reads: &mut HashMap<(usize, usize), HashSet<i32>>,
            window_facts: &mut HashMap<(usize, usize), WindowFacts>,
        ) {
            let Some(statements) = block_statements(block) else {
                return;
            };
            let addr = stmt_addr(block);
            for (index, item) in statements.iter().enumerate() {
                let mut mentioned: HashSet<i32> = HashSet::new();
                let mut target_id: Option<i32> = None;
                let mut pure = false;
                if let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } = item
                {
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                        target_id = local_id_of(target);
                    }
                    pure = Regrouping::only_computes(value) || is_zero_default(value);
                    CoreWalk::for_each(Some(value), &mut |node| {
                        if let Some(id) = local_id_of(node) {
                            mentioned.insert(id);
                        }
                    });
                }
                window_facts.insert(
                    (addr, index),
                    WindowFacts {
                        target_id,
                        pure,
                        mentioned,
                    },
                );
                if let StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } = item
                    && matches!(target.kind, SemanticExpressionKind::Local { .. })
                {
                    let id = local_id_of(target).unwrap();
                    let mut read: HashSet<i32> = HashSet::new();
                    CoreWalk::for_each(Some(value), &mut |node| {
                        if let Some(id) = local_id_of(node) {
                            read.insert(id);
                        }
                    });
                    reads.insert((addr, index), read);
                    writes.entry(id).or_default().push(LaneWrite {
                        block_addr: addr,
                        block,
                        index,
                        local: target.clone(),
                        value: value.clone(),
                    });
                    continue;
                }
                for child in children_refs(item) {
                    if !std::ptr::eq(child, item) {
                        collect(child, writes, reads, window_facts);
                    }
                }
            }
        }
        collect(body, &mut writes, &mut reads, &mut window_facts);

        fn plain(
            in_lambdas: &HashSet<i32>,
            writes: &HashMap<i32, Vec<LaneWrite<'_>>>,
            census: &Census,
            id: i32,
        ) -> bool {
            !in_lambdas.contains(&id)
                && writes.get(&id).is_some_and(|list| {
                    census.writes.get(&id).copied().unwrap_or(0) == list.len() as i32
                })
        }

        for (id, list) in writes.iter() {
            let Some(width) = float_width(&list[0].local.ty) else {
                continue;
            };
            if !plain(&self.in_lambdas, &writes, self.census, *id) {
                continue;
            }
            let Some(seed) = list.iter().find(|write| !is_placeholder(&write.value)) else {
                continue;
            };
            for vector_local in partners(seed) {
                let vector_id = local_id_of(&vector_local).unwrap();
                if !plain(&self.in_lambdas, &writes, self.census, vector_id) {
                    continue;
                }
                let TypeConstraint::ManagedValue { ty: owner, .. } = &vector_local.ty else {
                    continue;
                };
                let Some(shape) = self.lifter.shape(owner) else {
                    continue;
                };
                if float_width(&shape.scalar) != Some(width) {
                    continue;
                }
                let vector_writes = writes.get(&vector_id).unwrap();
                // 先找每一对都一致的分量；没有时才把 s 填进构造的一格。
                for filling in [false, true] {
                    for slot in 0..shape.names.len() {
                        if let Some(merged) = self.merge_lane(
                            body,
                            list,
                            vector_writes,
                            &vector_local,
                            owner,
                            &shape,
                            slot,
                            filling,
                            &reads,
                            &window_facts,
                        ) {
                            return Some(merged);
                        }
                    }
                }
            }
        }
        None
    }

    /// 向量值 `vector_value` 的这个分量就是 `scalar`。
    fn is_component(
        &self,
        vector_value: &Arc<SemanticExpression>,
        key: &FieldKey,
        name: &str,
        scalar: &Arc<SemanticExpression>,
        local: i32,
    ) -> bool {
        match &vector_value.kind {
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } if members.is_empty() => match self.lifter.shape(object_type) {
                Some(shape) if shape.names.iter().any(|n| n.as_ref() == name) => {
                    let slot = shape.names.iter().position(|n| n.as_ref() == name).unwrap();
                    slot < arguments.len()
                        && (is_local_id(&arguments[slot], local)
                            || self.lifter.same_value(&arguments[slot], scalar))
                }
                _ => false,
            },
            SemanticExpressionKind::Field { .. }
                if KnownPureCalls::is_constant_field(vector_value) =>
            {
                let first = matches!(&scalar.kind, SemanticExpressionKind::Constant { value, .. } if const_to_f64(value).is_some())
                    && matches!(
                        &vector_value.kind,
                        SemanticExpressionKind::Field { key: _ckey, .. }
                    )
                    && {
                        let SemanticExpressionKind::Field { key: ckey, .. } = &vector_value.kind
                        else {
                            unreachable!()
                        };
                        let SemanticExpressionKind::Constant { value, .. } = &scalar.kind else {
                            unreachable!()
                        };
                        KnownVectorConstants::component(&ckey.declaring_type.name, &ckey.name, name)
                            .is_some_and(|known| const_to_f64(value) == Some(known))
                    };
                let projected_field = field_expr(
                    key.clone(),
                    Some(vector_value.clone()),
                    false,
                    scalar.ty.clone(),
                    scalar.evidence.clone(),
                );
                first
                    || SplitVectorTemporary::project(vector_value, &projected_field)
                        .is_some_and(|lane| self.lifter.same_value(&lane, scalar))
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                let projected_field = field_expr(
                    key.clone(),
                    Some(vector_value.clone()),
                    false,
                    scalar.ty.clone(),
                    scalar.evidence.clone(),
                );
                self.lifter.same_value(&projected_field, scalar)
            }
            _ => {
                let projected_field = field_expr(
                    key.clone(),
                    Some(vector_value.clone()),
                    false,
                    scalar.ty.clone(),
                    scalar.evidence.clone(),
                );
                SplitVectorTemporary::project(vector_value, &projected_field)
                    .is_some_and(|lane| self.lifter.same_value(&lane, scalar))
            }
        }
    }
}

/// 同一张语句表里与这处写之间只隔着不读它的局部赋值的向量局部写（向两边找，碰到读它的语句为止）。
fn partners(seed: &LaneWrite<'_>) -> Vec<Arc<SemanticExpression>> {
    let Some(statements) = block_statements(&seed.block) else {
        return Vec::new();
    };
    let seed_id = local_id_of(&seed.local).unwrap_or(i32::MIN);
    let mut out: Vec<Arc<SemanticExpression>> = Vec::new();
    for step in [-1i32, 1] {
        let mut at = seed.index as i32 + step;
        while at >= 0 && (at as usize) < statements.len() {
            let statement = &statements[at as usize];
            let StructuredStatement::Semantic {
                statement:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } = statement
            else {
                break;
            };
            if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                break;
            }
            if matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
                out.push(target.clone());
            }
            let mut reads_seed = false;
            StructuredExpressionWalk::for_each(statement, &mut |node| {
                if is_local_id(node, seed_id) {
                    reads_seed = true;
                }
            });
            if reads_seed {
                break;
            }
            at += step;
        }
    }
    out
}

/// 一条语句在 `merge_window` 里的静态事实：赋给哪个局部、值是否纯、值里提到了哪些局部。
struct WindowFacts {
    target_id: Option<i32>,
    pure: bool,
    mentioned: HashSet<i32>,
}

/// 一对写之间的语句都只给别的局部赋纯值，不读 s、v，也不写要保持不变的值里读的局部。
fn merge_window(
    scalar: &LaneWrite<'_>,
    vector: &LaneWrite<'_>,
    lane: i32,
    vector_id: i32,
    reads: &HashMap<(usize, usize), HashSet<i32>>,
    window_facts: &HashMap<(usize, usize), WindowFacts>,
) -> bool {
    let (from, to) = if scalar.index < vector.index {
        (scalar, vector)
    } else {
        (vector, scalar)
    };
    let guarded_new_object = scalar.index < vector.index
        && matches!(&vector.value.kind, SemanticExpressionKind::NewObject { members, .. } if members.is_empty());
    let scalar_read = reads.get(&(scalar.block_addr, scalar.index));
    let vector_read = if guarded_new_object {
        None
    } else {
        reads.get(&(vector.block_addr, vector.index))
    };
    for at in (from.index + 1)..to.index {
        let Some(facts) = window_facts.get(&(from.block_addr, at)) else {
            return false;
        };
        let Some(target_id) = facts.target_id else {
            return false;
        };
        if target_id == lane
            || target_id == vector_id
            || scalar_read.is_some_and(|read| read.contains(&target_id))
            || vector_read.is_some_and(|read| read.contains(&target_id))
            || !facts.pure
            || facts.mentioned.contains(&lane)
            || facts.mentioned.contains(&vector_id)
        {
            return false;
        }
    }
    true
}

impl<'a> Regrouping<'a> {
    #[allow(clippy::too_many_arguments)]
    fn merge_lane<'b>(
        &self,
        body: &'b StructuredStatement,
        scalar_writes: &[LaneWrite<'b>],
        vector_writes: &[LaneWrite<'b>],
        vector: &Arc<SemanticExpression>,
        owner: &TypeKey,
        shape: &Layout,
        slot: usize,
        filling: bool,
        reads: &HashMap<(usize, usize), HashSet<i32>>,
        window_facts: &HashMap<(usize, usize), WindowFacts>,
    ) -> Option<StructuredStatement> {
        let lane = scalar_writes[0].local.clone();
        let lane_id = local_id_of(&lane)?;
        let vector_id = local_id_of(vector)?;
        if scalar_writes
            .iter()
            .filter(|w| !is_placeholder(&w.value))
            .count()
            != vector_writes
                .iter()
                .filter(|w| !is_placeholder(&w.value))
                .count()
        {
            return None;
        }
        let scalars: Vec<&LaneWrite<'b>> = scalar_writes
            .iter()
            .filter(|w| !is_placeholder(&w.value))
            .collect();
        let vectors: Vec<&LaneWrite<'b>> = vector_writes
            .iter()
            .filter(|w| !is_placeholder(&w.value))
            .collect();
        let lane_read = field_expr(
            shape.keys[slot].clone(),
            Some(vector.clone()),
            false,
            lane.ty.clone(),
            lane.evidence.clone(),
        );
        let mut taken = vec![false; vectors.len()];
        // (removed, kept, value)
        let mut pairs: Vec<(LaneWrite<'b>, LaneWrite<'b>, Arc<SemanticExpression>)> =
            Vec::new();
        let mut consistent = true;
        for write in &scalars {
            // 同一张语句表里最近的、中间只隔着中性语句的那处 v 的写。
            let mut partner: Option<usize> = None;
            for at in 0..vectors.len() {
                if !taken[at]
                    && vectors[at].block_addr == write.block_addr
                    && merge_window(write, vectors[at], lane_id, vector_id, reads, window_facts)
                    && (partner.is_none()
                        || (vectors[at].index as i32 - write.index as i32).abs()
                            < (vectors[partner.unwrap()].index as i32 - write.index as i32).abs())
                {
                    partner = Some(at);
                }
            }
            let partner = partner?;
            taken[partner] = true;
            let pair = vectors[partner];
            let value = &write.value;
            let assigned = &pair.value;
            // 两边都是声明的零初始化：零向量的分量就是零，一致。
            if is_zero_default(value) && is_zero_default(assigned) {
                pairs.push((
                    (*write).clone_lane(),
                    (*pair).clone_lane(),
                    assigned.clone(),
                ));
                continue;
            }
            if pair.index < write.index {
                // v = G; …; s = F
                let agrees_read = match &value.kind {
                    SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        key,
                    } => local_id_of(receiver) == Some(vector_id) && *key == shape.keys[slot],
                    _ => false,
                };
                let agrees = agrees_read
                    || (Regrouping::only_computes(value)
                        && !mentions(value, lane_id)
                        && !mentions(value, vector_id)
                        && !mentions(assigned, lane_id)
                        && self.is_component(
                            assigned,
                            &shape.keys[slot],
                            &shape.names[slot],
                            value,
                            lane_id,
                        ));
                if !agrees {
                    return None;
                }
                pairs.push((
                    (*write).clone_lane(),
                    (*pair).clone_lane(),
                    assigned.clone(),
                ));
                continue;
            }
            // s = F; …; v = G：F 挪到 G 那句里算，读旧 s 的地方换成旧的 v.k。
            if !Regrouping::only_computes(value) {
                return None;
            }
            let moved = SemanticExpressionRewrite::expression(
                value.clone(),
                &|expression: Arc<SemanticExpression>| {
                    if is_local_id(&expression, lane_id) {
                        lane_read.clone()
                    } else {
                        expression
                    }
                },
                false,
            );
            if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                members,
                ..
            } = &assigned.kind
                && members.is_empty()
                && let Some(given_shape) = self.lifter.shape(object_type)
                && given_shape.names.len() == arguments.len()
            {
                let mut parts: Vec<Arc<SemanticExpression>> = Vec::new();
                for name in shape.names.iter() {
                    if name.as_ref() == shape.names[slot].as_ref() {
                        parts.push(moved.clone());
                        continue;
                    }
                    let Some(given_index) = given_shape
                        .names
                        .iter()
                        .position(|n| n.as_ref() == name.as_ref())
                    else {
                        return None;
                    };
                    let rewritten = SemanticExpressionRewrite::expression(
                        Arc::new(arguments[given_index].clone()),
                        &|expression: Arc<SemanticExpression>| {
                            if is_local_id(&expression, lane_id) {
                                moved.clone()
                            } else {
                                expression
                            }
                        },
                        false,
                    );
                    parts.push(Arc::new(owned(&rewritten)));
                }
                // 构造给了这一格却不是 s：这颗标量不是 v 拆出来的分量。只有窄一号的构造没给的那一格才填。
                let own = given_shape
                    .names
                    .iter()
                    .position(|n| n.as_ref() == shape.names[slot].as_ref());
                if let Some(own_index) = own {
                    let own_arg = &arguments[own_index];
                    let is_lane_local = is_local_id(own_arg, lane_id);
                    if !is_lane_local
                        && (mentions(&Arc::new(own_arg.clone()), lane_id)
                            || !self.lifter.same_value(own_arg, value))
                    {
                        return None;
                    }
                }
                consistent &= own.is_some();
                let _ = owner;
                pairs.push((
                    (*write).clone_lane(),
                    (*pair).clone_lane(),
                    new_object_expr(
                        object_type.clone(),
                        parts.iter().map(|p| owned(p)).collect(),
                        vector.ty.clone(),
                        assigned.evidence.clone(),
                    ),
                ));
                continue;
            }
            if mentions(assigned, lane_id)
                || !self.is_component(
                    assigned,
                    &shape.keys[slot],
                    &shape.names[slot],
                    value,
                    lane_id,
                )
            {
                return None;
            }
            pairs.push((
                (*write).clone_lane(),
                (*pair).clone_lane(),
                assigned.clone(),
            ));
        }

        let placeholders: Vec<&LaneWrite<'b>> = scalar_writes
            .iter()
            .filter(|w| is_placeholder(&w.value))
            .collect();
        if !consistent && !filling {
            return None;
        }
        if !consistent {
            // 不一致的那几对改变了 v.k：除了这几对自己，v 只许按别的分量读。
            let mut skipped: Vec<StructuredStatement> = Vec::new();
            for (removed, kept, _) in &pairs {
                let _ = (removed, kept);
            }
            for (removed, kept, _) in &pairs {
                if let Some(items) = block_statements(&removed.block) {
                    skipped.push(items[removed.index].clone());
                }
                if let Some(items) = block_statements(&kept.block) {
                    skipped.push(items[kept.index].clone());
                }
            }
            for placeholder in &placeholders {
                if let Some(items) = block_statements(&placeholder.block) {
                    skipped.push(items[placeholder.index].clone());
                }
            }
            for write in vector_writes.iter().filter(|w| is_placeholder(&w.value)) {
                if let Some(items) = block_statements(&write.block) {
                    skipped.push(items[write.index].clone());
                }
            }
            let count_locals_vec = |nodes: &[Arc<SemanticExpression>]| -> i32 {
                nodes
                    .iter()
                    .filter(|node| is_local_id(node, vector_id))
                    .count() as i32
            };
            let count_other = |nodes: &[Arc<SemanticExpression>]| -> i32 {
                nodes.iter().filter(|node| matches!(&node.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), key } if local_id_of(receiver) == Some(vector_id) && *key != shape.keys[slot])).count() as i32
            };
            let everywhere = StructuredExpressionWalk::all(body);
            let mut in_pairs: Vec<Arc<SemanticExpression>> = Vec::new();
            for stmt in &skipped {
                in_pairs.extend(StructuredExpressionWalk::all(stmt));
            }
            if count_locals_vec(&everywhere) - count_locals_vec(&in_pairs)
                != count_other(&everywhere) - count_other(&in_pairs)
            {
                return None;
            }
        }

        let mut plan: HashMap<(usize, usize), Option<StructuredStatement>> = HashMap::new();
        for (removed, kept, value) in &pairs {
            plan.insert((removed.block_addr, removed.index), None);
            if !std::ptr::eq(value, &kept.value) && !Arc::ptr_eq(value, &kept.value) {
                if let Some(items) = block_statements(&kept.block)
                    && let StructuredStatement::Semantic {
                        statement:
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign { target, .. },
                                ..
                            },
                        evidence,
                    } = &items[kept.index]
                {
                    plan.insert(
                        (kept.block_addr, kept.index),
                        Some(semantic_stmt(
                            assign_semantic(target.clone(), value.clone(), evidence),
                            evidence.clone(),
                        )),
                    );
                }
            }
        }
        for placeholder in &placeholders {
            plan.insert((placeholder.block_addr, placeholder.index), None);
        }

        fn rewrite_block(
            block: &StructuredStatement,
            plan: &HashMap<(usize, usize), Option<StructuredStatement>>,
        ) -> StructuredStatement {
            let Some(statements) = block_statements(block) else {
                return StructuredRewrite::map_children(
                    block,
                    JumpScope::root(None),
                    &|child, _| rewrite_block(child, plan),
                );
            };
            let addr = stmt_addr(block);
            let mut output: Vec<StructuredStatement> = Vec::new();
            for (index, item) in statements.iter().enumerate() {
                if let Some(edited) = plan.get(&(addr, index)) {
                    if let Some(edited) = edited {
                        output.push(edited.clone());
                    }
                    continue;
                }
                output.push(StructuredRewrite::map_children(
                    item,
                    JumpScope::root(None),
                    &|child, _| rewrite_block(child, plan),
                ));
            }
            block_with(block, output)
        }
        let rewritten = rewrite_block(body, &plan);
        Some(StructuredExpressionMap::map(
            &rewritten,
            &|expression: Arc<SemanticExpression>| {
                if is_local_id(&expression, lane_id) {
                    lane_read.clone()
                } else {
                    expression
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        ))
    }
}

impl<'b> LaneWrite<'b> {
    fn clone_lane(&self) -> LaneWrite<'b> {
        LaneWrite {
            block_addr: self.block_addr,
            block: self.block,
            index: self.index,
            local: self.local.clone(),
            value: self.value.clone(),
        }
    }
}

/// C# `private sealed class Functions(IValueFunctionTemplates? templates, MethodKey caller)`。
pub(crate) struct TemplateFunctions {
    templates: Option<Arc<dyn IValueFunctionTemplates>>,
    caller: MethodKey,
    by_owner: RefCell<HashMap<TypeKey, Vec<Arc<ValueFunctionTemplate>>>>,
}

impl TemplateFunctions {
    fn new(templates: Option<Arc<dyn IValueFunctionTemplates>>, caller: MethodKey) -> Self {
        Self {
            templates,
            caller,
            by_owner: RefCell::new(HashMap::new()),
        }
    }

    fn for_(
        &self,
        expressions: &[Arc<SemanticExpression>],
        returns: Option<&TypeKey>,
        caller_owned: bool,
    ) -> Vec<Arc<ValueFunctionTemplate>> {
        let Some(templates) = &self.templates else {
            return Vec::new();
        };
        let mut owners: Vec<TypeKey> = Vec::new();
        fn add(owners: &mut Vec<TypeKey>, ty: TypeKey) {
            if !owners
                .iter()
                .any(|owner| TypeKey::same_definition(owner, &ty))
            {
                owners.push(ty);
            }
        }
        if let Some(result) = returns {
            add(&mut owners, result.clone());
        }
        for expression in expressions {
            CoreWalk::for_each(Some(expression), &mut |node| {
                if let TypeConstraint::ManagedValue { ty, .. } = &node.ty {
                    add(&mut owners, ty.clone());
                }
            });
        }
        if caller_owned {
            add(&mut owners, self.caller.declaring_type.clone());
        }
        let mut out: Vec<Arc<ValueFunctionTemplate>> = Vec::new();
        for owner in owners {
            let mut cache = self.by_owner.borrow_mut();
            let list = cache.entry(owner.clone()).or_insert_with(|| {
                templates
                    .functions(&self.caller, &owner)
                    .into_iter()
                    .map(Arc::new)
                    .collect()
            });
            let owner_is_caller =
                TypeKey::same_definition(&owner, &self.caller.declaring_type);
            for template in list.iter() {
                // 调用方自己不算（反编译 Vector3.Cross 时它的体就是它自己的模板）。
                let is_caller = owner_is_caller
                    && template.method.name == self.caller.name
                    && (template.method.token.is_none()
                        || self.caller.token.is_none()
                        || template.method.token == self.caller.token);
                if !is_caller {
                    out.push(template.clone());
                }
            }
        }
        out
    }
}

/// `Lifter.Shape` 的布局，C# `(string[] Names, FieldKey[] Keys, TypeConstraint.Float Scalar)`。
pub(crate) struct Layout {
    pub(crate) names: Vec<Arc<str>>,
    pub(crate) keys: Vec<FieldKey>,
    pub(crate) scalar: TypeConstraint,
}

/// `Lifter.Slot` 的结果，C# `(TypeKey Type, TypeConstraint VectorType, int Slot, string Skeleton)`。
pub(crate) struct SlotInfo {
    pub(crate) ty: TypeKey,
    pub(crate) vector_type: TypeConstraint,
    pub(crate) slot: usize,
    pub(crate) skeleton: String,
}

type Bindings = HashMap<(i32, String), Arc<SemanticExpression>>;

const MAXIMUM_TERMS: usize = 8;
const MAXIMUM_TERM_STEPS: i32 = 200_000;

/// C# `private sealed class Lifter(...)`。
pub(crate) struct Lifter<'a> {
    fields: &'a dyn IInstanceFieldLookup,
    constructors: &'a dyn ITrivialConstructorLookup,
    operators: &'a dyn IOperatorDeclarationLookup,
    methods: Option<&'a dyn IMethodDeclarationLookup>,
    context: TypeKey,
    aliases: &'a HashMap<i32, Arc<SemanticExpression>>,
    constructed: &'a HashMap<i32, Arc<SemanticExpression>>,
    functions: &'a TemplateFunctions,
    layouts: RefCell<HashMap<TypeKey, Option<Arc<Layout>>>>,
    term_steps: Cell<i32>,
}

impl<'a> Lifter<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        fields: &'a dyn IInstanceFieldLookup,
        constructors: &'a dyn ITrivialConstructorLookup,
        operators: &'a dyn IOperatorDeclarationLookup,
        methods: Option<&'a dyn IMethodDeclarationLookup>,
        context: TypeKey,
        aliases: &'a HashMap<i32, Arc<SemanticExpression>>,
        constructed: &'a HashMap<i32, Arc<SemanticExpression>>,
        functions: &'a TemplateFunctions,
    ) -> Self {
        Self {
            fields,
            constructors,
            operators,
            methods,
            context,
            aliases,
            constructed,
            functions,
            layouts: RefCell::new(HashMap::new()),
            term_steps: Cell::new(0),
        }
    }

    pub(crate) fn try_lift(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        // 整颗值的取负：类型自己声明了 op_UnaryNegation 时就是它。
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "-"
            && let TypeConstraint::ManagedValue {
                ty: negated_type, ..
            } = &operand.ty
            && let TypeConstraint::ManagedValue {
                ty: result_type, ..
            } = &expression.ty
            && TypeKey::same_definition(negated_type, result_type)
            && self.shape(negated_type).is_some()
        {
            return self.operator(
                negated_type,
                "op_UnaryNegation",
                &[operand.clone()],
                &[None],
                &expression.ty,
                &expression.evidence,
            );
        }

        // 对象初始化器（没写的成员是 0）。
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &expression.kind
            && !members.is_empty()
            && let Some((field_names, field_scalar)) =
                ValueFunctionTemplates::float_fields(object_type, self.fields)
        {
            let mut parts: Vec<Arc<SemanticExpression>> = Vec::new();
            for name in field_names.iter() {
                let at = members.iter().position(|member| member.name == *name);
                match at {
                    Some(at) if at < arguments.len() => parts.push(Arc::new(arguments[at].clone())),
                    _ => parts.push(Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Constant {
                            value: ConstValue::F32(0.0),
                            written_to_register: false,
                        },
                        field_scalar.clone(),
                        expression.evidence.clone(),
                    ))),
                }
            }
            let names: Vec<Arc<str>> = field_names.to_vec();
            return self.template(
                &parts,
                object_type,
                &names,
                &expression.ty,
                &expression.evidence,
            );
        }

        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            members,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !members.is_empty() || arguments.len() < 2 {
            return None;
        }
        let shape = self.shape(object_type)?;
        if shape.names.len() != arguments.len() {
            return None;
        }
        let parts: Vec<Arc<SemanticExpression>> =
            arguments.iter().map(|a| Arc::new(a.clone())).collect();
        let lifted = self.vector(
            &parts,
            object_type,
            &shape.names,
            &shape.scalar,
            &expression.ty,
            &expression.evidence,
        )?;
        // 本来就写成 new T(a, b, c) 的普通构造不算：至少要收成一次运算或一颗整值。
        if matches!(lifted.kind, SemanticExpressionKind::NewObject { .. }) {
            None
        } else {
            Some(lifted)
        }
    }

    /// 收得了的向量类型的布局：值类型，实例字段全是同宽的浮点（按偏移排），有一个按布局顺序逐个写它们的平凡构造器。
    pub(crate) fn shape(&self, ty: &TypeKey) -> Option<Arc<Layout>> {
        if let Some(known) = self.layouts.borrow().get(ty) {
            return known.clone();
        }
        let mut result: Option<Arc<Layout>> = None;
        if let Some(layout_fields) = self
            .fields
            .value_type_instance_fields(ty, Some(&self.context))
            && layout_fields.len() >= 2
            && layout_fields
                .iter()
                .all(|field| matches!(field.ty, TypeConstraint::Float { .. }))
            && {
                let mut widths: Vec<i32> = layout_fields
                    .iter()
                    .filter_map(|field| float_width(&field.ty))
                    .collect();
                widths.dedup();
                widths.len() == 1
            }
            && let Some(assigned) = self
                .constructors
                .trivial_constructor_fields(ty, layout_fields.len() as i32)
        {
            let mut ordered: Vec<_> = layout_fields.iter().collect();
            ordered.sort_by_key(|field| field.offset);
            let layout_names: Vec<Arc<str>> =
                ordered.iter().map(|field| field.key.name.clone()).collect();
            let assigned_names: Vec<Arc<str>> =
                assigned.iter().map(|key| key.name.clone()).collect();
            if assigned_names == layout_names {
                result = Some(Arc::new(Layout {
                    names: layout_names,
                    keys: ordered.iter().map(|field| field.key.clone()).collect(),
                    scalar: layout_fields[0].ty.clone(),
                }));
            }
        }
        self.layouts.borrow_mut().insert(ty.clone(), result.clone());
        result
    }

    fn resolve(&self, part: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let Some(id) = local_id_of(part)
            && let Some(aliased) = self.aliases.get(&id)
        {
            aliased.clone()
        } else {
            part.clone()
        }
    }

    fn resolve_value(&self, part: &SemanticExpression) -> SemanticExpression {
        if let Some(id) = local_id_of(part)
            && let Some(aliased) = self.aliases.get(&id)
        {
            (**aliased).clone()
        } else {
            part.clone()
        }
    }

    pub(crate) fn same_value(&self, left: &SemanticExpression, right: &SemanticExpression) -> bool {
        StructuralEquality::equal_expression(left, right)
            || FloatPolynomial::same(left, right, &|expression: &SemanticExpression| {
                self.resolve_value(expression)
            })
    }
}

fn const_render(value: &ConstValue) -> String {
    match value {
        ConstValue::Null => "null".to_string(),
        ConstValue::Bool(v) => v.to_string(),
        ConstValue::Char(v) => (*v as u32).to_string(),
        ConstValue::I8(v) => v.to_string(),
        ConstValue::I16(v) => v.to_string(),
        ConstValue::I32(v) => v.to_string(),
        ConstValue::I64(v) => v.to_string(),
        ConstValue::U8(v) => v.to_string(),
        ConstValue::U16(v) => v.to_string(),
        ConstValue::U32(v) => v.to_string(),
        ConstValue::U64(v) => v.to_string(),
        ConstValue::F32(v) => v.to_string(),
        ConstValue::F64(v) => v.to_string(),
        ConstValue::Str(v) => v.to_string(),
        ConstValue::Type(_) => "type".to_string(),
        ConstValue::Undef => "undef".to_string(),
        ConstValue::Other(_) => "?".to_string(),
    }
}

impl<'a> Lifter<'a> {
    /// 值读到的向量分量都是同一个分量时，给出类型、分量号，以及把分量名抽掉之后的骨架。
    pub(crate) fn slot(&self, value: &SemanticExpression) -> Option<SlotInfo> {
        fn render(
            lifter: &Lifter,
            expression: &SemanticExpression,
            found: &mut Option<(TypeKey, TypeConstraint, usize)>,
            mixed: &mut bool,
        ) -> String {
            if *mixed {
                return String::new();
            }
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } if lifter.aliases.contains_key(id) => {
                    let aliased = lifter.aliases.get(id).unwrap().clone();
                    render(lifter, &aliased, found, mixed)
                }
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    key,
                } if matches!(&receiver.ty, TypeConstraint::ManagedValue { ty: owner, .. } if lifter.shape(owner).is_some_and(|shape| shape.names.iter().any(|n| n.as_ref() == key.name.as_ref()))) =>
                {
                    let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
                        unreachable!()
                    };
                    let shape = lifter.shape(owner).unwrap();
                    let slot = shape
                        .names
                        .iter()
                        .position(|n| n.as_ref() == key.name.as_ref())
                        .unwrap();
                    if let Some((_, _, seen_slot)) = found
                        && *seen_slot != slot
                    {
                        *mixed = true;
                    }
                    if found.is_none() {
                        *found = Some((owner.clone(), receiver.ty.clone(), slot));
                    }
                    format!("{}.", render(lifter, receiver, found, mixed)) + "#"
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    key,
                    ..
                } => format!("{}.{}", render(lifter, receiver, found, mixed), key.name),
                SemanticExpressionKind::Field { key, .. } => {
                    // 不带 token：同一字段经成对加载来的键带 token、按偏移查到的不带。NOTE(port)：声明类型渲为全名。
                    format!("{}::{}", key.declaring_type.full_name(), key.name)
                }
                SemanticExpressionKind::Local { id, .. } => format!("L{}", id),
                SemanticExpressionKind::Parameter { index, .. } => format!("P{}", index),
                SemanticExpressionKind::Constant { value, .. } => {
                    format!("C{}", const_render(value))
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second: None,
                    ..
                } => format!(
                    "{}[{}]",
                    render(lifter, array, found, mixed),
                    render(lifter, index, found, mixed)
                ),
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+f" | "*f") => {
                    let left_text = render(lifter, left, found, mixed);
                    let right_text = render(lifter, right, found, mixed);
                    if left_text <= right_text {
                        format!("({} {} {})", left_text, operator, right_text)
                    } else {
                        format!("({} {} {})", right_text, operator, left_text)
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } => format!(
                    "({} {} {})",
                    render(lifter, left, found, mixed),
                    operator,
                    render(lifter, right, found, mixed)
                ),
                SemanticExpressionKind::Unary { operator, operand } => {
                    format!("{}({})", operator, render(lifter, operand, found, mixed))
                }
                SemanticExpressionKind::Call {
                    method: Some(method),
                    arguments,
                    ..
                } if ValueFunctionTemplates::is_math(expression) => {
                    let rendered: Vec<String> = arguments
                        .iter()
                        .map(|a| render(lifter, a, found, mixed))
                        .collect();
                    format!("{}({})", method.name, rendered.join(", "))
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                    format!(
                        "select({}, {}, {})",
                        SemanticDump::expression(&arguments[0]),
                        render(lifter, &arguments[1], found, mixed),
                        render(lifter, &arguments[2], found, mixed)
                    )
                }
                SemanticExpressionKind::Call {
                    receiver: Some(owner),
                    method: Some(method),
                    ..
                } if InlinedAccessorPurity::is_pure_load(expression) => {
                    format!("{}.{}", render(lifter, owner, found, mixed), method.name)
                }
                _ => {
                    *mixed = true;
                    String::new()
                }
            }
        }

        let mut found: Option<(TypeKey, TypeConstraint, usize)> = None;
        let mut mixed = false;
        let skeleton = render(self, value, &mut found, &mut mixed);
        found
            .map(|(ty, vector_type, slot)| SlotInfo {
                ty,
                vector_type,
                slot,
                skeleton,
            })
            .filter(|_| !mixed)
    }

    /// 各分量是同一个向量表达式的分量时给出它（叶子是整颗值时就是那颗值）。
    pub(crate) fn vector(
        &self,
        parts: &[Arc<SemanticExpression>],
        ty: &TypeKey,
        names: &[Arc<str>],
        scalar: &TypeConstraint,
        vector_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        self.componentwise(parts, ty, names, scalar, vector_type, evidence)
            .or_else(|| self.template(parts, ty, names, vector_type, evidence))
    }

    /// 运算结果的一个分量写回分量上的运算（`(v * s).x` → `v.x * s`）。
    fn component_of_operator(part: &SemanticExpression) -> SemanticExpression {
        match &part.kind {
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Arc::new(Self::component_of_operator(operand)),
                    },
                    part.ty.clone(),
                    part.evidence.clone(),
                )
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Call { method: Some(method), .. } if method.name.starts_with("op_"))
                || matches!(receiver.kind, SemanticExpressionKind::Binary { .. }) =>
            {
                SplitVectorTemporary::project(receiver, part)
                    .map(|projected| (*projected).clone())
                    .unwrap_or_else(|| part.clone())
            }
            _ => part.clone(),
        }
    }

    fn componentwise(
        &self,
        parts_in: &[Arc<SemanticExpression>],
        ty: &TypeKey,
        names: &[Arc<str>],
        scalar: &TypeConstraint,
        vector_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let parts_owned: Vec<SemanticExpression> = parts_in
            .iter()
            .map(|part| Self::component_of_operator(&self.resolve_value(part)))
            .collect();
        let parts: Vec<Arc<SemanticExpression>> =
            parts_owned.iter().map(|p| Arc::new(p.clone())).collect();
        let leaves = &parts;
        let first_field = leaves.iter().find_map(|leaf| match &leaf.kind {
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => Some(receiver.clone()),
            _ => None,
        });
        if let Some(first) = &first_field
            && let TypeConstraint::ManagedValue { ty: owner, .. } = &first.ty
            && TypeKey::same_definition(owner, ty)
            && Self::is_pure(first)
            && leaves.iter().enumerate().all(|(slot, part)| {
                (match &part.kind {
                    SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        key,
                    } => {
                        key.name == names[slot]
                            && StructuralEquality::equal_expression(receiver, first)
                    }
                    _ => false,
                }) || self.component_of(first, slot, part, names)
            })
        {
            return Some(first.clone());
        }

        if parts.iter().all(|part| matches!(&part.kind, SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" && matches!(operand.ty, TypeConstraint::Float { .. })))
            && {
                let operands: Vec<Arc<SemanticExpression>> = parts
                    .iter()
                    .map(|part| match &part.kind {
                        SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                        _ => unreachable!(),
                    })
                    .collect();
                self.vector(&operands, ty, names, scalar, vector_type, evidence)
            }
            .and_then(|operand| self.operator(ty, "op_UnaryNegation", &[operand], &[None], vector_type, evidence))
            .is_some()
        {
            let operands: Vec<Arc<SemanticExpression>> = parts
                .iter()
                .map(|part| match &part.kind {
                    SemanticExpressionKind::Unary { operand, .. } => operand.clone(),
                    _ => unreachable!(),
                })
                .collect();
            let operand = self.vector(&operands, ty, names, scalar, vector_type, evidence)?;
            return self.operator(ty, "op_UnaryNegation", &[operand], &[None], vector_type, evidence);
        }

        // 同一条件的逐路选择就是整颗值上的选择。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: head_arguments,
            ..
        } = &parts[0].kind
            && name.as_ref() == "ssa.select"
            && head_arguments.len() == 3
            && Self::is_pure_condition(&head_arguments[0])
            && parts.iter().all(|part| matches!(&part.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "ssa.select" && arguments.len() == 3 && StructuralEquality::equal_expression(&arguments[0], &head_arguments[0])))
        {
            let pick = |which: usize| -> Vec<Arc<SemanticExpression>> {
                parts
                    .iter()
                    .map(|part| match &part.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => Arc::new(arguments[which].clone()),
                        _ => unreachable!(),
                    })
                    .collect()
            };
            if let (Some(chosen), Some(otherwise)) = (
                self.vector(&pick(1), ty, names, scalar, vector_type, evidence),
                self.vector(&pick(2), ty, names, scalar, vector_type, evidence),
            ) {
                // `select with { Arguments = [condition, chosen, otherwise], Type = vectorType }`：其余字段原样保留。
                let mut kind = parts[0].kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut kind {
                    *arguments = Arc::from(vec![arguments[0].clone(), (*chosen).clone(), (*otherwise).clone()]);
                }
                return Some(Arc::new(SemanticExpression::new(kind, vector_type.clone(), evidence.clone())));
            }
            return None;
        }

        let SemanticExpressionKind::Binary { operator: op, .. } = &parts[0].kind else {
            return None;
        };
        if !parts.iter().all(|part| matches!(&part.kind, SemanticExpressionKind::Binary { operator, .. } if operator == op))
            || !matches!(parts[0].ty, TypeConstraint::Float { .. })
        {
            return None;
        }
        let op = op.clone();
        // 交换律：其余分量按第一个分量摆正左右。
        let oriented: Vec<Arc<SemanticExpression>> = if matches!(op.as_ref(), "+f" | "*f") {
            parts
                .iter()
                .map(|part| self.oriented(part, &parts[0]))
                .collect()
        } else {
            parts.clone()
        };
        let sides = |which: bool| -> Vec<Arc<SemanticExpression>> {
            oriented
                .iter()
                .map(|part| match &part.kind {
                    SemanticExpressionKind::Binary { left, right, .. } => {
                        if which {
                            left.clone()
                        } else {
                            right.clone()
                        }
                    }
                    _ => unreachable!(),
                })
                .collect()
        };
        let lefts = sides(true);
        let rights = sides(false);
        let left = self.vector(&lefts, ty, names, scalar, vector_type, evidence);
        let right = self.vector(&rights, ty, names, scalar, vector_type, evidence);
        match op.as_ref() {
            "+f" | "-f" if left.is_some() && right.is_some() => self.operator(
                ty,
                if op.as_ref() == "+f" {
                    "op_Addition"
                } else {
                    "op_Subtraction"
                },
                &[left.unwrap(), right.unwrap()],
                &[None, None],
                vector_type,
                evidence,
            ),
            "*f" | "/f" if left.is_some() && Self::same(&rights, scalar).is_some() => {
                let factor = Self::same(&rights, scalar).unwrap();
                self.operator(
                    ty,
                    if op.as_ref() == "*f" {
                        "op_Multiply"
                    } else {
                        "op_Division"
                    },
                    &[left.unwrap(), factor],
                    &[None, Some(scalar.clone())],
                    vector_type,
                    evidence,
                )
            }
            "*f" if right.is_some() && Self::same(&lefts, scalar).is_some() => {
                let factor = Self::same(&lefts, scalar).unwrap();
                self.operator(
                    ty,
                    "op_Multiply",
                    &[factor, right.unwrap()],
                    &[Some(scalar.clone()), None],
                    vector_type,
                    evidence,
                )
            }
            _ => None,
        }
    }

    fn component_of(
        &self,
        owner: &SemanticExpression,
        slot: usize,
        part: &Arc<SemanticExpression>,
        names: &[Arc<str>],
    ) -> bool {
        if let Some(id) = local_id_of(owner)
            && let Some(created) = self.constructed.get(&id)
            && let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind
            && slot < arguments.len()
            && StructuralEquality::equal_expression(&arguments[slot], part)
        {
            return true;
        }
        if let SemanticExpressionKind::Field { key, .. } = &owner.kind
            && KnownPureCalls::is_constant_field(owner)
            && let SemanticExpressionKind::Constant { value, .. } = &part.kind
            && let Some(literal) = const_to_f64(value)
            && let Some(known) =
                KnownVectorConstants::component(&key.declaring_type.name, &key.name, &names[slot])
        {
            return literal == known;
        }
        false
    }

    fn oriented(
        &self,
        part: &Arc<SemanticExpression>,
        first: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        fn kind(lifter: &Lifter, operand: &SemanticExpression) -> String {
            match lifter.slot(operand) {
                Some(slot) => format!("V{}", slot.skeleton),
                None => "S".to_string(),
            }
        }
        let (
            SemanticExpressionKind::Binary {
                left: p_left,
                right: p_right,
                ..
            },
            SemanticExpressionKind::Binary { left: f_left, .. },
        ) = (&part.kind, &first.kind)
        else {
            return part.clone();
        };
        let expected = kind(self, f_left);
        if kind(self, p_left) != expected && kind(self, p_right) == expected {
            match &part.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } => Some(binary_expr(
                    operator,
                    right.clone(),
                    left.clone(),
                    part.ty.clone(),
                    part.evidence.clone(),
                )),
                _ => None,
            }
            .unwrap_or_else(|| part.clone())
        } else {
            part.clone()
        }
    }
}

impl<'a> Lifter<'a> {
    /// 各分量恰是某个返回 `ty` 的纯值函数模板的各分量：写回那次调用。
    fn template(
        &self,
        parts: &[Arc<SemanticExpression>],
        ty: &TypeKey,
        names: &[Arc<str>],
        vector_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        for template in self.functions.for_(parts, Some(ty), true) {
            let TypeConstraint::ManagedValue { ty: returns, .. } = &template.returns else {
                continue;
            };
            if !TypeKey::same_definition(returns, ty)
                || template
                    .names
                    .iter()
                    .map(|n| n.as_ref())
                    .collect::<Vec<_>>()
                    != names.iter().map(|n| n.as_ref()).collect::<Vec<_>>()
            {
                continue;
            }
            if let Some(arguments) = self.bind_parts(&template, parts, evidence) {
                return Some(Self::invoke(&template, &arguments, vector_type, evidence));
            }
        }
        None
    }

    /// 分量式子 `value` 可能出自的返回向量的模板。
    pub(crate) fn vector_templates(
        &self,
        value: &Arc<SemanticExpression>,
    ) -> Vec<Arc<ValueFunctionTemplate>> {
        self.functions
            .for_(&[value.clone()], None, true)
            .into_iter()
            .filter(|template| !template.names.is_empty())
            .collect()
    }

    /// 浮点式子恰是某个返回标量的纯值函数模板（`Vector3.SqrMagnitude` 一类）时写回那次调用。
    pub(crate) fn try_scalar(
        &self,
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(&expression.kind, SemanticExpressionKind::Binary { .. })
            || !matches!(expression.ty, TypeConstraint::Float { .. })
        {
            return None;
        }
        if let Some(squares) = self.square_sum(expression) {
            return Some(squares);
        }
        for template in self.functions.for_(&[expression.clone()], None, false) {
            if template.names.is_empty()
                && matches!(template.returns, TypeConstraint::Float { .. })
                && let Some(arguments) = self.bind_parts(
                    &template,
                    std::slice::from_ref(expression),
                    &expression.evidence,
                )
            {
                return Some(Self::invoke(
                    &template,
                    &arguments,
                    &expression.ty,
                    &expression.evidence,
                ));
            }
        }
        None
    }

    /// 各分量的平方和：各分量能提成一颗值时就是它的 `sqrMagnitude`。
    fn square_sum(&self, expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let mut addends: Vec<(bool, Arc<SemanticExpression>)> = Vec::new();
        self.addends(expression, false, &mut addends);
        if addends.len() < 2 || addends.len() > 4 || addends.iter().any(|(negated, _)| *negated) {
            return None;
        }
        let mut roots: Vec<Arc<SemanticExpression>> = Vec::new();
        for (_, term) in &addends {
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &term.kind
            else {
                return None;
            };
            if operator.as_ref() != "*f" || !self.same_value(left, right) {
                return None;
            }
            roots.push(self.resolve(left));
        }
        // 写回的是 Unity 向量的属性：别的类型上同名字段的平方和（四元数、Color）没有它。
        let root_info = self.slot(&roots[0])?;
        if !(root_info.ty.namespace.as_ref() == "UnityEngine"
            && matches!(
                root_info.ty.name.as_ref(),
                "Vector2" | "Vector3" | "Vector4"
            ))
        {
            return None;
        }
        let shape = self.shape(&root_info.ty)?;
        if shape.names.len() != roots.len() {
            return None;
        }
        let mut parts: Vec<Option<Arc<SemanticExpression>>> =
            (0..shape.names.len()).map(|_| None).collect();
        for root in &roots {
            let info = self.slot(root)?;
            if !TypeKey::same_definition(&info.ty, &root_info.ty) || parts[info.slot].is_some() {
                return None;
            }
            parts[info.slot] = Some(root.clone());
        }
        let part_values: Vec<Arc<SemanticExpression>> =
            parts.into_iter().map(|p| p.unwrap()).collect();
        let lifted = self.vector(
            &part_values,
            &root_info.ty,
            &shape.names,
            &shape.scalar,
            &root_info.vector_type,
            &expression.evidence,
        )?;
        if StructuredComponentwiseVectorPass::declares_getter(
            self.methods,
            &root_info.ty,
            "get_sqrMagnitude",
        ) {
            Some(call_expr(
                MethodKey::new(root_info.ty.clone(), "get_sqrMagnitude"),
                "get_sqrMagnitude",
                Some(lifted),
                Vec::new(),
                expression.ty.clone(),
                expression.evidence.clone(),
                Vec::new(),
            ))
        } else {
            None
        }
    }

    /// 一个分量按模板的第 `slot` 个分量绑定。
    pub(crate) fn extend(
        &self,
        template: &ValueFunctionTemplate,
        slot: usize,
        part: &Arc<SemanticExpression>,
        bindings: &Bindings,
    ) -> Option<Bindings> {
        let result: RefCell<Option<Bindings>> = RefCell::new(None);
        let pattern = &template.components[slot];
        self.match_pattern(pattern, part, bindings, &|bound: &Bindings| {
            *result.borrow_mut() = Some(bound.clone());
            true
        });
        result.into_inner()
    }

    /// 按形参顺序拼出实参；拼不出为 null。
    pub(crate) fn bind(
        &self,
        template: &ValueFunctionTemplate,
        bindings: &Bindings,
        evidence: &EvidenceSet,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        let mut arguments: Vec<Arc<SemanticExpression>> = Vec::new();
        for parameter in template.parameters.iter() {
            let param_index = match &parameter.kind {
                SemanticExpressionKind::Parameter { index, .. } => *index,
                _ => continue,
            };
            if let Some(whole) = bindings.get(&(param_index, String::new())) {
                arguments.push(whole.clone());
                continue;
            }
            // 向量形参的各分量各自是一式：分量齐全时按同样的提升拼成一颗值。
            let TypeConstraint::ManagedValue { ty: type_key, .. } = &parameter.ty else {
                return None;
            };
            let shape = self.shape(type_key)?;
            if !shape
                .names
                .iter()
                .all(|name| bindings.contains_key(&(param_index, name.to_string())))
            {
                return None;
            }
            let components: Vec<Arc<SemanticExpression>> = shape
                .names
                .iter()
                .map(|name| bindings[&(param_index, name.to_string())].clone())
                .collect();
            let vector_type = parameter.ty.clone();
            let lifted = match self.vector(
                &components,
                type_key,
                &shape.names,
                &shape.scalar,
                &vector_type,
                evidence,
            ) {
                Some(lifted) => lifted,
                None if components
                    .iter()
                    .all(|c| matches!(c.kind, SemanticExpressionKind::Constant { .. })) =>
                {
                    new_object_expr(
                        type_key.clone(),
                        components.iter().map(|c| owned(c)).collect(),
                        vector_type.clone(),
                        evidence.clone(),
                    )
                }
                None => return None,
            };
            arguments.push(lifted);
        }
        Some(arguments)
    }

    fn bind_parts(
        &self,
        template: &ValueFunctionTemplate,
        parts: &[Arc<SemanticExpression>],
        evidence: &EvidenceSet,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        fn next_slot(
            lifter: &Lifter,
            template: &ValueFunctionTemplate,
            parts: &[Arc<SemanticExpression>],
            evidence: &EvidenceSet,
            slot: usize,
            bindings: &Bindings,
            result: &RefCell<Option<Vec<Arc<SemanticExpression>>>>,
            deepest: &Cell<i32>,
        ) -> bool {
            deepest.set(deepest.get().max(slot as i32));
            if slot == parts.len() {
                let bound = lifter.bind(template, bindings, evidence);
                let ok = bound.is_some();
                *result.borrow_mut() = bound;
                ok
            } else {
                let pattern = &template.components[slot];
                lifter.match_pattern(pattern, &parts[slot], bindings, &|bound: &Bindings| {
                    next_slot(
                        lifter,
                        template,
                        parts,
                        evidence,
                        slot + 1,
                        bound,
                        result,
                        deepest,
                    )
                })
            }
        }
        let result: RefCell<Option<Vec<Arc<SemanticExpression>>>> = RefCell::new(None);
        let deepest = Cell::new(-1i32);
        next_slot(
            self,
            template,
            parts,
            evidence,
            0,
            &Bindings::new(),
            &result,
            &deepest,
        );
        let bound = result.borrow().clone();
        if trace_templates() && bound.is_none() && deepest.get() >= 1 {
            eprintln!(
                "[template] {}: 分量 {}/{} 对不上：{}",
                template.method.name,
                deepest.get(),
                parts.len(),
                if (deepest.get() as usize) < parts.len() {
                    SemanticDump::expression(&parts[deepest.get() as usize])
                } else {
                    "实参拼不出".to_string()
                }
            );
        }
        bound
    }

    /// C# `Lifter.Invoke`：实例方法的接收者排在形参表最前（序号 -1）。
    pub(crate) fn invoke(
        template: &ValueFunctionTemplate,
        arguments: &[Arc<SemanticExpression>],
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        fn param_index(parameter: &SemanticExpression) -> Option<i32> {
            if let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind {
                Some(*index)
            } else {
                None
            }
        }
        let instance = matches!(template.parameters.first().and_then(param_index), Some(-1));
        let (receiver, rest): (Option<Arc<SemanticExpression>>, &[Arc<SemanticExpression>]) =
            if instance {
                (Some(arguments[0].clone()), &arguments[1..])
            } else {
                (None, arguments)
            };
        let parameter_types: Vec<TypeConstraint> = template
            .parameters
            .iter()
            .filter(|p| param_index(p).is_some_and(|i| i >= 0))
            .map(|p| p.ty.clone())
            .collect();
        call_expr(
            template.method.clone(),
            &template.method.name.clone(),
            receiver,
            rest.iter().map(|a| owned(a)).collect(),
            ty.clone(),
            evidence.clone(),
            parameter_types,
        )
    }
}

impl<'a> Lifter<'a> {
    /// 模板节点与式子按交换律比，成功时把绑定交给 `then`（它失败就回溯换另一种顺序）。
    fn match_pattern(
        &self,
        pattern: &SemanticExpression,
        value_in: &Arc<SemanticExpression>,
        bindings: &Bindings,
        then: &dyn Fn(&Bindings) -> bool,
    ) -> bool {
        let value = self.resolve(value_in);
        if let Some((parameter, path)) = Self::leaf(pattern) {
            return Self::is_pure(&value)
                && self
                    .assign(parameter, &path, &value, bindings)
                    .is_some_and(|bound| then(&bound));
        }
        // 加减、乘按项比：顺序和括号是 SLP / 重结合留下的，不是值的一部分。
        if matches!(&pattern.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+f" | "-f" | "*f"))
            && self.match_terms(pattern, &value, bindings, then)
        {
            return true;
        }
        match &pattern.kind {
            SemanticExpressionKind::Binary {
                operator: p_op,
                left: p_left,
                right: p_right,
            } if matches!(&value.kind, SemanticExpressionKind::Binary { operator: v_op, .. } if v_op == p_op) =>
            {
                let SemanticExpressionKind::Binary {
                    left: v_left,
                    right: v_right,
                    ..
                } = &value.kind
                else {
                    unreachable!()
                };
                let forward = self.match_pattern(p_left, v_left, bindings, &|bound: &Bindings| {
                    self.match_pattern(p_right, v_right, bound, then)
                });
                forward
                    || (matches!(p_op.as_ref(), "+f" | "*f")
                        && self.match_pattern(p_left, v_right, bindings, &|bound: &Bindings| {
                            self.match_pattern(p_right, v_left, bound, then)
                        }))
            }
            SemanticExpressionKind::Unary {
                operator: p_op,
                operand: p_operand,
            } if p_op.as_ref() == "-"
                && matches!(&value.kind, SemanticExpressionKind::Unary { operator: v_op, .. } if v_op.as_ref() == "-") =>
            {
                let SemanticExpressionKind::Unary {
                    operand: v_operand, ..
                } = &value.kind
                else {
                    unreachable!()
                };
                self.match_pattern(p_operand, v_operand, bindings, then)
            }
            SemanticExpressionKind::Constant { .. }
                if matches!(value.kind, SemanticExpressionKind::Constant { .. })
                    && StructuralEquality::equal_expression(pattern, &value) =>
            {
                then(bindings)
            }
            SemanticExpressionKind::Call {
                method: Some(p_method),
                arguments: p_args,
                ..
            } if ValueFunctionTemplates::is_math(pattern)
                && ValueFunctionTemplates::is_math(&value) =>
            {
                let SemanticExpressionKind::Call {
                    method: Some(v_method),
                    arguments: v_args,
                    ..
                } = &value.kind
                else {
                    return false;
                };
                if p_method.name != v_method.name || p_args.len() != v_args.len() {
                    return false;
                }
                let swapped: Vec<SemanticExpression> = p_args.iter().rev().cloned().collect();
                self.match_each(p_args, v_args, 0, bindings, then)
                    || (matches!(p_method.name.as_ref(), "Min" | "Max")
                        && p_args.len() == 2
                        && self.match_each(&swapped, v_args, 0, bindings, then))
            }
            _ => false,
        }
    }

    fn match_terms(
        &self,
        pattern: &SemanticExpression,
        value: &Arc<SemanticExpression>,
        bindings: &Bindings,
        then: &dyn Fn(&Bindings) -> bool,
    ) -> bool {
        if self.term_steps.get() > MAXIMUM_TERM_STEPS {
            return false;
        }
        if matches!(&pattern.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "*f")
        {
            let mut wanted_factors: Vec<Arc<SemanticExpression>> = Vec::new();
            let mut actual_factors: Vec<Arc<SemanticExpression>> = Vec::new();
            let wanted_sign = self.factors(&arc_of(pattern), false, &mut wanted_factors);
            let actual_sign = self.factors(value, false, &mut actual_factors);
            return wanted_factors.len() > 2
                && wanted_sign == actual_sign
                && wanted_factors.len() == actual_factors.len()
                && wanted_factors.len() <= MAXIMUM_TERMS
                && self.match_each_term(&wanted_factors, &actual_factors, 0, 0, bindings, then);
        }
        let mut wanted: Vec<(bool, Arc<SemanticExpression>)> = Vec::new();
        let mut actual: Vec<(bool, Arc<SemanticExpression>)> = Vec::new();
        self.addends(&arc_of(pattern), false, &mut wanted);
        self.addends(value, false, &mut actual);
        wanted.len() == actual.len()
            && wanted.len() <= MAXIMUM_TERMS
            && self.match_each_addend(&wanted, &actual, 0, 0, bindings, then)
    }

    fn bump_term_steps(&self) -> bool {
        let next = self.term_steps.get() + 1;
        self.term_steps.set(next);
        next <= MAXIMUM_TERM_STEPS
    }

    fn match_each_addend(
        &self,
        wanted: &[(bool, Arc<SemanticExpression>)],
        actual: &[(bool, Arc<SemanticExpression>)],
        at: usize,
        used: i32,
        bindings: &Bindings,
        then: &dyn Fn(&Bindings) -> bool,
    ) -> bool {
        if at == wanted.len() {
            return then(bindings);
        }
        for index in 0..actual.len() {
            if (used & (1 << index)) == 0
                && actual[index].0 == wanted[at].0
                && self.bump_term_steps()
                && self.match_pattern(
                    &wanted[at].1,
                    &actual[index].1,
                    bindings,
                    &|bound: &Bindings| {
                        self.match_each_addend(
                            wanted,
                            actual,
                            at + 1,
                            used | (1 << index),
                            bound,
                            then,
                        )
                    },
                )
            {
                return true;
            }
        }
        false
    }

    fn match_each_term(
        &self,
        wanted: &[Arc<SemanticExpression>],
        actual: &[Arc<SemanticExpression>],
        at: usize,
        used: i32,
        bindings: &Bindings,
        then: &dyn Fn(&Bindings) -> bool,
    ) -> bool {
        if at == wanted.len() {
            return then(bindings);
        }
        for index in 0..actual.len() {
            if (used & (1 << index)) == 0
                && self.bump_term_steps()
                && self.match_pattern(
                    &wanted[at],
                    &actual[index],
                    bindings,
                    &|bound: &Bindings| {
                        self.match_each_term(
                            wanted,
                            actual,
                            at + 1,
                            used | (1 << index),
                            bound,
                            then,
                        )
                    },
                )
            {
                return true;
            }
        }
        false
    }

    fn addends(
        &self,
        expression: &Arc<SemanticExpression>,
        negated: bool,
        into: &mut Vec<(bool, Arc<SemanticExpression>)>,
    ) {
        let value = self.resolve(expression);
        match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+f" => {
                self.addends(left, negated, into);
                self.addends(right, negated, into);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "-f" => {
                self.addends(left, negated, into);
                self.addends(right, !negated, into);
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                self.addends(operand, !negated, into);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if operator.as_ref() == "*f" => {
                // 积里的负号提到项上（`(-x) * y`、`x * -2f`）。
                let mut factors: Vec<Arc<SemanticExpression>> = Vec::new();
                if self.factors(&value, false, &mut factors) {
                    let mut aggregate = (*factors[0]).clone();
                    for factor in &factors[1..] {
                        aggregate = SemanticExpression::new(
                            SemanticExpressionKind::Binary {
                                operator: Arc::from("*f"),
                                left: Arc::new(aggregate.clone()),
                                right: factor.clone(),
                            },
                            aggregate.ty.clone(),
                            aggregate.evidence.clone(),
                        );
                    }
                    into.push((!negated, Arc::new(aggregate)));
                } else {
                    let _ = (left, right);
                    into.push((negated, value.clone()));
                }
            }
            _ => into.push((negated, value.clone())),
        }
    }

    /// 摊平成乘项，返回总的负号。
    fn factors(
        &self,
        expression: &Arc<SemanticExpression>,
        negated: bool,
        into: &mut Vec<Arc<SemanticExpression>>,
    ) -> bool {
        let value = self.resolve(expression);
        match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "*f" => {
                let after_left = self.factors(left, negated, into);
                self.factors(right, after_left, into)
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                self.factors(operand, !negated, into)
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(number),
                ..
            } if *number < 0.0 => {
                into.push(Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F32(-number),
                        written_to_register: false,
                    },
                    value.ty.clone(),
                    value.evidence.clone(),
                )));
                !negated
            }
            _ => {
                into.push(value.clone());
                negated
            }
        }
    }

    fn match_each(
        &self,
        patterns: &[SemanticExpression],
        values: &[SemanticExpression],
        at: usize,
        bindings: &Bindings,
        then: &dyn Fn(&Bindings) -> bool,
    ) -> bool {
        if at == patterns.len() {
            then(bindings)
        } else {
            self.match_pattern(
                &patterns[at],
                &Arc::new(values[at].clone()),
                bindings,
                &|bound: &Bindings| self.match_each(patterns, values, at + 1, bound, then),
            )
        }
    }

    /// 形参的叶子：形参本身（路径为空）或它的逐层字段（`m.m00` → "m00"）。
    fn leaf(pattern: &SemanticExpression) -> Option<(i32, String)> {
        let mut names: Vec<Arc<str>> = Vec::new();
        let mut current: &SemanticExpression = pattern;
        while let SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            key,
        } = &current.kind
        {
            names.insert(0, key.name.clone());
            current = receiver;
        }
        if let SemanticExpressionKind::Parameter { index, .. } = &current.kind {
            let path = names
                .iter()
                .map(|n| n.as_ref())
                .collect::<Vec<_>>()
                .join(".");
            Some((*index, path))
        } else {
            None
        }
    }

    fn assign(
        &self,
        parameter: i32,
        path: &str,
        value: &Arc<SemanticExpression>,
        bindings: &Bindings,
    ) -> Option<Bindings> {
        if path.is_empty() {
            return match bindings.get(&(parameter, String::new())) {
                None => {
                    let mut next = bindings.clone();
                    next.insert((parameter, String::new()), value.clone());
                    Some(next)
                }
                Some(scalar) if self.same_value(scalar, value) => Some(bindings.clone()),
                _ => None,
            };
        }
        let components = bindings
            .keys()
            .any(|(param, p)| *param == parameter && !p.is_empty());
        if !components && let Some(owner) = Self::owner(value, path) {
            return match bindings.get(&(parameter, String::new())) {
                None => {
                    let mut next = bindings.clone();
                    next.insert((parameter, String::new()), owner);
                    Some(next)
                }
                Some(whole) if StructuralEquality::equal_expression(whole, &owner) => {
                    Some(bindings.clone())
                }
                _ => None,
            };
        }
        // 别的向量的另一个分量不当这一格的值；矩阵这种没有逐字段构造器的类型也一样。
        let last_segment = path.rsplit('.').next().unwrap_or(path);
        let mut blocked = bindings.contains_key(&(parameter, String::new()));
        if !blocked
            && let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } = &value.kind
            && let TypeConstraint::ManagedValue { ty: vector, .. } = &receiver.ty
        {
            blocked = self
                .shape(vector)
                .is_some_and(|shape| shape.names.iter().any(|n| n.as_ref() == key.name.as_ref()))
                || self
                    .fields
                    .value_type_instance_fields(vector, Some(&self.context))
                    .is_some_and(|fields| {
                        fields.iter().any(|f| f.key.name.as_ref() == last_segment)
                    });
        }
        if blocked {
            return None;
        }
        match bindings.get(&(parameter, path.to_string())) {
            None => {
                let mut next = bindings.clone();
                next.insert((parameter, path.to_string()), value.clone());
                Some(next)
            }
            Some(bound) if self.same_value(bound, value) => Some(bindings.clone()),
            _ => None,
        }
    }

    /// `value` 是某颗值沿 `path` 的字段读时给出那颗值。
    fn owner(value: &SemanticExpression, path: &str) -> Option<Arc<SemanticExpression>> {
        let mut current: SemanticExpression = value.clone();
        for name in path.split('.').rev() {
            let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
            } = &current.kind
            else {
                return None;
            };
            if key.name.as_ref() != name {
                return None;
            }
            current = (**receiver).clone();
        }
        if matches!(current.ty, TypeConstraint::ManagedValue { .. }) && Self::is_pure(&current) {
            Some(Arc::new(current))
        } else {
            None
        }
    }

    fn operator(
        &self,
        ty: &TypeKey,
        name: &str,
        arguments: &[Arc<SemanticExpression>],
        operands: &[Option<TypeConstraint>],
        vector_type: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        if !self.operators.declares_operator(ty, name, operands) {
            return None;
        }
        let parameter_types: Vec<TypeConstraint> = operands
            .iter()
            .map(|operand| operand.clone().unwrap_or_else(|| vector_type.clone()))
            .collect();
        Some(call_expr(
            MethodKey::new(ty.clone(), name),
            name,
            None,
            arguments.iter().map(|a| owned(a)).collect(),
            vector_type.clone(),
            evidence.clone(),
            parameter_types,
        ))
    }

    /// 各分量上完全相同、没有副作用的标量。
    fn same(
        parts: &[Arc<SemanticExpression>],
        scalar: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let head = &parts[0];
        if let Some(width) = float_width(&head.ty)
            && float_width(scalar) == Some(width)
            && Self::is_pure(head)
            && parts[1..]
                .iter()
                .all(|part| StructuralEquality::equal_expression(part, head))
        {
            Some(head.clone())
        } else {
            None
        }
    }

    /// 夹在窗口里的一句字段写：写的字段不是窗口的值读的，值本身也没有调用，就挡不住它们挪过去。
    pub(crate) fn writes_only_other_fields(
        statement: &StructuredStatement,
        reads: &[Arc<SemanticExpression>],
    ) -> bool {
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return false;
        };
        let SemanticExpressionKind::Field {
            key: written_key,
            receiver: written_receiver,
            ..
        } = &target.kind
        else {
            return false;
        };
        if reads.iter().any(|node| {
            matches!(node.kind, SemanticExpressionKind::ArrayElement { .. })
                || matches!(
                    &node.kind,
                    SemanticExpressionKind::Call {
                        receiver: Some(_),
                        ..
                    }
                )
        }) {
            return false;
        }
        if reads
            .iter()
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Field { key, .. } => Some(key),
                _ => None,
            })
            .any(|key| key.name == written_key.name)
        {
            return false;
        }
        Self::is_side_effect_free(value)
            && written_receiver
                .as_ref()
                .is_none_or(|receiver| Self::is_side_effect_free(receiver))
    }

    pub(crate) fn is_side_effect_free(expression: &SemanticExpression) -> bool {
        Self::is_pure(expression)
    }

    fn is_pure_condition(condition: &SemanticExpression) -> bool {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=") => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "&&" | "||") => {
                Self::is_pure_condition(left) && Self::is_pure_condition(right)
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                Self::is_pure_condition(operand)
            }
            _ => Self::is_pure(condition),
        }
    }

    /// 没有副作用、多求值一次少求值一次都一样的值。
    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_pure(receiver),
            SemanticExpressionKind::Call { .. } if ValueFunctionTemplates::is_math(expression) => {
                match &expression.kind {
                    SemanticExpressionKind::Call { arguments, .. } => {
                        arguments.iter().all(|a| Self::is_pure(a))
                    }
                    _ => unreachable!(),
                }
            }
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if InlinedAccessorPurity::is_pure_load(expression) => Self::is_pure(receiver),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                Self::is_pure_condition(&arguments[0])
                    && Self::is_pure(&arguments[1])
                    && Self::is_pure(&arguments[2])
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second: None,
                ..
            } => {
                Self::is_pure(array)
                    && matches!(
                        index.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                            | SemanticExpressionKind::Constant { .. }
                    )
            }
            SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "-" => {
                Self::is_pure(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            _ => false,
        }
    }
}
