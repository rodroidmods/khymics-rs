//! Port of `Khymics.Decompiler/Structuring/StructuredUnityRoundingPass.cs` (127 lines):
//! 单精度的取整按 Unity 的 <c>Mathf</c> 写回去。Unity 的 <c>Mathf.Floor(f)</c> 就是 <c>(float)Math.Floor(f)</c>、
//! <c>Mathf.RoundToInt(f)</c> 就是 <c>(int)Math.Round(f)</c>（2020–6000 同一实现，il2cpp 把它们内联成 <c>frintm s</c>、
//! banker's rounding 加 <c>fcvtzs</c>）。以前 <c>frintm s0, s0</c> 直接写成 <c>Math.Floor(x)</c>——那是 double 重载，赋回 float 局部就是 CS0266；
//! 内联的 RoundToInt 收成 <c>(int)Math.Round(x)</c>，源码里写的是 <c>Mathf.RoundToInt(x)</c>。规则只看运算本身与操作数是 32 位浮点：
//! <list type="bullet">
//! <item><c>(int)Math.Round/Floor/Ceiling((double)f)</c> → <c>Mathf.RoundToInt/FloorToInt/CeilToInt(f)</c>（转成 32 位整数）；</item>
//! <item><c>(float)Math.Round/Floor/Ceiling((double)f)</c> → <c>Mathf.Round/Floor/Ceil(f)</c>；</item>
//! <item>单精度的 <c>frintm / frintp / frintn</c> → <c>Mathf.Floor / Ceil / Round</c>，<c>fcvtms / fcvtps / fcvtns</c> → <c>…ToInt</c>。</item>
//! </list>
//! <c>frinta</c>（远离零舍入）不是 <c>Mathf.Round</c>（银行家舍入），不改。
//! 写成 Mathf 的哪个方法，本游戏 metadata 里就得有它：裁剪过的游戏里没有的方法源码没调过（链接器只留被 IL 引用的；jigsaw 没有 FloorToInt，
//! 源码是 <c>(int)Mathf.Floor</c>，clang 把 frintm + fcvtzs 合成了 fcvtms），按游戏自己的程序集编也不存在。没有时写指令本身的语义
//! <c>(int)Math.Floor((double)f)</c> / <c>(float)Math.Floor((double)f)</c>（float 取整后转 double 再转回是精确的，两种写法同值）。查不了 metadata 时照旧。
//!
//! NOTE(port): C# `context.FieldLookup as IMethodDeclarationLookup` 在 Rust 无 trait 对象向下转型：
//! 与 `structured_componentwise_vector_pass` / `structured_euler_angles_pass` 同口径，以
//! `with_lookups` 槽位持有 `IMethodDeclarationLookup`（`semantics::operator_declarations` 面），
//! 默认 `None` 时照旧直写 Mathf（C# 转型失败亦然）。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::operator_declarations::IMethodDeclarationLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn mathf_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

/// C# `StructuredUnityRoundingPass : IStructuredResugaringPass`（`Mathf` 静态字段即上方函数）。
pub struct StructuredUnityRoundingPass {
    methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
}

impl Default for StructuredUnityRoundingPass {
    fn default() -> Self {
        Self { methods: None }
    }
}

impl StructuredUnityRoundingPass {
    pub fn new() -> Self {
        Self::default()
    }

    /// 槽位装配（见文件头 NOTE(port)）。
    pub fn with_lookups(
        mut self,
        methods: Option<Arc<dyn IMethodDeclarationLookup + Send + Sync>>,
    ) -> Self {
        self.methods = methods;
        self
    }
}

impl IStructuredResugaringPass for StructuredUnityRoundingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let methods_face = self
            .methods
            .clone()
            .or_else(|| context.operator_method_declarations.clone());
        let methods = methods_face.as_deref();
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| Self::rewrite_expression(&expression, methods),
            none,
        ))
    }
}

impl StructuredUnityRoundingPass {
    /// C# `Rewrite(SemanticExpression, IMethodDeclarationLookup?)`。
    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        methods: Option<&(dyn IMethodDeclarationLookup + Send + Sync)>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if (operator.as_ref() == "float_convert" || operator.as_ref() == "int_convert")
                    && matches!(&expression.ty, TypeConstraint::Integer { width: 32, .. }) =>
            {
                if let Some((name, single)) = Self::math_rounding(operand) {
                    let to_int = match name {
                        "Round" => "RoundToInt",
                        "Floor" => "FloorToInt",
                        _ => "CeilToInt",
                    };
                    return Self::call(
                        to_int,
                        single,
                        Some(expression.ty.clone()),
                        expression,
                        methods,
                    );
                }
                expression.clone()
            }
            SemanticExpressionKind::Unary { operator, operand }
                if operator.as_ref() == "float_convert"
                    && matches!(&expression.ty, TypeConstraint::Float { width: 32, .. }) =>
            {
                if let Some((name, single)) = Self::math_rounding(operand) {
                    let renamed = if name == "Ceiling" { "Ceil" } else { name };
                    return Self::call(
                        renamed,
                        single,
                        Some(expression.ty.clone()),
                        expression,
                        methods,
                    );
                }
                expression.clone()
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.len() == 1
                && matches!(&arguments[0].ty, TypeConstraint::Float { width: 32, .. }) =>
            {
                if let Some(call_name) = Self::rounding_instruction(name) {
                    let operand = &arguments[0];
                    let result = Self::result(&expression.ty, call_name, operand);
                    return Self::call(call_name, operand.clone(), result, expression, methods);
                }
                expression.clone()
            }
            _ => expression.clone(),
        }
    }

    /// <summary><c>Math.Round / Floor / Ceiling</c> 作用在一次单精度 → 双精度的转换上：返回方法名和那颗单精度值。</summary>
    fn math_rounding(
        expression: &SemanticExpression,
    ) -> Option<(&'static str, SemanticExpression)> {
        // 外面一层转回 float 的 `(float)Math.Floor((double)f)`：float 取整的结果转 double 再转回是精确的，外层的 `(int)` 看穿它。
        let inner: &SemanticExpression = if let SemanticExpressionKind::Unary { operator, operand } =
            &expression.kind
            && operator.as_ref() == "float_convert"
            && matches!(&expression.ty, TypeConstraint::Float { width: 32, .. })
        {
            operand
        } else {
            expression
        };
        let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: None,
            arguments,
            ..
        } = &inner.kind
        else {
            return None;
        };
        let name: &'static str = match method.name.as_ref() {
            "Round" => "Round",
            "Floor" => "Floor",
            "Ceiling" => "Ceiling",
            _ => return None,
        };
        if !(method.declaring_type.namespace.as_ref() == "System"
            && method.declaring_type.name.as_ref() == "Math")
            || arguments.len() != 1
        {
            return None;
        }
        let SemanticExpressionKind::Unary { operator, operand } = &arguments[0].kind else {
            return None;
        };
        if operator.as_ref() != "float_convert"
            || !matches!(&arguments[0].ty, TypeConstraint::Float { width: 64, .. })
            || !matches!(&operand.ty, TypeConstraint::Float { width: 32, .. })
        {
            return None;
        }
        Some((name, (**operand).clone()))
    }

    /// C# `RoundingInstruction`。
    fn rounding_instruction(name: &str) -> Option<&'static str> {
        match name {
            "arm64.frintm" => Some("Floor"),
            "arm64.frintp" => Some("Ceil"),
            "arm64.frintn" => Some("Round"),
            "arm64.fcvtms" => Some("FloorToInt"),
            "arm64.fcvtps" => Some("CeilToInt"),
            "arm64.fcvtns" => Some("RoundToInt"),
            _ => None,
        }
    }

    /// <summary>取整到浮点的结果是 float；取整到整数的按指令写的整数宽度（只收 32 位，64 位整数不是 <c>…ToInt</c>）。</summary>
    fn result(
        ty: &TypeConstraint,
        name: &str,
        operand: &SemanticExpression,
    ) -> Option<TypeConstraint> {
        if name.ends_with("ToInt") {
            if matches!(ty, TypeConstraint::Integer { width: 32, .. }) {
                Some(ty.clone())
            } else {
                None
            }
        } else {
            Some(TypeConstraint::Float {
                width: 32,
                evidence: operand.evidence.clone(),
            })
        }
    }

    /// C# `Call`。
    fn call(
        name: &str,
        argument: SemanticExpression,
        ty: Option<TypeConstraint>,
        original: &Arc<SemanticExpression>,
        methods: Option<&(dyn IMethodDeclarationLookup + Send + Sync)>,
    ) -> Arc<SemanticExpression> {
        let Some(ty) = ty else {
            return original.clone();
        };
        if let Some(methods) = methods
            && !methods.declares_method(
                &mathf_type(),
                name,
                true,
                &[Some(TypeConstraint::Float {
                    width: 32,
                    evidence: argument.evidence.clone(),
                })],
            )
        {
            return Self::math_call(name, argument, ty, original);
        }
        Self::mathf_call(name, argument, ty, original)
    }

    /// <summary>
    /// Mathf 没有这个方法：写取整指令本身的语义。源式子已经是 <c>(T)Math.X((double)f)</c> 的照原样留着；
    /// 单精度取整指令（frintm / fcvtms…）写成 <c>(float)Math.Floor((double)f)</c> / <c>(int)Math.Floor((double)f)</c>。
    /// </summary>
    fn math_call(
        name: &str,
        argument: SemanticExpression,
        ty: TypeConstraint,
        original: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if matches!(original.kind, SemanticExpressionKind::Unary { .. }) {
            return original.clone();
        }
        let operation = name.replace("ToInt", "");
        let operation = if operation == "Ceil" {
            "Ceiling".to_string()
        } else {
            operation
        };
        let wide = TypeConstraint::Float {
            width: 64,
            evidence: argument.evidence.clone(),
        };
        let widened = SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("float_convert"),
                operand: Arc::new(argument),
            },
            wide.clone(),
            wide_evidence(&wide),
        );
        let call = SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(
                    TypeKey::new("mscorlib.dll", "System", "Math"),
                    operation.clone(),
                )),
                display_name: Arc::from(operation.as_str()),
                receiver: None,
                arguments: Arc::from(vec![widened]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![wide.clone()]),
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
            wide,
            original.evidence.clone(),
        );
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator: Arc::from("float_convert"),
                operand: Arc::new(call),
            },
            ty,
            original.evidence.clone(),
        ))
    }

    /// C# `MathfCall`。
    fn mathf_call(
        name: &str,
        argument: SemanticExpression,
        ty: TypeConstraint,
        original: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Some(MethodKey::new(mathf_type(), name)),
                display_name: Arc::from(name),
                receiver: None,
                arguments: Arc::from(vec![argument.clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![TypeConstraint::Float {
                    width: 32,
                    evidence: argument.evidence.clone(),
                }]),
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
            original.evidence.clone(),
        ))
    }
}

fn wide_evidence(ty: &TypeConstraint) -> EvidenceSet {
    match ty {
        TypeConstraint::Float { evidence, .. } => evidence.clone(),
        _ => unreachable!("wide is always Float"),
    }
}
