//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Select.cs`.

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, TypeConstraint,
};

use super::access_path_facts::{AccessPathFacts, same_type};
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;

impl AccessPathFolding {
    /// `load(c ? &a : &b)`：clang 用 csel 在两个地址之间选、再读一次。
    /// 两臂都是托管槽时读哪个都没有副作用，等价于 `c ? a : b`。
    pub(crate) fn try_select_load(
        expression: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let load_access_width = *access_width;

        // 2 参偏移选择：`load.unknown(base, cond ? off1 : off2)` → `cond ? load(base, off1) : load(base, off2)`。
        if arguments.len() == 2 {
            let mut disp = Arc::new(arguments[1].clone());
            let mut moved_disp = false;
            if let SemanticExpressionKind::Local { id, .. } = &disp.kind
                && let Some(use_site) = evaluator.use_site
                && let Some(disp_reached) = evaluator.facts().reaching().try_resolve(*id, use_site)
                && matches!(&disp_reached.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
            {
                disp = disp_reached;
                moved_disp = true;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name: dname,
                arguments: dargs,
                ..
            } = &disp.kind
                && (dname.as_ref() == "ssa.select" || dname.as_ref() == "cselect")
                && dargs.len() == 3
                && let Some(first_off) = AccessPathFacts::try_integer(&dargs[1])
                && let Some(second_off) = AccessPathFacts::try_integer(&dargs[2])
                && (!moved_disp || Self::is_pure_operand(&Arc::new(dargs[0].clone())))
            {
                let prev_bytes = resolver.access_bytes;
                let prev_exact = resolver.exact_width;
                resolver.access_bytes = load_access_width;
                resolver.exact_width = load_access_width > 0;
                let base = Arc::new(arguments[0].clone());
                let first = evaluator
                    .evaluate_with_displacement(&base, first_off)
                    .0
                    .and_then(|addr| resolver.resolve(&addr, &expression.ty, &expression.evidence));
                let second = evaluator
                    .evaluate_with_displacement(&base, second_off)
                    .0
                    .and_then(|addr| resolver.resolve(&addr, &expression.ty, &expression.evidence));
                resolver.access_bytes = prev_bytes;
                resolver.exact_width = prev_exact;
                if let (Some(first), Some(second)) = (first, second)
                    && Self::same_slot_type(&first.ty, &second.ty)
                {
                    return Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("ssa.select"),
                            arguments: Arc::from(vec![
                                dargs[0].clone(),
                                (*first).clone(),
                                (*second).clone(),
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: first.ty.clone(),
                        evidence: expression.evidence.clone(),
                    }));
                }
                return None;
            }
        }

        let mut extra_offset: i64 = 0;
        if arguments.len() == 2 {
            match AccessPathFacts::try_integer(&arguments[1]) {
                Some(v) => extra_offset = v,
                None => return None,
            }
        }
        let mut address = Arc::new(arguments[0].clone());
        let mut moved = false;
        if let SemanticExpressionKind::Local { id, .. } = &address.kind
            && let Some(use_site) = evaluator.use_site
            && let Some(reached) = evaluator.facts().reaching().try_resolve(*id, use_site)
            && matches!(&reached.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
        {
            address = reached;
            moved = true;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: sname,
            arguments: sargs,
            ..
        } = &address.kind
        else {
            return None;
        };
        if !(sname.as_ref() == "ssa.select" || sname.as_ref() == "cselect") || sargs.len() != 3 {
            return None;
        }
        let condition = Arc::new(sargs[0].clone());
        let when_true = Arc::new(sargs[1].clone());
        let when_false = Arc::new(sargs[2].clone());
        if moved
            && !(Self::is_pure_operand(&condition)
                && Self::is_address_arm(&when_true)
                && Self::is_address_arm(&when_false))
        {
            return None;
        }
        let (first_arm, first_by_address) =
            Self::resolve_arm(&when_true, extra_offset, expression, evaluator, resolver);
        let (second_arm, second_by_address) =
            Self::resolve_arm(&when_false, extra_offset, expression, evaluator, resolver);
        let (Some(first_arm), Some(second_arm)) = (first_arm, second_arm) else {
            return None;
        };
        if !(first_by_address || second_by_address)
            || !Self::same_slot_type(&first_arm.ty, &second_arm.ty)
        {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![
                    (*condition).clone(),
                    (*first_arm).clone(),
                    (*second_arm).clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: first_arm.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    fn resolve_arm(
        arm: &Arc<SemanticExpression>,
        extra_offset: i64,
        load: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> (Option<Arc<SemanticExpression>>, bool) {
        let load_width = match &load.kind {
            SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
            _ => 0,
        };
        if let Some(address) = evaluator.evaluate_with_displacement(arm, extra_offset).0 {
            let prev_bytes = resolver.access_bytes;
            let prev_exact = resolver.exact_width;
            resolver.access_bytes = load_width;
            resolver.exact_width = load_width > 0;
            let resolved = resolver.resolve(&address, &load.ty, &load.evidence);
            resolver.access_bytes = prev_bytes;
            resolver.exact_width = prev_exact;
            if let Some(lvalue) = resolved {
                return (Some(lvalue), true);
            }
        }
        if extra_offset == 0
            && matches!(
                arm.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
        {
            return (Some(arm.clone()), false);
        }
        (None, false)
    }

    pub(crate) fn same_slot_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedReference { ty: a, .. },
                TypeConstraint::ManagedReference { ty: b, .. },
            ) => same_type(a.as_ref(), b.as_ref()),
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    is_character: ac,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    is_character: bc,
                    ..
                },
            ) => aw == bw && asg == bsg && ac == bc,
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => {
                same_type(Some(a), Some(b))
            }
            (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => {
                a == b
            }
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => same_type(Some(a), Some(b)),
            (TypeConstraint::Unknown { .. }, TypeConstraint::Unknown { .. }) => true,
            _ => false,
        }
    }

    /// 只由常量、局部 / 形参和纯运算组成（没有访存、调用）。
    pub(crate) fn is_pure_operand(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|item| {
                matches!(
                    item.kind,
                    SemanticExpressionKind::Constant { .. }
                        | SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::Unary { .. }
                        | SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                )
            })
    }

    /// 臂是地址：纯算术，或本身就是值类型内嵌存储地址的字段链。
    pub(crate) fn is_address_arm(arm: &Arc<SemanticExpression>) -> bool {
        match &arm.kind {
            SemanticExpressionKind::Field {
                is_static: true, ..
            } if matches!(arm.ty, TypeConstraint::ManagedValue { .. }) => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(arm.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::is_address_arm(receiver)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) =>
            {
                arguments
                    .iter()
                    .all(|a| Self::is_pure_operand(&Arc::new(a.clone())))
            }
            _ => Self::is_pure_operand(arm),
        }
    }
}
