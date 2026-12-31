//! Port of `Khymics.Decompiler/Semantics/Il2CppClassFacts.cs`.

use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind};

use super::object_header_load::try_i64;

const MAXIMUM_DEPTH: usize = 16;

/// il2cpp 类元数据上的事实，只按地址算术认，不按某一种指令序列认。继承槽 `klass->typeHierarchy[T->typeHierarchyDepth - 1]`
/// clang 有两种写法：`add x, table, depth, lsl #3; ldur y, [x, #-8]` 和 `sub d, depth, #1; ldr y, [table, d, lsl #3]`，
/// 地址都是 `table + 8 * depth - 8`。
pub struct Il2CppClassFacts;

impl Il2CppClassFacts {
    /// 这次读是继承槽：`table_read` 读出继承表，`depth_read` 读出被测类的深度。
    /// 返回 `(table_read, depth_read)`；C# `out` 参数折成元组。
    pub fn try_hierarchy_slot(
        entry: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let peeled = Self::peel(entry, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &peeled.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut atoms: Vec<(Arc<SemanticExpression>, i64)> = Vec::new();
        let mut constant: i64 = 0;
        if !collect(&arguments[0], 1, definitions, &mut atoms, &mut constant, 0) {
            return None;
        }
        if arguments.len() == 2
            && !collect(&arguments[1], 1, definitions, &mut atoms, &mut constant, 0)
        {
            return None;
        }
        if constant != -8 || atoms.len() != 2 {
            return None;
        }
        let table = atoms.iter().position(|(_, scale)| *scale == 1)?;
        let depth = atoms.iter().position(|(_, scale)| *scale == 8)?;
        Some((atoms[table].0.clone(), atoms[depth].0.clone()))
    }

    /// 穿过单赋值局部和宽度/符号转换（`ldr w9, [T, #depth]` 读出的 32 位深度被扩成 64 位算地址，或无符号比较 `cmp; b.lo` 降层成的 `cast`）。
    pub fn peel(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..MAXIMUM_DEPTH {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(defined) = definitions.get(id) else {
                        break;
                    };
                    current = defined.clone();
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend"
                            | "zero_extend"
                            | "truncate"
                            | "copy"
                            | "int_convert"
                            | "uint_convert"
                            | "cast"
                    ) =>
                {
                    current = operand.clone();
                }
                _ => break,
            }
        }
        current
    }
}

fn collect(
    expression: &SemanticExpression,
    scale: i64,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    atoms: &mut Vec<(Arc<SemanticExpression>, i64)>,
    constant: &mut i64,
    depth: usize,
) -> bool {
    if depth > MAXIMUM_DEPTH {
        return false;
    }
    // Argument-list elements are bare `SemanticExpression`s (not `Arc`s);
    // wrap once so `peel` (which works on `Arc<...>`) can run.
    let wrapped = Arc::new(expression.clone());
    let current = Il2CppClassFacts::peel(&wrapped, definitions);
    if let Some(value) = try_i64(&current) {
        *constant += scale * value;
        return true;
    }
    match &current.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            collect(left, scale, definitions, atoms, constant, depth + 1)
                && collect(right, scale, definitions, atoms, constant, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-" => {
            collect(left, scale, definitions, atoms, constant, depth + 1)
                && collect(right, -scale, definitions, atoms, constant, depth + 1)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => {
            let shifted = Il2CppClassFacts::peel(right, definitions);
            match try_i64(&shifted) {
                Some(shift) if (0..32).contains(&shift) => collect(
                    left,
                    scale << shift,
                    definitions,
                    atoms,
                    constant,
                    depth + 1,
                ),
                _ => {
                    atoms.push((current, scale));
                    true
                }
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" => {
            let factored = Il2CppClassFacts::peel(right, definitions);
            match try_i64(&factored) {
                Some(factor) => collect(
                    left,
                    scale * factor,
                    definitions,
                    atoms,
                    constant,
                    depth + 1,
                ),
                None => {
                    atoms.push((current, scale));
                    true
                }
            }
        }
        _ => {
            atoms.push((current, scale));
            true
        }
    }
}
