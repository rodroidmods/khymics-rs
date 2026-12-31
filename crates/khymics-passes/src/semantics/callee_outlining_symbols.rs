//! Port of `Khymics.Decompiler/Semantics/CalleeOutlining.Symbols.cs`.

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, ManagedArrayType, SemanticExpression,
    SemanticExpressionKind, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::callee_outlining_facts::ICalleeOutliningFacts;
use super::semantic_substitution::SemanticSubstitution;

/// 反内联比对用的符号值。
#[derive(Clone, Debug)]
pub enum OutlineSym {
    /// 区域外定义的值：调用方形参、区域前定义的局部。
    Atom {
        key: Arc<str>,
        origin: Arc<SemanticExpression>,
    },
    Const {
        value: ConstValue,
        origin: Arc<SemanticExpression>,
    },
    /// 模板侧模式变量：-1 是 this，其余是形参下标。
    Param(i32),
    /// 纯运算；key 含运算符与按需的操作数类型。
    Op {
        key: Arc<str>,
        args: Arc<[OutlineSym]>,
        origin: Arc<SemanticExpression>,
    },
    Load {
        loc: OutlineLoc,
        time: i32,
        origin: Arc<SemanticExpression>,
    },
    /// 第 `effect` 条副作用（调用 / 分配）的结果。
    Result {
        effect: i32,
        origin: Arc<SemanticExpression>,
    },
    /// 纯读取器调用。
    Pure {
        method: Arc<str>,
        receiver: Option<Box<OutlineSym>>,
        args: Arc<[OutlineSym]>,
        footprint: Arc<[Arc<str>]>,
        time: i32,
        origin: Arc<SemanticExpression>,
    },
    /// 值类型值上的字段（不是内存读）。
    Project {
        value: Box<OutlineSym>,
        field: Arc<str>,
        origin: Arc<SemanticExpression>,
    },
    /// 数组长度：创建后不变。
    Length {
        array: Box<OutlineSym>,
        origin: Arc<SemanticExpression>,
    },
}

/// 内存位置。
#[derive(Clone, Debug)]
pub enum OutlineLoc {
    Field {
        field: Arc<str>,
        root: Box<OutlineSym>,
    },
    StaticField(Arc<str>),
    Element {
        array: Box<OutlineSym>,
        indices: Arc<[OutlineSym]>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlineEffectKind {
    Store,
    Call,
    Allocate,
    Throw,
}

/// 有序副作用。
#[derive(Clone, Debug)]
pub struct OutlineEffect {
    pub kind: OutlineEffectKind,
    pub loc: Option<OutlineLoc>,
    pub value: Option<OutlineSym>,
    pub method: Option<Arc<str>>,
    pub dispatch: CallDispatch,
    pub receiver: Option<OutlineSym>,
    pub args: Arc<[OutlineSym]>,
    pub origin: Option<Arc<SemanticExpression>>,
    pub synthetic: bool,
    pub fresh_root: Option<Box<OutlineSym>>,
}

/// 区域里出现不支持的形状：整次比对放弃（不猜）。
#[derive(Clone, Debug)]
pub struct OutlineUnsupportedException {
    pub reason: Arc<str>,
}

impl OutlineUnsupportedException {
    fn new(reason: impl Into<Arc<str>>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

/// 成员身份：优先用元数据定义下标；查不到时退成“定义名 + 成员名”。
pub struct OutlineIdentities {
    pub facts: Option<Arc<dyn ICalleeOutliningFacts>>,
    fields: RefCell<IndexMap<FieldKey, Arc<str>>>,
    methods: RefCell<IndexMap<MethodKey, Arc<str>>>,
    virtuals: RefCell<IndexMap<MethodKey, Option<Arc<str>>>>,
    pure: RefCell<IndexMap<usize, Option<Arc<[Arc<str>]>>>>,
}

impl OutlineIdentities {
    pub fn new(facts: Option<Arc<dyn ICalleeOutliningFacts>>) -> Self {
        Self {
            facts,
            fields: RefCell::new(IndexMap::new()),
            methods: RefCell::new(IndexMap::new()),
            virtuals: RefCell::new(IndexMap::new()),
            pure: RefCell::new(IndexMap::new()),
        }
    }

    pub fn field(&self, key: &FieldKey) -> Arc<str> {
        if let Some(cached) = self.fields.borrow().get(key) {
            return cached.clone();
        }
        let identity: Arc<str> = match self
            .facts
            .as_deref()
            .and_then(|facts| facts.resolve_field(key))
        {
            Some(resolved) => Arc::from(resolved.identity().as_str()),
            None => Arc::from(
                format!(
                    "f?:{}::{}",
                    Self::definition_name(&key.declaring_type),
                    key.name
                )
                .as_str(),
            ),
        };
        self.fields
            .borrow_mut()
            .insert(key.clone(), identity.clone());
        identity
    }

    /// 同一条机器指令按所在的折叠趟写成 `Mathf.Max` 或 `MathF.Max`：是一个运算。
    pub fn is_math_library(ty: &TypeKey) -> bool {
        matches!(
            ty.full_name().as_str(),
            "System.Math" | "System.MathF" | "UnityEngine.Mathf"
        )
    }

    /// `arity`：实参个数；查不到元数据时拿来区分同名重载（-1 表示不知道）。
    pub fn method(&self, key: Option<&MethodKey>, display_name: &str, arity: i32) -> Arc<str> {
        let suffix = if arity < 0 {
            String::new()
        } else {
            format!("/{}", arity)
        };
        let Some(method) = key else {
            return Arc::from(format!("m?:{}{}", display_name, suffix).as_str());
        };
        let identity = {
            let mut methods = self.methods.borrow_mut();
            methods
                .entry(method.clone())
                .or_insert_with(|| {
                    if Self::is_math_library(&method.declaring_type) {
                        Arc::from(format!("m?:math::{}`0", method.name).as_str())
                    } else if let Some(resolved) = self
                        .facts
                        .as_deref()
                        .and_then(|facts| facts.resolve_method(method))
                    {
                        Arc::from(resolved.identity().as_str())
                    } else {
                        Arc::from(
                            format!(
                                "m?:{}::{}'{}",
                                Self::definition_name(&method.declaring_type),
                                method.name,
                                method.generic_arity
                            )
                            .replace('\'', "`")
                            .as_str(),
                        )
                    }
                })
                .clone()
        };
        if identity.starts_with("m?:") {
            Arc::from(format!("{}{}", identity, suffix).as_str())
        } else {
            identity
        }
    }

    /// 虚 / 接口分发的身份：同槽同名；没有槽信息时退回方法身份。
    pub fn virtual_method(
        &self,
        key: Option<&MethodKey>,
        display_name: &str,
        arity: i32,
    ) -> Arc<str> {
        if let Some(method) = key {
            let identity = {
                let mut virtuals = self.virtuals.borrow_mut();
                virtuals
                    .entry(method.clone())
                    .or_insert_with(|| {
                        self.facts
                            .as_deref()
                            .and_then(|facts| facts.resolve_method(method))
                            .and_then(|member| member.virtual_identity())
                            .map(|identity| Arc::from(identity.as_str()))
                    })
                    .clone()
            };
            if let Some(identity) = identity {
                return identity;
            }
        }
        self.method(key, display_name, arity)
    }

    pub fn pure_footprint(&self, call: &SemanticExpression) -> Option<Arc<[Arc<str>]>> {
        let cache_key = Arc::as_ptr(&Arc::new(call.clone())) as usize;
        let _ = cache_key;
        // C# caches by call reference identity; key on the expression address of the shared node.
        let reference_key = call as *const SemanticExpression as usize;
        if let Some(cached) = self.pure.borrow().get(&reference_key) {
            return cached.clone();
        }
        let result = match &call.kind {
            SemanticExpressionKind::Call {
                structure_return: None,
                dispatch: CallDispatch::Direct,
                ..
            } => self
                .facts
                .as_deref()
                .and_then(|facts| facts.pure_reads(call))
                .map(|reads| {
                    Arc::from(
                        reads
                            .iter()
                            .map(|member| Arc::from(member.identity().as_str()))
                            .collect::<Vec<_>>(),
                    ) as Arc<[Arc<str>]>
                }),
            _ => None,
        };
        self.pure.borrow_mut().insert(reference_key, result.clone());
        result
    }

    fn definition_name(ty: &TypeKey) -> String {
        ty.definition().full_name()
    }
}

/// 一侧（模板或调用方）沿一条路径的符号执行状态。分叉时整体复制。
#[derive(Clone, Debug, Default)]
pub struct OutlineState {
    pub locals: IndexMap<i32, OutlineSym>,
    pub effects: Vec<OutlineEffect>,
    /// 每次解引用：根值 + 当时已有的副作用条数（NRE 发生在哪条副作用之前）。
    pub derefs: Vec<(OutlineSym, i32)>,
}

impl OutlineState {
    pub fn clone_state(&self) -> Self {
        self.clone()
    }
}

/// 语句级符号求值。模板侧形参是模式变量，调用方侧形参与区域外局部是原子。
pub struct OutlineEvaluator {
    pub identities: Arc<OutlineIdentities>,
    pub is_template: bool,
    conditional: RefCell<bool>,
    lambdas: RefCell<IndexMap<usize, i32>>,
}

/// 条件选择 `c ? a : b`（`ssa.select`）的运算键。
pub const SELECT_KEY: &str = "select";

impl OutlineEvaluator {
    pub fn new(identities: Arc<OutlineIdentities>, is_template: bool) -> Self {
        Self {
            identities,
            is_template,
            conditional: RefCell::new(false),
            lambdas: RefCell::new(IndexMap::new()),
        }
    }

    pub fn eval(
        &self,
        expression: &SemanticExpression,
        state: &mut OutlineState,
    ) -> Result<OutlineSym, OutlineUnsupportedException> {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => Ok(OutlineSym::Const {
                value: value.clone(),
                origin: Arc::new(expression.clone()),
            }),
            SemanticExpressionKind::Parameter { index, .. } => {
                if self.is_template {
                    Ok(OutlineSym::Param(*index))
                } else {
                    Ok(OutlineSym::Atom {
                        key: Arc::from(format!("p{}", index).as_str()),
                        origin: Arc::new(expression.clone()),
                    })
                }
            }
            SemanticExpressionKind::Local { id, .. } => {
                if let Some(bound) = state.locals.get(id) {
                    return Ok(bound.clone());
                }
                if self.is_template {
                    return Err(OutlineUnsupportedException::new(format!(
                        "模板局部 {} 在本路径上没有定义",
                        id
                    )));
                }
                Ok(OutlineSym::Atom {
                    key: Arc::from(format!("l{}", id).as_str()),
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::Binary { .. } => self.eval_binary(expression, state),
            SemanticExpressionKind::Unary { operator, operand } => {
                let operand_sym = self.eval(operand, state)?;
                Ok(OutlineSym::Op {
                    key: Arc::from(
                        format!(
                            "u{}|{}|{}",
                            operator,
                            Self::kind(&operand.ty, true),
                            Self::kind(&expression.ty, true)
                        )
                        .as_str(),
                    ),
                    args: Arc::from(vec![operand_sym]),
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::Field { .. } => self.eval_field(expression, state),
            SemanticExpressionKind::ArrayElement { .. } => {
                let indices_exprs = expression.array_element_indices();
                let SemanticExpressionKind::ArrayElement { array, .. } = &expression.kind else {
                    unreachable!()
                };
                let array_sym = self.eval(array, state)?;
                let mut index_syms: Vec<OutlineSym> = Vec::new();
                for index_expr in &indices_exprs {
                    index_syms.push(self.eval(index_expr, state)?);
                }
                self.deref(&array_sym, state);
                Ok(OutlineSym::Load {
                    loc: OutlineLoc::Element {
                        array: Box::new(array_sym),
                        indices: Arc::from(index_syms),
                    },
                    time: state.effects.len() as i32,
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::Call { .. } => self.eval_call(expression, state),
            // ssa.select 与 cselect 按纯运算比。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if SemanticSubstitution::is_select(name) && arguments.len() == 3 => {
                let condition = self.eval(&arguments[0], state)?;
                let when_true = self.eval(&arguments[1], state)?;
                let when_false = self.eval(&arguments[2], state)?;
                Ok(OutlineSym::Op {
                    key: Arc::from(SELECT_KEY),
                    args: Arc::from(vec![condition, when_true, when_false]),
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::Lambda { .. } if !self.is_template => {
                // 调用方区域里新建的委托：一个不透明的值。
                let pointer_key = expression as *const SemanticExpression as usize;
                let mut lambdas = self.lambdas.borrow_mut();
                let next = lambdas.len() as i32;
                let number = *lambdas.entry(pointer_key).or_insert(next);
                Ok(OutlineSym::Atom {
                    key: Arc::from(format!("λ{}", number).as_str()),
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) => {
                // 值类型的 new 是一个值（字段逐个拼起来），按纯运算比。
                let mut argument_syms: Vec<OutlineSym> = Vec::new();
                for argument in arguments.iter() {
                    argument_syms.push(self.eval(argument, state)?);
                }
                Ok(OutlineSym::Op {
                    key: Arc::from(
                        format!("new:{}", object_type.definition().full_name()).as_str(),
                    ),
                    args: Arc::from(argument_syms),
                    origin: Arc::new(expression.clone()),
                })
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => {
                let mut argument_syms: Vec<OutlineSym> = Vec::new();
                for argument in arguments.iter() {
                    argument_syms.push(self.eval(argument, state)?);
                }
                let effect = OutlineEffect {
                    kind: OutlineEffectKind::Allocate,
                    loc: None,
                    value: None,
                    method: Some(Arc::from(
                        format!("new:{}", object_type.definition().full_name()).as_str(),
                    )),
                    dispatch: CallDispatch::Direct,
                    receiver: None,
                    args: Arc::from(argument_syms),
                    origin: Some(Arc::new(expression.clone())),
                    synthetic: false,
                    fresh_root: None,
                };
                self.effect(state, effect, expression)
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                ..
            } if extra_lengths.is_empty() && elements.is_empty() => {
                let length_sym = self.eval(length, state)?;
                let effect = OutlineEffect {
                    kind: OutlineEffectKind::Allocate,
                    loc: None,
                    value: None,
                    method: Some(Arc::from(
                        format!("newarr:{}", element_type.definition().full_name()).as_str(),
                    )),
                    dispatch: CallDispatch::Direct,
                    receiver: None,
                    args: Arc::from(vec![length_sym]),
                    origin: Some(Arc::new(expression.clone())),
                    synthetic: false,
                    fresh_root: None,
                };
                self.effect(state, effect, expression)
            }
            _ => Err(OutlineUnsupportedException::new(format!(
                "表达式 {}",
                expression_kind_name(&expression.kind)
            ))),
        }
    }

    /// 执行一条非终结语句；终结语句由比对器处理。
    pub fn execute(
        &self,
        statement: &SemanticStatement,
        state: &mut OutlineState,
        assigned: Option<&mut indexmap::IndexSet<i32>>,
    ) -> Result<(), OutlineUnsupportedException> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let evaluated = self.eval(value, state)?;
                    state.locals.insert(*id, evaluated);
                    if let Some(assigned) = assigned {
                        assigned.insert(*id);
                    }
                    Ok(())
                }
                SemanticExpressionKind::Field { .. } => {
                    self.execute_field_store(target, value, state)
                }
                SemanticExpressionKind::ArrayElement { .. } => {
                    let indices_exprs = target.array_element_indices();
                    let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind else {
                        unreachable!()
                    };
                    let array_sym = self.eval(array, state)?;
                    let mut index_syms: Vec<OutlineSym> = Vec::new();
                    for index_expr in &indices_exprs {
                        index_syms.push(self.eval(index_expr, state)?);
                    }
                    let stored = self.eval(value, state)?;
                    self.deref(&array_sym, state);
                    state.effects.push(OutlineEffect {
                        kind: OutlineEffectKind::Store,
                        loc: Some(OutlineLoc::Element {
                            array: Box::new(array_sym),
                            indices: Arc::from(index_syms),
                        }),
                        value: Some(stored),
                        method: None,
                        dispatch: CallDispatch::Direct,
                        receiver: None,
                        args: Arc::from(Vec::<OutlineSym>::new()),
                        origin: None,
                        synthetic: false,
                        fresh_root: None,
                    });
                    Ok(())
                }
                _ => Err(OutlineUnsupportedException::new(format!(
                    "语句 {}",
                    statement_kind_name(&statement.kind)
                ))),
            },
            SemanticStatementKind::Expression { value } => {
                self.eval(value, state)?;
                Ok(())
            }
            _ => Err(OutlineUnsupportedException::new(format!(
                "语句 {}",
                statement_kind_name(&statement.kind)
            ))),
        }
    }

    fn execute_field_store(
        &self,
        field: &SemanticExpression,
        value: &SemanticExpression,
        state: &mut OutlineState,
    ) -> Result<(), OutlineUnsupportedException> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &field.kind
        else {
            return Err(OutlineUnsupportedException::new("值类型字段写"));
        };
        let mut identity: Arc<str> = self.identities.field(key);
        if *is_static {
            let stored = self.eval(value, state)?;
            state.effects.push(OutlineEffect {
                kind: OutlineEffectKind::Store,
                loc: Some(OutlineLoc::StaticField(identity)),
                value: Some(stored),
                method: None,
                dispatch: CallDispatch::Direct,
                receiver: None,
                args: Arc::from(Vec::<OutlineSym>::new()),
                origin: None,
                synthetic: false,
                fresh_root: None,
            });
            return Ok(());
        }
        let Some(receiver) = receiver.as_deref() else {
            return Err(OutlineUnsupportedException::new("值类型字段写"));
        };
        // 对象上值类型字段的分量写按「对象 + 字段路径」记。
        let mut owner: &SemanticExpression = receiver;
        let mut owned_owner: Option<Arc<SemanticExpression>> = None;
        while Self::is_value_receiver(owner)
            && let SemanticExpressionKind::Field {
                key: inner_key,
                receiver: Some(inner),
                is_static: false,
            } = &owner.kind
        {
            identity =
                Arc::from(format!("{}→{}", self.identities.field(inner_key), identity).as_str());
            owned_owner = Some(inner.clone());
            owner = inner.as_ref();
        }
        let _ = owned_owner;
        if Self::is_value_receiver(owner) {
            return Err(OutlineUnsupportedException::new("值类型字段写"));
        }
        let root = self.eval(owner, state)?;
        let written = self.eval(value, state)?;
        self.deref(&root, state);
        state.effects.push(OutlineEffect {
            kind: OutlineEffectKind::Store,
            loc: Some(OutlineLoc::Field {
                field: identity,
                root: Box::new(root),
            }),
            value: Some(written),
            method: None,
            dispatch: CallDispatch::Direct,
            receiver: None,
            args: Arc::from(Vec::<OutlineSym>::new()),
            origin: None,
            synthetic: false,
            fresh_root: None,
        });
        Ok(())
    }

    fn eval_binary(
        &self,
        expression: &SemanticExpression,
        state: &mut OutlineState,
    ) -> Result<OutlineSym, OutlineUnsupportedException> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            unreachable!()
        };
        let left_sym = self.eval(left, state)?;
        let right_sym = if matches!(operator.as_ref(), "&&" | "||" | "??") {
            // 短路右侧不一定求值：其中不得有副作用，解引用也不能算作必然发生。
            let effects = state.effects.len();
            let derefs = state.derefs.len();
            let saved = *self.conditional.borrow();
            *self.conditional.borrow_mut() = true;
            let evaluated = self.eval(right, state);
            *self.conditional.borrow_mut() = saved;
            let evaluated = evaluated?;
            if state.effects.len() != effects {
                return Err(OutlineUnsupportedException::new("短路右侧有副作用"));
            }
            state.derefs.truncate(derefs);
            evaluated
        } else {
            self.eval(right, state)?
        };
        Ok(OutlineSym::Op {
            key: Arc::from(Self::operator_key(expression).as_str()),
            args: Arc::from(vec![left_sym, right_sym]),
            origin: Arc::new(expression.clone()),
        })
    }

    fn eval_field(
        &self,
        expression: &SemanticExpression,
        state: &mut OutlineState,
    ) -> Result<OutlineSym, OutlineUnsupportedException> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &expression.kind
        else {
            unreachable!()
        };
        let identity = self.identities.field(key);
        if *is_static {
            return Ok(OutlineSym::Load {
                loc: OutlineLoc::StaticField(identity),
                time: state.effects.len() as i32,
                origin: Arc::new(expression.clone()),
            });
        }
        let Some(receiver) = receiver.as_deref() else {
            return Err(OutlineUnsupportedException::new("实例字段没有接收者"));
        };
        let root = self.eval(receiver, state)?;
        if Self::is_array_length(expression) {
            self.deref(&root, state);
            return Ok(OutlineSym::Length {
                array: Box::new(root),
                origin: Arc::new(expression.clone()),
            });
        }
        if Self::is_value_receiver(receiver) {
            return Ok(OutlineSym::Project {
                value: Box::new(root),
                field: identity,
                origin: Arc::new(expression.clone()),
            });
        }
        self.deref(&root, state);
        Ok(OutlineSym::Load {
            loc: OutlineLoc::Field {
                field: identity,
                root: Box::new(root),
            },
            time: state.effects.len() as i32,
            origin: Arc::new(expression.clone()),
        })
    }

    /// 泛型方法的实例：`Write<byte>` 和 `Write<int>` 是两次不同的调用。
    fn instantiation(method: Option<&MethodKey>) -> String {
        let Some(method) = method.filter(|m| !m.generic_arguments.is_empty()) else {
            return String::new();
        };
        let parts: Vec<String> = method
            .generic_arguments
            .iter()
            .map(|argument| {
                if (argument.namespace.as_ref() == "System" && argument.name.as_ref() == "Object")
                    || argument.namespace.is_empty()
                {
                    "*".to_string()
                } else {
                    argument.full_name()
                }
            })
            .collect();
        format!("<{}>", parts.join(","))
    }

    fn eval_call(
        &self,
        expression: &SemanticExpression,
        state: &mut OutlineState,
    ) -> Result<OutlineSym, OutlineUnsupportedException> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            structure_return,
            inlined_accessor,
            inlined_field,
            ..
        } = &expression.kind
        else {
            unreachable!()
        };
        // getter 折叠在反内联之前跑过：按字段读求值，来源仍记这次调用。
        if *inlined_accessor == InlinedAccessorKind::Getter
            && let Some(read_field) = inlined_field
            && let Some(owner) = receiver.as_deref()
        {
            let synthetic = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: read_field.clone(),
                    receiver: Some(Arc::new(owner.clone())),
                    is_static: false,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            };
            return Ok(match self.eval_field(&synthetic, state)? {
                OutlineSym::Load { loc, time, .. } => OutlineSym::Load {
                    loc,
                    time,
                    origin: Arc::new(expression.clone()),
                },
                OutlineSym::Project { value, field, .. } => OutlineSym::Project {
                    value,
                    field,
                    origin: Arc::new(expression.clone()),
                },
                other => other,
            });
        }

        if structure_return.is_some() {
            return Err(OutlineUnsupportedException::new("sret 调用"));
        }
        if !matches!(
            dispatch,
            CallDispatch::Direct
                | CallDispatch::Virtual
                | CallDispatch::Interface
                | CallDispatch::Base
                | CallDispatch::Delegate
        ) {
            return Err(OutlineUnsupportedException::new(format!(
                "调用分发 {:?}",
                dispatch
            )));
        }

        let receiver_sym = match receiver.as_deref() {
            Some(target) => Some(self.eval(target, state)?),
            None => None,
        };
        let mut argument_syms: Vec<OutlineSym> = Vec::new();
        for argument in arguments.iter() {
            argument_syms.push(self.eval(argument, state)?);
        }
        let method_identity =
            (if matches!(dispatch, CallDispatch::Virtual | CallDispatch::Interface) {
                self.identities.virtual_method(
                    method.as_ref(),
                    display_name,
                    arguments.len() as i32,
                )
            } else {
                self.identities
                    .method(method.as_ref(), display_name, arguments.len() as i32)
            })
            .to_string()
                + &Self::instantiation(method.as_ref());
        let method_key: Arc<str> = Arc::from(method_identity.as_str());

        if let (Some(receiver_sym_value), Some(target)) = (&receiver_sym, receiver.as_deref())
            && !Self::is_value_receiver(target)
        {
            self.deref(receiver_sym_value, state);
        }

        // 数学库的运算是算值，不是副作用。
        if let Some(math_method) = method
            && OutlineIdentities::is_math_library(&math_method.declaring_type)
        {
            return Ok(OutlineSym::Op {
                key: method_key,
                args: Arc::from(argument_syms),
                origin: Arc::new(expression.clone()),
            });
        }

        if let Some(footprint) = self.identities.pure_footprint(expression) {
            return Ok(OutlineSym::Pure {
                method: method_key,
                receiver: receiver_sym.map(Box::new),
                args: Arc::from(argument_syms),
                footprint,
                time: state.effects.len() as i32,
                origin: Arc::new(expression.clone()),
            });
        }

        let effect = OutlineEffect {
            kind: OutlineEffectKind::Call,
            loc: None,
            value: None,
            method: Some(method_key),
            dispatch: *dispatch,
            receiver: receiver_sym,
            args: Arc::from(argument_syms),
            origin: Some(Arc::new(expression.clone())),
            synthetic: false,
            fresh_root: None,
        };
        self.effect(state, effect, expression)
    }

    fn effect(
        &self,
        state: &mut OutlineState,
        effect: OutlineEffect,
        origin: &SemanticExpression,
    ) -> Result<OutlineSym, OutlineUnsupportedException> {
        if *self.conditional.borrow() {
            return Err(OutlineUnsupportedException::new("条件求值里的副作用"));
        }
        state.effects.push(effect);
        Ok(OutlineSym::Result {
            effect: state.effects.len() as i32 - 1,
            origin: Arc::new(origin.clone()),
        })
    }

    fn deref(&self, root: &OutlineSym, state: &mut OutlineState) {
        if !*self.conditional.borrow() {
            state
                .derefs
                .push((root.clone(), state.effects.len() as i32));
        }
    }

    /// 接收者是值（值类型局部、按值形参、值类型字段）：字段读是取分量，不是读堆。
    pub fn is_value_receiver(receiver: &SemanticExpression) -> bool {
        matches!(
            receiver.ty,
            TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
        ) && !matches!(
            &receiver.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        )
    }

    /// 语义层合成的数组长度：数组类型上的 `Length`。
    pub fn is_array_length(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, .. } = &expression.kind else {
            return false;
        };
        key.name.as_ref() == "Length"
            && ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1
    }

    pub fn operator_key(expression: &SemanticExpression) -> String {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return String::new();
        };
        if matches!(operator.as_ref(), "==" | "!=") {
            // 判等只看位：一侧还没定型时按另一侧算。
            let left_kind = Self::equality_kind(&left.ty);
            let right_kind = Self::equality_kind(&right.ty);
            let left_effective = if left_kind == "?" {
                &right_kind
            } else {
                &left_kind
            };
            let right_effective = if right_kind == "?" {
                &left_kind
            } else {
                &right_kind
            };
            return format!("b{}|{}|{}", operator, left_effective, right_effective);
        }
        let signed = matches!(
            operator.as_ref(),
            "<" | "<=" | ">" | ">=" | "/" | "%" | ">>"
        );
        format!(
            "b{}|{}|{}",
            operator,
            Self::kind(&left.ty, signed),
            Self::kind(&right.ty, signed)
        )
    }

    /// 判等只看位，与有无符号无关；64 位另算。
    fn equality_kind(ty: &TypeConstraint) -> String {
        match ty {
            TypeConstraint::Integer { width, .. } if *width <= 32 => "i32".to_string(),
            TypeConstraint::Enum { underlying, .. } if matches!(underlying.as_ref(), TypeConstraint::Integer { width, .. } if *width <= 32) => {
                "i32".to_string()
            }
            _ => Self::kind(ty, true),
        }
    }

    /// 运算需要区分的操作数种类。
    pub fn kind(ty: &TypeConstraint, precise: bool) -> String {
        match ty {
            TypeConstraint::Integer {
                width, signedness, ..
            } => {
                if precise {
                    format!("i{}{}", width, signedness_word(*signedness))
                } else {
                    "i".to_string()
                }
            }
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer {
                    width, signedness, ..
                } if precise => {
                    format!("i{}{}", width, signedness_word(*signedness))
                }
                _ => "i".to_string(),
            },
            TypeConstraint::Float { width, .. } => format!("f{}", width),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                "r".to_string()
            }
            TypeConstraint::ManagedByRef { .. } => "br".to_string(),
            TypeConstraint::ManagedValue { .. } => "v".to_string(),
            _ => "?".to_string(),
        }
    }
}

fn expression_kind_name(kind: &SemanticExpressionKind) -> &'static str {
    match kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}

fn statement_kind_name(kind: &SemanticStatementKind) -> &'static str {
    match kind {
        SemanticStatementKind::MemoryFence { .. } => "MemoryFence",
        SemanticStatementKind::Assign { .. } => "Assign",
        SemanticStatementKind::Expression { .. } => "Expression",
        SemanticStatementKind::Return { .. } => "Return",
        SemanticStatementKind::Throw { .. } => "Throw",
        SemanticStatementKind::StoreIntrinsic { .. } => "StoreIntrinsic",
        SemanticStatementKind::Branch { .. } => "Branch",
        SemanticStatementKind::ConditionalBranch { .. } => "ConditionalBranch",
        SemanticStatementKind::IndirectBranch { .. } => "IndirectBranch",
    }
}

fn signedness_word(signedness: Signedness) -> &'static str {
    // C# appends the enum name (`Signed`/`Unsigned`/`Unknown`).
    match signedness {
        Signedness::Signed => "Signed",
        Signedness::Unsigned => "Unsigned",
        Signedness::Unknown => "Unknown",
    }
}

/// 常量比较：整数按数值、浮点按位、null 与整数 0 同值（C# `OutlineConstants.Key`）。
pub struct OutlineConstants;

impl OutlineConstants {
    pub fn key(value: &ConstValue) -> String {
        match value {
            ConstValue::Null => "i:0".to_string(),
            ConstValue::Bool(flag) => format!("i:{}", if *flag { 1 } else { 0 }),
            ConstValue::Char(character) => format!("i:{}", *character as i32),
            ConstValue::I8(v) => format!("i:{}", *v as i64),
            ConstValue::U8(v) => format!("i:{}", *v as i64),
            ConstValue::I16(v) => format!("i:{}", *v as i64),
            ConstValue::U16(v) => format!("i:{}", *v as i64),
            ConstValue::I32(v) => format!("i:{}", *v as i64),
            ConstValue::U32(v) => format!("i:{}", *v as i64),
            ConstValue::I64(v) => format!("i:{}", v),
            ConstValue::U64(v) => format!("i:{}", v),
            ConstValue::F32(single) => format!("d:{}", (*single as f64).to_bits() as i64),
            ConstValue::F64(number) => format!("d:{}", number.to_bits() as i64),
            ConstValue::Str(text) => format!("s:{}", text),
            ConstValue::Type(ty) => format!("o:System.Type:{}", ty.full_name()),
            ConstValue::Undef => "o:undef:".to_string(),
            ConstValue::Other(other) => format!("o::{}", other),
        }
    }
}
