//! Port of `Khymics.Decompiler/Semantics/StorageRegions.cs`.
//!
//! 一次访存可能落在哪一片存储上。两次访存所在的片区不相交，就不可能碰到同一处内存。
//! 判据只有三条，都出自运行时与调用约定本身：
//! - 地址的线性形（`AddressForm`）里带着入口 `sp`：指着本方法的帧；
//! - 对象引用指着堆上对象的头，指不进任何栈帧；
//! - 形参里的指针是进本方法之前算好的，那时本方法的帧还没开出来，指不进这一帧。
//!
//! NOTE(port): core 的 `RuntimeIntrinsic` 没有 C# 的 `Operation` 字段，
//! `OfRead` 的已绑定运行时操作分支取不到操作、永不命中。缓存（`_forms`/`_locals`/`_written`）
//! 在 C# 是普通字段，Rust 用 `RefCell` 承担（方法签名仍是 `&self`）。

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::address_form::{AddressForm, DefinitionMap};
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::evaluation_effects::EvaluationEffects;
use super::semantic_constants::SemanticConstants;

/// 一次访存可能落在哪一片存储上。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct StorageRegion(pub u32);

impl StorageRegion {
    pub const NONE: StorageRegion = StorageRegion(0);
    /// 本方法自己的栈帧：入口 `sp` 线性派生出来的地址到得了的那一段（含 alloca 开出来的块）。
    pub const FRAME: StorageRegion = StorageRegion(1);
    /// 帧以外的一切：托管堆上的对象与数组、静态区、元数据、原生内存、调用者的帧。
    pub const OUTSIDE: StorageRegion = StorageRegion(2);
    /// 说不清，两边都可能。
    pub const ANY: StorageRegion = StorageRegion(3);

    pub fn is_none(&self) -> bool {
        self.0 == 0
    }

    pub fn union(self, other: StorageRegion) -> StorageRegion {
        StorageRegion(self.0 | other.0)
    }
}

impl std::ops::BitOr for StorageRegion {
    type Output = StorageRegion;

    fn bitor(self, rhs: StorageRegion) -> StorageRegion {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for StorageRegion {
    fn bitor_assign(&mut self, rhs: StorageRegion) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for StorageRegion {
    type Output = StorageRegion;

    fn bitand(self, rhs: StorageRegion) -> StorageRegion {
        StorageRegion(self.0 & rhs.0)
    }
}

/// 别名判断里最粗、也最硬的一层：按地址的来历把访存分到片区。
pub struct StorageRegions {
    definitions: DefinitionMap,
    frame_base: Option<Arc<dyn Fn(i32) -> bool>>,
    unknown_pointers: StorageRegion,
    forms: RefCell<IndexMap<i32, AddressForm>>,
    locals: RefCell<IndexMap<i32, Pointer>>,
    // C# 按语句引用等价键；Rust 用语句指针地址作键。
    written: RefCell<IndexMap<usize, StorageRegion>>,
}

impl StorageRegions {
    /// `definitions`：单赋值局部的定义（`SemanticDefinitions.collect`）。
    /// `frame_base`：调用方另外认得的帧基址局部。
    /// `unknown_pointers`：来历不明的指针指着哪一片，默认 `Any`。
    pub fn new(
        definitions: DefinitionMap,
        frame_base: Option<Arc<dyn Fn(i32) -> bool>>,
        unknown_pointers: StorageRegion,
    ) -> Self {
        Self {
            definitions,
            frame_base,
            unknown_pointers,
            forms: RefCell::new(IndexMap::new()),
            locals: RefCell::new(IndexMap::new()),
            written: RefCell::new(IndexMap::new()),
        }
    }

    pub fn may_overlap(left: StorageRegion, right: StorageRegion) -> bool {
        (left & right) != StorageRegion::NONE
    }

    /// 这个地址指着哪一片。
    pub fn of_address(&self, address: &Arc<SemanticExpression>) -> StorageRegion {
        let region = self.operand(address).region;
        // 没有哪一项可能是指针：绝对地址（全局区、元数据）。
        if region == StorageRegion::NONE {
            StorageRegion::OUTSIDE
        } else {
            region
        }
    }

    /// 一个读内存的结点读的是哪一片；只说这个结点本身，子表达式另算。
    /// 调用、分配这些说不出地址的结点算 `Any`。
    pub fn of_read(&self, node: &SemanticExpression) -> StorageRegion {
        match &node.kind {
            SemanticExpressionKind::Field { .. } => self.of_field(node, 0),
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(accessed),
                receiver: Some(receiver),
                ..
            } => {
                let synthetic = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: accessed.clone(),
                        receiver: Some(receiver.clone()),
                        is_static: false,
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                };
                self.of_field(&synthetic, 0)
            }
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                ..
            } => StorageRegion::OUTSIDE,
            SemanticExpressionKind::ArrayElement { array, .. } => self.of_address(array),
            SemanticExpressionKind::Dereference { pointer } => self.of_address(pointer),
            SemanticExpressionKind::Parameter { .. }
                if ByRefParameterAccessFolding::is_by_ref(node) =>
            {
                StorageRegion::OUTSIDE
            }
            SemanticExpressionKind::Local { .. }
                if matches!(node.ty, TypeConstraint::ManagedByRef { .. }) =>
            {
                StorageRegion::ANY
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") || name.starts_with("truncateload.") => {
                self.of_operands(arguments, 0)
            }
            _ => StorageRegion::ANY,
        }
    }

    /// 这条语句可能写到哪一片（不写内存为 `None`）。
    /// 语句里带着调用 / 分配（被调方写哪里不知道）算 `Any`。
    pub fn written(&self, statement: &SemanticStatement) -> StorageRegion {
        let key = statement as *const SemanticStatement as usize;
        if let Some(known) = self.written.borrow().get(&key) {
            return *known;
        }

        let region = if SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| EvaluationEffects::writes_memory(node))
        {
            StorageRegion::ANY
        } else {
            match &statement.kind {
                SemanticStatementKind::MemoryFence { .. } => StorageRegion::ANY,
                SemanticStatementKind::StoreIntrinsic { .. } => self.of_store(statement),
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Parameter { .. })
                        && ByRefParameterAccessFolding::is_by_ref(target) =>
                {
                    StorageRegion::OUTSIDE
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(target.ty, TypeConstraint::ManagedByRef { .. }) =>
                {
                    StorageRegion::ANY
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(
                        target.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    ) =>
                {
                    StorageRegion::NONE
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. }) =>
                {
                    self.of_field(target, 0)
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }) =>
                {
                    let SemanticExpressionKind::ArrayElement { array, .. } = &target.kind else {
                        unreachable!()
                    };
                    self.of_address(array)
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Dereference { .. }) =>
                {
                    let SemanticExpressionKind::Dereference { pointer } = &target.kind else {
                        unreachable!()
                    };
                    self.of_address(pointer)
                }
                SemanticStatementKind::Assign { .. } => StorageRegion::ANY,
                _ => StorageRegion::NONE,
            }
        };
        self.written.borrow_mut().insert(key, region);
        region
    }

    /// 字段所在的那处存储。静态字段在静态区；实例字段跟着接收者。
    fn of_field(&self, field: &SemanticExpression, depth: i32) -> StorageRegion {
        let SemanticExpressionKind::Field {
            receiver,
            is_static,
            ..
        } = &field.kind
        else {
            return StorageRegion::ANY;
        };
        if *is_static {
            return StorageRegion::OUTSIDE;
        }

        if depth > 16 {
            return StorageRegion::ANY;
        }

        // 没写接收者的字段（隐含的 this）：在对象里，或者在调用者那颗值里。
        let Some(receiver) = receiver else {
            return StorageRegion::OUTSIDE;
        };

        if !matches!(
            receiver.ty,
            TypeConstraint::ManagedValue { .. } | TypeConstraint::Float { .. }
        ) {
            return self.of_address(receiver);
        }

        match &receiver.kind {
            SemanticExpressionKind::Field { .. } => self.of_field(receiver, depth + 1),
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                inlined_field: Some(accessed),
                receiver: Some(inlined),
                ..
            } => {
                let synthetic = SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: accessed.clone(),
                        receiver: Some(inlined.clone()),
                        is_static: false,
                    },
                    ty: receiver.ty.clone(),
                    evidence: receiver.evidence.clone(),
                };
                self.of_field(&synthetic, depth + 1)
            }
            SemanticExpressionKind::ArrayElement { array, .. } => self.of_address(array),
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                self.of_value_root(receiver, 0)
            }
            // 临时值（调用结果、还没解成字段的整块读）：说不清。
            _ => StorageRegion::ANY,
        }
    }

    /// 值类型的局部 / 按值形参自己那颗值。它不是内存里谁都指得到的一处，不占片区。
    fn of_value_root(&self, root: &SemanticExpression, depth: i32) -> StorageRegion {
        match &root.kind {
            SemanticExpressionKind::Parameter { index, .. } if *index < 0 => StorageRegion::OUTSIDE,
            SemanticExpressionKind::Parameter { .. }
                if ByRefParameterAccessFolding::is_by_ref(root) =>
            {
                StorageRegion::OUTSIDE
            }
            SemanticExpressionKind::Local { .. }
                if matches!(root.ty, TypeConstraint::ManagedByRef { .. }) =>
            {
                StorageRegion::ANY
            }
            SemanticExpressionKind::Local { id, .. } if depth < 16 => {
                match self.definitions.get(id) {
                    Some(source)
                        if matches!(
                            source.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) =>
                    {
                        self.of_value_root(source, depth + 1)
                    }
                    _ => StorageRegion::NONE,
                }
            }
            _ => StorageRegion::NONE,
        }
    }

    fn of_store(&self, statement: &SemanticStatement) -> StorageRegion {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return StorageRegion::ANY;
        };
        if arguments.len() < 2 {
            return StorageRegion::ANY;
        }

        // 值在前，地址（基址，后面可能跟位移或下标）在后。值的个数没记下来时按约定：
        // 基址是最后一个，末位是常量位移就是它前面那个。
        let start = match statement.known_address_start() {
            Some(known) => known as usize,
            None => {
                if arguments.len() >= 3
                    && (SemanticConstants::try_int64(arguments.last().expect("non-empty"))
                        .is_some()
                        || Self::may_hold_address(&arguments[arguments.len() - 2]))
                {
                    arguments.len() - 2
                } else {
                    arguments.len() - 1
                }
            }
        };
        self.of_operands(arguments, start)
    }

    /// 这个实参装得下一个地址：不是常量，也不是一颗值类型的值、浮点、枚举、不足 64 位的整数。
    fn may_hold_address(operand: &SemanticExpression) -> bool {
        !matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(
                operand.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
            && !matches!(
                operand.ty,
                TypeConstraint::Integer { width, .. } if width > 0 && width < 64
            )
    }

    fn of_operands(&self, operands: &[SemanticExpression], start: usize) -> StorageRegion {
        let mut merged = Pointer::none();
        for operand in operands.iter().skip(start) {
            merged = Pointer::merge(merged, self.operand(&Arc::new(operand.clone())));
        }

        // 没有哪一项可能是指针：绝对地址（全局区、元数据）。
        if merged.region == StorageRegion::NONE {
            StorageRegion::OUTSIDE
        } else {
            merged.region
        }
    }

    /// 地址算式里的一个操作数可能把地址带到哪一片；常数、下标这些不是指针的项为 `None`。
    fn operand(&self, operand: &Arc<SemanticExpression>) -> Pointer {
        if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
            if let Some(known) = self.locals.borrow().get(id) {
                return *known;
            }
            let known = self.classify(operand);
            self.locals.borrow_mut().insert(*id, known);
            return known;
        }

        self.classify(operand)
    }

    fn classify(&self, operand: &Arc<SemanticExpression>) -> Pointer {
        let form = {
            let mut forms = self.forms.borrow_mut();
            AddressForm::of_with_memo(operand, &self.definitions, &mut forms)
        };
        if let Some(scale) = form.terms.get(AddressForm::FRAME_ATOM) {
            return Pointer {
                region: if *scale == 1 {
                    StorageRegion::FRAME
                } else {
                    StorageRegion::ANY
                },
                guessed: false,
            };
        }

        let mut merged = Pointer::none();
        for key in form.terms.keys() {
            if let Some(atom) = form.atoms.get(key) {
                merged = Pointer::merge(merged, self.pointee(atom, 0));
            }
        }

        merged
    }

    /// 这颗不再往下拆的值要是个指针，指着哪一片。
    fn pointee(&self, atom: &Arc<SemanticExpression>, depth: i32) -> Pointer {
        if matches!(atom.kind, SemanticExpressionKind::Constant { .. }) {
            return Pointer::none();
        }

        match &atom.ty {
            // 对象引用指着堆上对象的头。类型定了就按类型，排在调用方的帧基址推断前面。
            TypeConstraint::ManagedReference { .. } => {
                return Pointer {
                    region: StorageRegion::OUTSIDE,
                    guessed: false,
                };
            }
            // 装不下一个地址的值：下标、比例这些算术项。
            TypeConstraint::Float { .. } | TypeConstraint::Enum { .. } => {
                return Pointer::none();
            }
            TypeConstraint::Integer { width, .. } if *width > 0 && *width < 64 => {
                return Pointer::none();
            }
            _ => {}
        }

        if let SemanticExpressionKind::Local { id, .. } = &atom.kind
            && self
                .frame_base
                .as_ref()
                .is_some_and(|frame_base| frame_base(*id))
        {
            return Pointer {
                region: StorageRegion::FRAME,
                guessed: false,
            };
        }

        if matches!(atom.kind, SemanticExpressionKind::StackAlloc { .. }) {
            return Pointer {
                region: StorageRegion::FRAME,
                guessed: false,
            };
        }

        if let SemanticExpressionKind::AddressOf { target } = &atom.kind {
            let region = match &target.kind {
                SemanticExpressionKind::Local { .. }
                    if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) =>
                {
                    StorageRegion::ANY
                }
                SemanticExpressionKind::Local { .. } => StorageRegion::FRAME,
                SemanticExpressionKind::Parameter { index, .. }
                    if *index < 0 || ByRefParameterAccessFolding::is_by_ref(target) =>
                {
                    StorageRegion::OUTSIDE
                }
                SemanticExpressionKind::Parameter { .. } => StorageRegion::FRAME,
                SemanticExpressionKind::Field { .. } => {
                    let field_region = self.of_field(target, 0);
                    if field_region != StorageRegion::NONE {
                        field_region
                    } else {
                        StorageRegion::FRAME
                    }
                }
                SemanticExpressionKind::ArrayElement { array, .. } => self.of_address(array),
                SemanticExpressionKind::Dereference { pointer } => self.of_address(pointer),
                _ => StorageRegion::ANY,
            };
            return Pointer {
                region,
                guessed: false,
            };
        }

        match &atom.kind {
            // 形参里的地址都是调用者那边的。
            SemanticExpressionKind::Parameter { .. } => Pointer {
                region: StorageRegion::OUTSIDE,
                guessed: !matches!(
                    atom.ty,
                    TypeConstraint::ManagedByRef { .. } | TypeConstraint::NativePointer { .. }
                ),
            },
            // 拷贝链（x19 = this）跟到源头。
            SemanticExpressionKind::Local { id, .. } if depth < 16 => {
                match self.definitions.get(id) {
                    Some(source)
                        if matches!(
                            source.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) =>
                    {
                        let source = source.clone();
                        self.pointee(&source, depth + 1)
                    }
                    _ => Pointer {
                        region: self.unknown_pointers,
                        guessed: true,
                    },
                }
            }
            _ => Pointer {
                region: self.unknown_pointers,
                guessed: true,
            },
        }
    }
}

/// 地址算式里一项的判定。一个地址只有一项是指针，其余是位移：有来历确凿的指针项时，
/// 那些只是「装得下一个地址、说不清是不是」的项就是位移，不再按来历不明的指针算。
#[derive(Clone, Copy, Debug)]
struct Pointer {
    region: StorageRegion,
    guessed: bool,
}

impl Pointer {
    fn none() -> Self {
        Self {
            region: StorageRegion::NONE,
            guessed: false,
        }
    }

    fn merge(left: Pointer, right: Pointer) -> Pointer {
        if left.region == StorageRegion::NONE {
            return right;
        }

        if right.region == StorageRegion::NONE {
            return left;
        }

        if left.guessed != right.guessed {
            return if left.guessed { right } else { left };
        }

        Pointer {
            region: left.region | right.region,
            guessed: left.guessed,
        }
    }
}
