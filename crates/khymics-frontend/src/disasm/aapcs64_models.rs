//! Port of `Khymics.Decompiler/Disassembly/Aapcs64Models.cs`.

/// `enum Aapcs64TypeKind` — order matters, `Aggregate` last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Aapcs64TypeKind {
    Void,
    Integer,
    Pointer,
    Float16,
    Float32,
    Float64,
    Vector64,
    Vector128,
    Aggregate,
}

/// `sealed record Aapcs64Type`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64Type {
    pub kind: Aapcs64TypeKind,
    pub size: i32,
    pub alignment: i32,
    pub homogeneous_element_kind: Option<Aapcs64TypeKind>,
    pub homogeneous_element_count: i32,
}

impl Aapcs64Type {
    pub fn new(kind: Aapcs64TypeKind, size: i32, alignment: i32) -> Self {
        Self {
            kind,
            size,
            alignment,
            homogeneous_element_kind: None,
            homogeneous_element_count: 0,
        }
    }

    pub fn with_homogeneous(
        kind: Aapcs64TypeKind,
        size: i32,
        alignment: i32,
        element_kind: Aapcs64TypeKind,
        element_count: i32,
    ) -> Self {
        Self {
            kind,
            size,
            alignment,
            homogeneous_element_kind: Some(element_kind),
            homogeneous_element_count: element_count,
        }
    }

    /// C# `IsHomogeneousFloatingAggregate`.
    pub fn is_homogeneous_floating_aggregate(&self) -> bool {
        self.kind == Aapcs64TypeKind::Aggregate
            && matches!(
                self.homogeneous_element_kind,
                Some(
                    Aapcs64TypeKind::Float16 | Aapcs64TypeKind::Float32 | Aapcs64TypeKind::Float64
                )
            )
            && (1..=4).contains(&self.homogeneous_element_count)
    }

    /// C# `IsHomogeneousShortVectorAggregate`.
    pub fn is_homogeneous_short_vector_aggregate(&self) -> bool {
        self.kind == Aapcs64TypeKind::Aggregate
            && matches!(
                self.homogeneous_element_kind,
                Some(Aapcs64TypeKind::Vector64 | Aapcs64TypeKind::Vector128)
            )
            && (1..=4).contains(&self.homogeneous_element_count)
    }

    /// C# `IsHomogeneousAggregate`.
    pub fn is_homogeneous_aggregate(&self) -> bool {
        self.is_homogeneous_floating_aggregate() || self.is_homogeneous_short_vector_aggregate()
    }

    pub fn void() -> Self {
        Self::new(Aapcs64TypeKind::Void, 0, 1)
    }

    pub fn int32() -> Self {
        Self::new(Aapcs64TypeKind::Integer, 4, 4)
    }

    pub fn int64() -> Self {
        Self::new(Aapcs64TypeKind::Integer, 8, 8)
    }

    pub fn pointer() -> Self {
        Self::new(Aapcs64TypeKind::Pointer, 8, 8)
    }

    pub fn float16() -> Self {
        Self::new(Aapcs64TypeKind::Float16, 2, 2)
    }

    pub fn float32() -> Self {
        Self::new(Aapcs64TypeKind::Float32, 4, 4)
    }

    pub fn float64() -> Self {
        Self::new(Aapcs64TypeKind::Float64, 8, 8)
    }

    pub fn vector64() -> Self {
        Self::new(Aapcs64TypeKind::Vector64, 8, 8)
    }

    pub fn vector128() -> Self {
        Self::new(Aapcs64TypeKind::Vector128, 16, 16)
    }

    /// C# `Aggregate(int size, int alignment = 8)`.
    pub fn aggregate(size: i32, alignment: i32) -> Self {
        Self::new(Aapcs64TypeKind::Aggregate, size, alignment)
    }

    /// C# `Hfa(Aapcs64TypeKind elementKind, int count)`.
    pub fn hfa(element_kind: Aapcs64TypeKind, count: i32) -> Self {
        if !matches!(
            element_kind,
            Aapcs64TypeKind::Float16 | Aapcs64TypeKind::Float32 | Aapcs64TypeKind::Float64
        ) {
            panic!("HFA 元素必须是 float16、float32 或 float64。");
        }
        if !(1..=4).contains(&count) {
            panic!("HFA 元素数必须为 1 到 4。");
        }

        let element_size = match element_kind {
            Aapcs64TypeKind::Float16 => 2,
            Aapcs64TypeKind::Float32 => 4,
            _ => 8,
        };
        Self::with_homogeneous(
            Aapcs64TypeKind::Aggregate,
            element_size * count,
            element_size,
            element_kind,
            count,
        )
    }

    /// C# `Hva(Aapcs64TypeKind elementKind, int count)`.
    pub fn hva(element_kind: Aapcs64TypeKind, count: i32) -> Self {
        if !matches!(
            element_kind,
            Aapcs64TypeKind::Vector64 | Aapcs64TypeKind::Vector128
        ) {
            panic!("HVA 元素必须是 vector64 或 vector128。");
        }
        if !(1..=4).contains(&count) {
            panic!("HVA 元素数必须为 1 到 4。");
        }

        let element_size = if element_kind == Aapcs64TypeKind::Vector64 {
            8
        } else {
            16
        };
        Self::with_homogeneous(
            Aapcs64TypeKind::Aggregate,
            element_size * count,
            element_size,
            element_kind,
            count,
        )
    }
}

/// `enum Aapcs64HiddenArgumentKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aapcs64HiddenArgumentKind {
    None,
    This,
    RuntimeMethod,
    StructureReturn,
    /// Fully-shared generic return `void* il2cppRetVal`, inserted before `MethodInfo*`.
    SharedGenericReturn,
}

/// `sealed record Aapcs64Parameter`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64Parameter {
    pub name: String,
    pub type_: Aapcs64Type,
    pub hidden_kind: Aapcs64HiddenArgumentKind,
}

impl Aapcs64Parameter {
    pub fn new(name: impl Into<String>, type_: Aapcs64Type) -> Self {
        Self {
            name: name.into(),
            type_,
            hidden_kind: Aapcs64HiddenArgumentKind::None,
        }
    }

    pub fn with_hidden(
        name: impl Into<String>,
        type_: Aapcs64Type,
        hidden_kind: Aapcs64HiddenArgumentKind,
    ) -> Self {
        Self {
            name: name.into(),
            type_,
            hidden_kind,
        }
    }
}

/// `sealed record Aapcs64MethodSignature`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64MethodSignature {
    pub return_type: Aapcs64Type,
    pub parameters: Vec<Aapcs64Parameter>,
    pub has_this: bool,
    pub has_runtime_method: bool,
    pub has_shared_generic_return: bool,
}

impl Aapcs64MethodSignature {
    pub fn new(return_type: Aapcs64Type, parameters: Vec<Aapcs64Parameter>) -> Self {
        Self {
            return_type,
            parameters,
            has_this: false,
            has_runtime_method: false,
            has_shared_generic_return: false,
        }
    }

    pub fn full(
        return_type: Aapcs64Type,
        parameters: Vec<Aapcs64Parameter>,
        has_this: bool,
        has_runtime_method: bool,
        has_shared_generic_return: bool,
    ) -> Self {
        Self {
            return_type,
            parameters,
            has_this,
            has_runtime_method,
            has_shared_generic_return,
        }
    }
}

/// `enum Aapcs64LocationKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aapcs64LocationKind {
    Void,
    GeneralRegisters,
    VectorRegisters,
    Stack,
    IndirectGeneralRegister,
    IndirectStack,
    IndirectResult,
}

/// `sealed record Aapcs64Location`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64Location {
    pub kind: Aapcs64LocationKind,
    pub registers: Vec<String>,
    pub stack_offset: Option<i32>,
    pub size: i32,
    pub alignment: i32,
}

impl Aapcs64Location {
    pub fn new(
        kind: Aapcs64LocationKind,
        registers: Vec<String>,
        stack_offset: Option<i32>,
        size: i32,
        alignment: i32,
    ) -> Self {
        Self {
            kind,
            registers,
            stack_offset,
            size,
            alignment,
        }
    }

    /// C# `IsIndirect`.
    pub fn is_indirect(&self) -> bool {
        matches!(
            self.kind,
            Aapcs64LocationKind::IndirectGeneralRegister
                | Aapcs64LocationKind::IndirectStack
                | Aapcs64LocationKind::IndirectResult
        )
    }

    pub fn void() -> Self {
        Self::new(Aapcs64LocationKind::Void, Vec::new(), None, 0, 1)
    }
}

/// `sealed record Aapcs64ParameterLayout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64ParameterLayout {
    pub parameter: Aapcs64Parameter,
    pub location: Aapcs64Location,
}

impl Aapcs64ParameterLayout {
    pub fn new(parameter: Aapcs64Parameter, location: Aapcs64Location) -> Self {
        Self {
            parameter,
            location,
        }
    }
}

/// `sealed record Aapcs64CallLayout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aapcs64CallLayout {
    pub return_location: Aapcs64Location,
    pub parameters: Vec<Aapcs64ParameterLayout>,
    pub structure_return: Option<Aapcs64ParameterLayout>,
    pub stack_argument_size: i32,
}

impl Aapcs64CallLayout {
    pub fn new(
        return_location: Aapcs64Location,
        parameters: Vec<Aapcs64ParameterLayout>,
        structure_return: Option<Aapcs64ParameterLayout>,
        stack_argument_size: i32,
    ) -> Self {
        Self {
            return_location,
            parameters,
            structure_return,
            stack_argument_size,
        }
    }
}
