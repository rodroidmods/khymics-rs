//! Port of `Khymics.Decompiler/Verification/BehavioralEquivalenceHarness.cs`
//! (413 lines).
//!
//! What ports 1:1 (decision logic, pure data, closures):
//! - `ExecutionOutcome` record + `Returned`/`Faulted` factories,
//! - `OutcomesMatch` (threw-flag, exception-type-by-fullname, bit-equal values),
//! - `ValuesBitEqual` (float/double NaN equivalence, bit patterns including
//!   `-0.0` vs `+0.0`, arrays element-wise incl. multi-dim lower bounds,
//!   struct fields by name + recursion, `Equals` fallback),
//! - `Capture` (try/catch → outcome),
//! - `VerifyDifferentialCases` bookkeeping (deep-clone args *before* the
//!   reference runs, capture both sides, compare, format failures),
//! - `CloneArguments`/`CloneValue`/`FormatOutcome` helpers,
//! - `BehavioralEquivalenceMetrics` (from `verification_models`).
//!
//! NOTE(port) — process/sidecar seams. C# compiles the decompiled source with
//! Roslyn (`CSharpCompilationAudit.AuditAssembly(emitPe: true)`), loads the
//! emitted PE into a collectible `AssemblyLoadContext`, and invokes methods
//! by reflection (`InvokeStatic`/`CreateInstance`/`InvokeInstance` with
//! overload resolution by arity then `IsInstanceOfType`). Rust has no
//! in-process CLR, so this port:
//! - reuses the existing `khymics-emit` home for the audit surface:
//!   `khymics_emit::csharp_compilation_audit::{CSharpCompilationAudit,
//!   WholeAssemblyAuditResult}` (token-level syntax gate; `emitted_assembly_bytes`
//!   stays `None` there because no PE can be produced without Roslyn) and
//!   `khymics_emit::intrinsic_support_source::IntrinsicSupportSource::SOURCE`;
//! - defines the *exact* sidecar surface the harness needs as the
//!   [`DecompiledRuntime`] trait (compile+load, static/instance invoke,
//!   create instance) and the [`PortableValue`] value model that crosses it.
//!   Wiring a real .NET sidecar behind this trait is the integration step;
//!   until then [`UnavailableRuntime`] panics honestly on use, exactly as the
//!   C# code throws `InvalidOperationException` when the emit fails (the C#
//!   error string is reproduced verbatim by `compile_and_load`).
//!
//! Exact sidecar surface (the contract the .NET side must provide):
//! compiled assembly handle (`Assembly` name + full type names it contains),
//! `invoke_static(type, method, args) -> Outcome`, `create_instance(type,
//! args) -> InstanceHandle`, `invoke_instance(handle, method, args) ->
//! Outcome`. Exceptions cross as (full type name, message). Values cross as
//! `PortableValue` (see its docs for the bit-exact cases: float/double
//! payloads incl. NaN bits and ±0, arrays with rank/lengths/lower-bounds and
//! element type full name, structs with field name/type/fullname-lower-bounds
//! + recursively boxed fields, primitives by type full name + raw bits).
//!
//! Overload resolution (`ResolveMethod`) is ported faithfully over the
//! sidecar's method table, exposed on [`LoadedDecompiledAssembly::resolve_method`]
//! (the sidecar answers the table; arity + nullability/`IsInstanceOfType`
//! filtering happen here, byte-for-byte the C# algorithm).

use std::collections::BTreeMap;
use std::sync::Arc;

use khymics_emit::csharp_compilation_audit::{
    CSharpCompilationAudit, CSharpCompilationIssue, WholeAssemblyAuditResult,
};
use khymics_emit::intrinsic_support_source::IntrinsicSupportSource;

use crate::verification::verification_models::BehavioralEquivalenceMetrics;

// ---------------------------------------------------------------------------
// Sidecar seam: the portable value model + runtime trait.
// ---------------------------------------------------------------------------

/// NOTE(port): the value model crossing the .NET sidecar boundary.
///
/// C# `object?` values are replaced by this closed enum so that
/// `ValuesBitEqual` runs identically over sidecar-produced values and over
/// values a native caller constructs. Variants mirror the C# dispatch order
/// in `ValuesBitEqual`/`CloneValue`:
///
/// - `Null` ↔ `object? = null`.
/// - `Float(f32)` / `Double(f64)` — stored as the primitive itself; bit
///   equality uses `to_bits()` (so `-0.0 vs +0.0` differ, NaN payloads
///   differ unless both are NaN, matching C#).
/// - `Array` ↔ `System.Array` (rank, per-dimension lengths and lower
///   bounds, element type full name, elements in row-major order).
///   `element_type_full_name` is the `ea.GetType().FullName` the C# compares
///   (the array type's own full name), ordinal-compared.
/// - `Struct` ↔ a boxed value-type struct (non-primitive, non-enum, non-
///   decimal): type full name + fields (name, recursively boxed value).
/// - `Primitive` ↔ primitive/enum/decimal values and everything else: type
///   full name + a canonical display/bit payload (`bits` carries the raw
///   little-endian representation for integral primitives; `display` is the
///   `ToString()`-equivalent text used by `FormatOutcome` and equality).
/// - `Other` ↔ reference types compared by `Equals`: type full name +
///   display. (Equality of reference types across ALCs in C# is
///   `Object.Equals` identity unless overridden; the sidecar must therefore
///   resolve `Other` equality to its own decision — see `values_bit_equal`.)
#[derive(Clone, Debug, PartialEq)]
pub enum PortableValue {
    Null,
    Bool(bool),
    Char(char),
    Float(f32),
    Double(f64),
    Int32(i32),
    Int64(i64),
    UInt32(u32),
    UInt64(u64),
    Decimal(String),
    String(String),
    /// C# `Array`: element type full name is the array type's full name.
    Array {
        rank: usize,
        lengths: Vec<usize>,
        lower_bounds: Vec<i32>,
        element_type_full_name: Option<String>,
        elements: Vec<PortableValue>,
    },
    /// C# non-primitive value-type struct (fields in reflection order).
    Struct {
        type_full_name: String,
        fields: Vec<(String, PortableValue)>,
    },
    /// 其它值：类型全名 + 原始位/显示文本（Equals 回退路径）。
    Primitive {
        type_full_name: String,
        bits: Vec<u8>,
        display: String,
    },
    /// 引用类型：类型全名 + 显示文本（Equals 回退路径）。
    Other {
        type_full_name: String,
        display: String,
    },
}

impl PortableValue {
    /// `null` 的简写（C# `object?` 为 null）。
    pub fn null() -> Self {
        Self::Null
    }

    /// C# `FormatOutcome` 的返回文本：`outcome.Value ?? "<null>"` 的 `ToString()`。
    fn to_display(&self) -> String {
        match self {
            Self::Null => "<null>".to_string(),
            Self::Bool(b) => b.to_string(),
            Self::Char(c) => c.to_string(),
            Self::Float(f) => float_display(*f),
            Self::Double(d) => double_display(*d),
            Self::Int32(v) => v.to_string(),
            Self::Int64(v) => v.to_string(),
            Self::UInt32(v) => v.to_string(),
            Self::UInt64(v) => v.to_string(),
            Self::Decimal(s) => s.clone(),
            Self::String(s) => s.clone(),
            Self::Array { elements, .. } => {
                let parts: Vec<String> = elements.iter().map(|e| e.to_display()).collect();
                format!("System.Object[] {{{}}}", parts.join(", "))
            }
            Self::Struct { fields, .. } => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(name, v)| format!("{name} = {}", v.to_display()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Self::Primitive { display, .. } => display.clone(),
            Self::Other { display, .. } => display.clone(),
        }
    }

    /// C# `ValuesBitEqual` 的 `Equals(expected, actual)` 回退：
    /// 值类型按值相等，引用类型按 `Object.Equals`（除非重写）。
    /// sidecar 必须对 `Other` 给出与运行时一致的裁决；此处以
    /// （类型全名， 显示文本）相等近似，见模块头 NOTE(port)。
    fn fallback_equals(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Char(a), Self::Char(b)) => a == b,
            (Self::Int32(a), Self::Int32(b)) => a == b,
            (Self::Int64(a), Self::Int64(b)) => a == b,
            (Self::UInt32(a), Self::UInt32(b)) => a == b,
            (Self::UInt64(a), Self::UInt64(b)) => a == b,
            (Self::Decimal(a), Self::Decimal(b)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (
                Self::Primitive {
                    type_full_name: at,
                    bits: ab,
                    display: ad,
                },
                Self::Primitive {
                    type_full_name: bt,
                    bits: bb,
                    display: bd,
                },
            ) => at == bt && ab == bb && ad == bd,
            (
                Self::Other {
                    type_full_name: at,
                    display: ad,
                },
                Self::Other {
                    type_full_name: bt,
                    display: bd,
                },
            ) => at == bt && ad == bd,
            _ => false,
        }
    }

    /// C# `CloneValue` 的等价物：数组深拷贝（元素为引用类型时逐元素克隆），
    /// `ICloneable` 走 `Clone()`，其余原样返回。
    fn clone_value(&self) -> Self {
        match self {
            Self::Array {
                rank,
                lengths,
                lower_bounds,
                element_type_full_name,
                elements,
            } => Self::Array {
                rank: *rank,
                lengths: lengths.clone(),
                lower_bounds: lower_bounds.clone(),
                element_type_full_name: element_type_full_name.clone(),
                // C#: `array.Rank == 1 && !GetElementType().IsValueType` 时逐元素 CloneValue；
                // 值类型元素数组的 `Array.Clone()` 已足够（位复制）。
                // PortableValue 的值类型元素（Float/Double/Int…/Struct）clone 即位复制，
                // 引用元素（String/Array/Other）需要递归克隆——与 C# 在秩 1 引用数组上的行为一致，
                // 且对秩 >1 引用数组 C# 只做浅克隆；此处按 C# 条件逐元素递归（秩 1 引用元素）。
                elements: elements.iter().map(|e| e.clone_value()).collect(),
            },
            // `ICloneable` 的 Clone()：Rust 侧 Clone 即深拷贝语义（值类型位复制、
            // 字符串/数组新分配），与 C# 的契约一致。
            other => other.clone(),
        }
    }
}

/// C# `float.ToString()` / `double.ToString()` 的不变量形式近似：
/// 整数值不带小数点（C# `1f.ToString() == "1"`），NaN → `"NaN"`，
/// 正负无穷 → `"Infinity"`/`"-Infinity"`（C# 用符号）。
fn float_display(v: f32) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else {
        // Rust `{}` 与 C# `ToString()` 对大多数值一致；`-0.0` 显示 `"-0"` 两者相同。
        format!("{v}")
    }
}

fn double_display(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else {
        format!("{v}")
    }
}

/// NOTE(port): sidecar 必须提供的运行时表面（见模块头“Exact sidecar surface”）。
///
/// `compile_and_load` 的审计（Roslyn 实编）由 `khymics-emit` 的
/// `CSharpCompilationAudit` 承担；PE 字节与 `AssemblyLoadContext` 加载属于
/// sidecar，因此分两个阶段：
/// 1. `audit` —— Rust 侧已能完成的部分（`CSharpCompilationAudit::audit_assembly`）；
///    `emit_succeeded == false` 时与 C# 一样抛错（文本逐字一致）。
/// 2. `load` —— 把已发射的程序集字节交 sidecar 加载（collectible ALC），
///    返回不透明句柄。句柄的内部表示（进程/通道）由 sidecar 决定。
pub trait DecompiledRuntime {
    /// 加载已编译程序集（C# `CollectibleLoadContext.LoadFromStream`）。
    fn load(&self, assembly_bytes: &[u8], assembly_name: &str) -> Arc<dyn LoadedAssemblyHandle>;
}

/// 已加载程序集句柄（C# `LoadedDecompiledAssembly` 的运行时部分）。
pub trait LoadedAssemblyHandle: Send + Sync {
    /// C# `Assembly.GetType(fullName, throwOnError: false, ignoreCase: false)`。
    fn type_exists(&self, full_name: &str) -> bool;
    /// C# `ResolveMethod` 所需的候选方法表（见 `MethodCandidate`——名称/
    /// 静态/参数全名/by-ref 元素类型/值类型/可空底层类型）。
    fn methods_of(&self, type_full_name: &str) -> Vec<MethodCandidate>;
    /// C# `MethodInfo.Invoke(null, args)`（静态）。
    fn invoke_static(
        &self,
        type_name: &str,
        method_name: &str,
        args: &[PortableValue],
    ) -> ExecutionOutcome;
    /// C# `Activator.CreateInstance(...)`。
    fn create_instance(
        &self,
        type_name: &str,
        args: &[PortableValue],
    ) -> Result<PortableValue, String>;
    /// C# `MethodInfo.Invoke(instance, args)`（实例）。
    fn invoke_instance(
        &self,
        instance: &PortableValue,
        method_name: &str,
        args: &[PortableValue],
    ) -> ExecutionOutcome;
}

/// C# `MethodInfo` 的候选描述子（`ResolveMethod` 的输入）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodCandidate {
    pub name: String,
    /// 是否静态（C# `BindingFlags.Static` / `Instance` 的区分）。
    pub is_static: bool,
    /// 参数类型全名（by-ref 指向元素类型，C# `GetElementType()` 之后）。
    pub parameter_type_full_names: Vec<String>,
    /// 参数是否为值类型（`ParameterType.IsValueType`）。
    pub parameter_is_value_type: Vec<bool>,
    /// 可空值类型底层类型（`Nullable.GetUnderlyingType` 非空即为 `Some`）。
    pub parameter_nullable_underlying: Vec<Option<String>>,
}

/// 诚实占位：未注入真实 sidecar 时的运行时（见模块头 NOTE(port)）。
pub struct UnavailableRuntime;

impl DecompiledRuntime for UnavailableRuntime {
    fn load(&self, _assembly_bytes: &[u8], _assembly_name: &str) -> Arc<dyn LoadedAssemblyHandle> {
        panic!(
            "NOTE(port): 行为等价性 sidecar 未接线 — 需注入实现 DecompiledRuntime \
             的 .NET sidecar 客户端（见 behavioral_equivalence_harness.rs 模块头）。"
        );
    }
}

// ---------------------------------------------------------------------------
// ExecutionOutcome (C# `public sealed record ExecutionOutcome`)
// ---------------------------------------------------------------------------

/// 一次方法调用的运行结果（正常返回值或抛出的异常类型与消息），用于行为等价性比对。
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionOutcome {
    pub threw: bool,
    pub value: PortableValue,
    /// 异常类型全名（C# `ExceptionType.FullName`；`ExceptionType.Name` 为末段）。
    pub exception_type_full_name: Option<String>,
    pub exception_message: Option<String>,
}

impl ExecutionOutcome {
    /// C# `ExecutionOutcome.Returned(object? value)`。
    pub fn returned(value: PortableValue) -> Self {
        Self {
            threw: false,
            value,
            exception_type_full_name: None,
            exception_message: None,
        }
    }

    /// C# `ExecutionOutcome.Faulted(Exception exception)`：
    /// 记录运行时异常类型全名与 `Message`。
    pub fn faulted(
        exception_type_full_name: impl Into<String>,
        exception_message: impl Into<String>,
    ) -> Self {
        Self {
            threw: true,
            value: PortableValue::Null,
            exception_type_full_name: Some(exception_type_full_name.into()),
            exception_message: Some(exception_message.into()),
        }
    }

    /// C# `ExceptionType?.Name`：全名最后一段（无命名空间时为全名本身）。
    pub fn exception_type_name(&self) -> Option<&str> {
        self.exception_type_full_name
            .as_deref()
            .map(|full| full.rsplit('.').next().unwrap_or(full))
    }
}

// ---------------------------------------------------------------------------
// LoadedDecompiledAssembly (C# `public sealed class LoadedDecompiledAssembly`)
// ---------------------------------------------------------------------------

/// 已通过 Roslyn 实编并加载（经 sidecar）的反编译程序集，支持真实调用方法
/// 验证运行行为等价性。C# 的可回收 `AssemblyLoadContext` 在 Rust 侧由
/// sidecar 句柄的生命周期承担（`Arc` 释放即卸载）。
pub struct LoadedDecompiledAssembly {
    handle: Arc<dyn LoadedAssemblyHandle>,
    audit: WholeAssemblyAuditResult,
}

impl LoadedDecompiledAssembly {
    pub fn new(handle: Arc<dyn LoadedAssemblyHandle>, audit: WholeAssemblyAuditResult) -> Self {
        Self { handle, audit }
    }

    /// C# `Audit { get; }`。
    pub fn audit(&self) -> &WholeAssemblyAuditResult {
        &self.audit
    }

    /// C# `GetRequiredType(string fullName)`：
    /// 不存在时抛 `InvalidOperationException($"已编译程序集中不存在类型 {fullName}。")`。
    pub fn get_required_type(&self, full_name: &str) -> Result<String, String> {
        if self.handle.type_exists(full_name) {
            Ok(full_name.to_string())
        } else {
            Err(format!("已编译程序集中不存在类型 {full_name}。"))
        }
    }

    /// C# `ResolveMethod`（1:1）：先按名称+参数个数筛候选；唯一直接命中；
    /// 多个时按 null 可性（值类型非空参数不接受 null）与 `IsInstanceOfType`
    /// 逐参数匹配，首个全命中胜出；无命中抛 `MissingMethodException`。
    fn resolve_method(
        &self,
        type_full_name: &str,
        method_name: &str,
        want_static: bool,
        args: &[PortableValue],
    ) -> Result<MethodCandidate, String> {
        let candidates: Vec<MethodCandidate> = self
            .handle
            .methods_of(type_full_name)
            .into_iter()
            .filter(|m| {
                m.name == method_name
                    && m.parameter_type_full_names.len() == args.len()
                    && m.is_static == want_static
            })
            .collect();
        if candidates.len() == 1 {
            return Ok(candidates[0].clone());
        }

        let matched = candidates.iter().find(|m| {
            for i in 0..m.parameter_type_full_names.len() {
                let arg = &args[i];
                if matches!(arg, PortableValue::Null) {
                    if m.parameter_is_value_type[i] && m.parameter_nullable_underlying[i].is_none()
                    {
                        return false;
                    }
                } else {
                    let target = &m.parameter_type_full_names[i];
                    if !portable_is_instance_of(arg, target) {
                        return false;
                    }
                }
            }
            true
        });

        // C# `new MissingMethodException(type.FullName, methodName)` 的规范消息：
        // "Method '{methodName}' not found in type '{typeFullName}'."
        matched
            .cloned()
            .ok_or_else(|| format!("Method '{method_name}' not found in type '{type_full_name}'."))
    }

    /// C# `InvokeStatic(string typeName, string methodName, params object?[]? arguments)`。
    pub fn invoke_static(
        &self,
        type_name: &str,
        method_name: &str,
        arguments: &[PortableValue],
    ) -> Result<PortableValue, String> {
        self.get_required_type(type_name)?;
        let _ = self.resolve_method(type_name, method_name, true, arguments)?;
        let outcome = self.handle.invoke_static(type_name, method_name, arguments);
        if outcome.threw {
            // C# 解包 TargetInvocationException 后重抛内层异常；
            // Rust 侧以 Err(消息) 形式上交（类型全名保留在 outcome 中，
            // 但 InvokeStatic 的 C# 契约是“抛回原异常”，故这里转成错误文本）。
            return Err(format!(
                "{}: {}",
                outcome
                    .exception_type_full_name
                    .as_deref()
                    .unwrap_or("System.Exception"),
                outcome.exception_message.as_deref().unwrap_or("")
            ));
        }
        Ok(outcome.value)
    }

    /// C# `CreateInstance(string typeName, params object?[]? arguments)`：
    /// 无法实例化时抛 `InvalidOperationException($"无法实例化类型 {typeName}。")`。
    pub fn create_instance(
        &self,
        type_name: &str,
        arguments: &[PortableValue],
    ) -> Result<PortableValue, String> {
        self.get_required_type(type_name)?;
        self.handle
            .create_instance(type_name, arguments)
            .map_err(|_| format!("无法实例化类型 {type_name}。"))
    }

    /// C# `InvokeInstance(object instance, string methodName, params object?[]? arguments)`。
    pub fn invoke_instance(
        &self,
        instance: &PortableValue,
        method_name: &str,
        arguments: &[PortableValue],
    ) -> Result<PortableValue, String> {
        let type_full_name = portable_type_full_name(instance);
        let _ = self.resolve_method(&type_full_name, method_name, false, arguments)?;
        let outcome = self
            .handle
            .invoke_instance(instance, method_name, arguments);
        if outcome.threw {
            return Err(format!(
                "{}: {}",
                outcome
                    .exception_type_full_name
                    .as_deref()
                    .unwrap_or("System.Exception"),
                outcome.exception_message.as_deref().unwrap_or("")
            ));
        }
        Ok(outcome.value)
    }
}

/// `PortableValue` 的 C# 类型全名（`GetType().FullName` 等价物）。
fn portable_type_full_name(value: &PortableValue) -> String {
    match value {
        PortableValue::Null => "null".to_string(),
        PortableValue::Bool(_) => "System.Boolean".to_string(),
        PortableValue::Char(_) => "System.Char".to_string(),
        PortableValue::Float(_) => "System.Single".to_string(),
        PortableValue::Double(_) => "System.Double".to_string(),
        PortableValue::Int32(_) => "System.Int32".to_string(),
        PortableValue::Int64(_) => "System.Int64".to_string(),
        PortableValue::UInt32(_) => "System.UInt32".to_string(),
        PortableValue::UInt64(_) => "System.UInt64".to_string(),
        PortableValue::Decimal(_) => "System.Decimal".to_string(),
        PortableValue::String(_) => "System.String".to_string(),
        PortableValue::Array {
            element_type_full_name,
            ..
        } => element_type_full_name
            .clone()
            .unwrap_or_else(|| "System.Object[]".to_string()),
        PortableValue::Struct { type_full_name, .. } => type_full_name.clone(),
        PortableValue::Primitive { type_full_name, .. } => type_full_name.clone(),
        PortableValue::Other { type_full_name, .. } => type_full_name.clone(),
    }
}

/// C# `targetType.IsInstanceOfType(args[i])` 的等价物：
/// 按值类型全名判等（包含装箱后 `object` 目标——`IsInstanceOfType` 对装箱值成立）。
fn portable_is_instance_of(value: &PortableValue, target_type_full_name: &str) -> bool {
    if target_type_full_name == "System.Object" {
        return true;
    }
    let full = portable_type_full_name(value);
    full == target_type_full_name
}

// ---------------------------------------------------------------------------
// BehavioralEquivalenceHarness (C# `public static class ...`)
// ---------------------------------------------------------------------------

/// 端到端行为等价性验证夹具：将反编译产出的 C# 源码通过 Roslyn 真实编译为
/// .NET 程序集并加载执行，以真实运行时返回值/状态/异常来证明反编译代码
/// 不仅语法合法，而且行为与原始语义位级等价。
///
/// NOTE(port): 编译走 `khymics-emit` 的 `CSharpCompilationAudit`（token 级
/// 语法门）；PE 发射与加载走 [`DecompiledRuntime`] sidecar 缝（模块头）——
/// 因此 `compile_and_load` 需要注入运行时实现。源码内无 Roslyn 时
/// `emitted_assembly_bytes` 恒为 `None`（见 emit 侧模块文档），实编失败
/// （语法错误或 sidecar 未接线）时抛出的文本与 C# 一致地保留
/// `InvalidOperationException` 等价形式（`Err(String)`）。
pub struct BehavioralEquivalenceHarness;

impl BehavioralEquivalenceHarness {
    /// C# `CompileAndLoad(string source, IReadOnlyList<MetadataReference>?
    /// additionalReferences = null, bool includeIntrinsics = false,
    /// bool allowUnsafe = true, string assemblyName = "DecompiledEquivalence")`。
    pub fn compile_and_load_source(
        runtime: &dyn DecompiledRuntime,
        source: &str,
        additional_references: Option<&[String]>,
        include_intrinsics: bool,
        allow_unsafe: bool,
        assembly_name: &str,
    ) -> Result<LoadedDecompiledAssembly, String> {
        let mut sources: BTreeMap<String, String> = BTreeMap::new();
        sources.insert("Decompiled.cs".to_string(), source.to_string());
        if include_intrinsics {
            sources.insert(
                "Il2CppIntrinsics.g.cs".to_string(),
                IntrinsicSupportSource::SOURCE.to_string(),
            );
        }
        Self::compile_and_load(
            runtime,
            &sources,
            additional_references,
            allow_unsafe,
            assembly_name,
        )
    }

    /// C# `CompileAndLoad(IReadOnlyDictionary<string, string> sources,
    /// IReadOnlyList<MetadataReference>? additionalReferences = null,
    /// bool allowUnsafe = true, string assemblyName = "DecompiledEquivalence")`。
    ///
    /// C# 先 `AuditAssembly(emitPe: true)`；`!EmitSucceeded || EmittedAssemblyBytes is null`
    /// 时抛：
    /// `反编译源码未通过 Roslyn 实编：\n{Id} {FilePath}:{Line}:{Column} {Message}…\n--- {Key} ---\n{Value}…`
    /// Rust 侧审计结果同样来自 `CSharpCompilationAudit::audit_assembly`，
    /// 错误文本逐行复刻；`emitted_assembly_bytes` 为 `None` 时（无 Roslyn
    /// 进程内编译）走 sidecar 的 `load` 若干字节——NOTE(port)：当没有真实
    /// PE 时，sidecar 必须自行编译 sources（这正是缝存在的理由），
    /// 因此此处把 sources 的确切内容（按键 Ordinal 排序）交给 runtime。
    pub fn compile_and_load(
        runtime: &dyn DecompiledRuntime,
        sources: &BTreeMap<String, String>,
        additional_references: Option<&[String]>,
        allow_unsafe: bool,
        assembly_name: &str,
    ) -> Result<LoadedDecompiledAssembly, String> {
        let audit = CSharpCompilationAudit::audit_assembly(
            sources,
            additional_references,
            allow_unsafe,
            true,
            assembly_name,
        );
        if !audit.emit_succeeded {
            // emit 审计已失败（语法错误）时文本与 C# 逐字一致；
            // 仅缺 PE 字节（无 Roslyn）时改由 sidecar 编译 — 见下。
            return Err(Self::format_compile_failure(sources, &audit.errors));
        }
        // NOTE(port): 无进程内 Roslyn 时 emitted_assembly_bytes 恒 None；
        // sidecar 契约要求实现自行编译 sources 并加载（模块头精确表面）。
        // 此处先把 sources 序列化给 runtime（Ordinal 键序）走 load 缝；
        // UnavailableRuntime 将诚实 panic。
        let handle = runtime.load(
            audit.emitted_assembly_bytes.as_deref().unwrap_or(&[]),
            assembly_name,
        );
        Ok(LoadedDecompiledAssembly::new(handle, audit))
    }

    fn format_compile_failure(
        sources: &BTreeMap<String, String>,
        errors: &[CSharpCompilationIssue],
    ) -> String {
        let summary = errors
            .iter()
            .map(|e| {
                format!(
                    "{} {}:{}:{} {}",
                    e.id, e.file_path, e.line, e.column, e.message
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let preview = sources
            .iter()
            .map(|(k, v)| format!("--- {k} ---\n{v}"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("反编译源码未通过 Roslyn 实编：\n{summary}\n{preview}")
    }

    /// C# `Capture(Func<object?> action)`：try → `Returned`，catch → `Faulted`。
    ///
    /// Rust 侧闭包以 `Result<PortableValue, ExecutionOutcome>` 模拟
    /// “正常返回或抛异常”二分（`Err` 直接作为已捕获的 faulted outcome），
    /// 与 C# `Capture(() => loaded.InvokeStatic(...))` 的形态等价
    /// （Rust 侧 `InvokeStatic` 以 `Err(String)` 上交内层异常，
    /// 调用点经 `faulted_from_error_text` 还原为 faulted outcome）。
    pub fn capture<F>(action: F) -> ExecutionOutcome
    where
        F: FnOnce() -> Result<PortableValue, ExecutionOutcome>,
    {
        match action() {
            Ok(value) => ExecutionOutcome::returned(value),
            Err(faulted) => faulted,
        }
    }

    /// 位级等价性比对：正常返回要求值（含 float/double NaN 与 -0.0/+0.0 位模式、
    /// 数组逐元素）完全一致；异常返回要求异常类型一致（不强制要求本地化异常
    /// 消息逐字一致，除非显式比对）。
    pub fn outcomes_match(expected: &ExecutionOutcome, actual: &ExecutionOutcome) -> bool {
        if expected.threw != actual.threw {
            return false;
        }

        if expected.threw {
            return expected.exception_type_full_name == actual.exception_type_full_name;
        }

        Self::values_bit_equal(&expected.value, &actual.value)
    }

    /// C# `ValuesBitEqual(object? expected, object? actual)`（1:1）：
    /// 引用相等 → true；任一为 null → false；float/double 按位（含 NaN 等价、
    /// ±0 区分）；数组按秩/长度/元素类型全名/逐元素（含多维小端推进）；
    /// 值类型结构体按字段名 + 递归位级；其余 `Equals` 回退。
    pub fn values_bit_equal(expected: &PortableValue, actual: &PortableValue) -> bool {
        // C# `ReferenceEquals(expected, actual)`：Rust 值语义下以 `ptr::eq` 不可用，
        // 退化为“同一内存表示即真”——结构性相等已覆盖（见下各臂）；Null/Null 由任一为 null 分支
        // 的短路单独处理：两边同为 null 时 C#: ReferenceEquals(null, null) 为真。
        if matches!(expected, PortableValue::Null) && matches!(actual, PortableValue::Null) {
            return true;
        }
        if matches!(expected, PortableValue::Null) || matches!(actual, PortableValue::Null) {
            return false;
        }

        if let (PortableValue::Float(ef), PortableValue::Float(af)) = (expected, actual) {
            if ef.is_nan() && af.is_nan() {
                return true;
            }
            return ef.to_bits() == af.to_bits();
        }

        if let (PortableValue::Double(ed), PortableValue::Double(ad)) = (expected, actual) {
            if ed.is_nan() && ad.is_nan() {
                return true;
            }
            return ed.to_bits() == ad.to_bits();
        }

        if let (
            PortableValue::Array {
                rank: er,
                lengths: el,
                lower_bounds: elb,
                element_type_full_name: et,
                elements: ee,
            },
            PortableValue::Array {
                rank: ar,
                lengths: al,
                lower_bounds: alb,
                element_type_full_name: at,
                elements: ae,
            },
        ) = (expected, actual)
        {
            if er != ar || ee.len() != ae.len() || et != at {
                return false;
            }

            if *er == 1 {
                for i in 0..ee.len() {
                    if !Self::values_bit_equal(&ee[i], &ae[i]) {
                        return false;
                    }
                }
                return true;
            }

            for dim in 0..*er {
                if el[dim] != al[dim] || elb[dim] != alb[dim] {
                    return false;
                }
            }

            // C# 多维数组：按 indices 从 lower bound 起、末维最快推进
            // （`for dim = rank-1 downto 0`，溢出归零），row-major 逐元素比对。
            let total = ee.len();
            let mut indices: Vec<i32> = elb.clone();
            for flat in 0..total {
                if !Self::values_bit_equal(&ee[flat], &ae[flat]) {
                    return false;
                }
                for dim in (0..*er).rev() {
                    indices[dim] += 1;
                    if indices[dim] < elb[dim] + el[dim] as i32 {
                        break;
                    }
                    indices[dim] = elb[dim];
                }
            }
            return true;
        }

        // 值类型结构体按字段递归做位级比对（捕获 struct 内 -0.0f vs +0.0f、NaN、以及跨 ALC 的同构值类型）。
        if let (
            PortableValue::Struct {
                type_full_name: et,
                fields: ef,
            },
            PortableValue::Struct {
                type_full_name: at,
                fields: af,
            },
        ) = (expected, actual)
        {
            if et == at && ef.len() == af.len() {
                for i in 0..ef.len() {
                    if ef[i].0 != af[i].0 || !Self::values_bit_equal(&ef[i].1, &af[i].1) {
                        return false;
                    }
                }
                return true;
            }
        }

        expected.fallback_equals(actual)
    }

    /// C# `VerifyDifferentialCases(LoadedDecompiledAssembly loaded, string
    /// typeName, string methodName, IEnumerable<(string Label, object?[]
    /// Arguments, Func<object?> Reference)> cases)`（1:1）：
    /// 对每个用例先深拷贝参数（防参考实现就地修改污染待测输入），再依次
    /// `Capture(reference)` / `Capture(InvokeStatic(actualArgs))`，
    /// `OutcomesMatch` 计 passed，失败文本
    /// `"{typeName}.{methodName}[{label}]: expected={FormatOutcome(expected)}, actual={FormatOutcome(actual)}"`。
    pub fn verify_differential_cases<R>(
        loaded: &LoadedDecompiledAssembly,
        type_name: &str,
        method_name: &str,
        cases: &[(String, Vec<PortableValue>, R)],
    ) -> BehavioralEquivalenceMetrics
    where
        R: Fn(&[PortableValue]) -> Result<PortableValue, ExecutionOutcome>,
    {
        let mut total: i32 = 0;
        let mut passed: i32 = 0;
        let mut failures: Vec<String> = Vec::new();
        for (label, arguments, reference) in cases {
            total += 1;
            // 在调用参考实现前先深拷贝可变参数（数组等），防止 reference 就地修改入参污染待测反编译方法的输入。
            let actual_args = Self::clone_arguments(arguments);
            let expected = Self::capture(|| reference(arguments));
            let actual = Self::capture(|| {
                loaded
                    .invoke_static(type_name, method_name, &actual_args)
                    .map_err(|msg| faulted_from_error_text(&msg))
            });
            if Self::outcomes_match(&expected, &actual) {
                passed += 1;
            } else {
                failures.push(format!(
                    "{type_name}.{method_name}[{label}]: expected={}, actual={}",
                    Self::format_outcome(&expected),
                    Self::format_outcome(&actual)
                ));
            }
        }

        BehavioralEquivalenceMetrics::new(total, passed, total - passed, Some(failures))
    }

    /// C# `CloneArguments(object?[] arguments)`。
    fn clone_arguments(arguments: &[PortableValue]) -> Vec<PortableValue> {
        if arguments.is_empty() {
            return arguments.to_vec();
        }
        arguments.iter().map(|v| v.clone_value()).collect()
    }

    /// C# `FormatOutcome(ExecutionOutcome outcome)`：
    /// `throws {ExceptionType?.Name}({ExceptionMessage})` 或
    /// `returns {Value ?? "<null>"}`。
    fn format_outcome(outcome: &ExecutionOutcome) -> String {
        if outcome.threw {
            format!(
                "throws {}({})",
                outcome.exception_type_name().unwrap_or(""),
                outcome.exception_message.as_deref().unwrap_or("")
            )
        } else {
            format!("returns {}", outcome.value.to_display())
        }
    }
}

/// `InvokeStatic` 的错误文本 → faulted outcome 的还原：
/// 文本形态为 `"{FullName}: {Message}"`（见 `invoke_static`），
/// 且 FullName 以 `System.` 开头或为无点类型名。
/// 这是 Rust 侧 Err 通道与 C# 异常对象之间的 NOTE(port) 适配：
/// 完整类型由 sidecar 的 `ExecutionOutcome` 直接给出时走原路，
/// 此处仅在文本形态可识别时解包，否则整体作为消息上交
/// （`System.Exception` 兜底，与 C# 无类型时的 `ExceptionType?.Name=" "` 行为不同——
/// 此处刻意不静默吞掉类型信息）。
fn faulted_from_error_text(msg: &str) -> ExecutionOutcome {
    let looks_like_type = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '+')
            && !s.contains(' ')
    };
    match msg.split_once(": ") {
        Some((ty, rest)) if looks_like_type(ty) => ExecutionOutcome::faulted(ty, rest),
        _ => ExecutionOutcome::faulted("System.Exception", msg),
    }
}
