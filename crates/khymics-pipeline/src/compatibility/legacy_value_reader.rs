//! Port of `Khymics.Decompiler/Compatibility/LegacyValueReader.cs` (306 lines).
//!
//! 旧 Python IR 值节点 → `SemanticExpression` 的转换器：字面量、参数、本地
//! （call/phi/out 按 `(kindSpace, rawId)` 去重）、二元/一元运算、字段、全局、
//! 数组元素、新对象/新数组，以及各种运行时内在函数（Select / MethodRef /
//! Vector / StackSlot …）。字段归属解析
//! (`ResolveFieldOwnerAndName`) 逐字保留 C# 的优先级：显式 `owner_type` /
//! `declaring_type` > 符号里的 `Owner::name` > 接收者类型 > 声明类型。
//!
//! 错误面：C# 用 `LegacyJson.RequiredString` 抛 `InvalidDataException`
//! （格式同 `legacy_json` 的 `Err` 文案），这里以 `Err(String)` 传播；
//! 其它「取不到就给默认」的字段与 C# 一样用 `Optional*` 的默认回退。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::{FieldKey, ManagedTypeParser, TypeKey};
use serde_json::Value;

use crate::compatibility::legacy_json::LegacyJson;

/// C# `internal sealed class LegacyValueReader(TypeKey declaringType,
/// IReadOnlyList<SemanticExpression.Parameter> parameters)`。
pub struct LegacyValueReader {
    declaring_type: TypeKey,
    parameters: Arc<[SemanticExpression]>,
    locals: HashMap<(String, i32), SemanticExpression>,
    next_local_id: i32,
}

impl LegacyValueReader {
    pub fn new(declaring_type: TypeKey, parameters: Arc<[SemanticExpression]>) -> Self {
        Self {
            declaring_type,
            parameters,
            locals: HashMap::new(),
            next_local_id: 0,
        }
    }

    /// C# `Read(JsonElement value, ulong fallbackAddress)`。
    pub fn read(
        &mut self,
        value: &Value,
        fallback_address: u64,
    ) -> Result<SemanticExpression, String> {
        let kind = LegacyJson::required_string(value, "kind")?;
        let evidence =
            LegacyJson::evidence_at(value, fallback_address, &format!("legacy.value.{kind}"));
        let type_name = LegacyJson::optional_string(value, "type_name");
        let ty = ManagedTypeParser::parse(type_name.as_deref(), Some(&evidence));
        Ok(match kind.as_str() {
            "const" => Self::constant(
                ConstValue::I64(match value.get("const") {
                    Some(number) => Self::get_i64(number),
                    None => 0,
                }),
                ty,
                evidence,
            ),
            "fconst" => Self::constant(
                ConstValue::F64(match value.get("float_const") {
                    Some(number) => Self::get_f64(number),
                    None => 0.0,
                }),
                ty,
                evidence,
            ),
            "null" => Self::constant(ConstValue::Null, ty, evidence),
            "string_literal" => Self::constant(
                ConstValue::Str(Arc::from(
                    LegacyJson::optional_string(value, "symbol")
                        .unwrap_or_default()
                        .as_str(),
                )),
                ManagedTypeParser::parse(Some("System.String"), Some(&evidence)),
                evidence,
            ),
            "argument" => self.read_argument(value, ty, evidence),
            "this" => SemanticExpression::parameter(
                -1,
                "this",
                TypeConstraint::ManagedReference {
                    ty: Some(self.declaring_type.clone()),
                    evidence: evidence.clone(),
                },
                evidence,
            ),
            "binary" | "compare" => self.read_binary(value, ty, evidence, fallback_address)?,
            "unary" => self.read_unary(value, ty, evidence, fallback_address)?,
            "select" => self.intrinsic(
                value,
                "Select",
                ty,
                evidence,
                fallback_address,
                &["condition", "lhs", "rhs"],
            )?,
            "field" => self.read_field(value, ty, evidence, fallback_address, false)?,
            "global" => self.read_global(value, ty, evidence, fallback_address)?,
            "element" => self.read_element(value, ty, evidence, fallback_address)?,
            "array_length" => self.intrinsic(
                value,
                "ArrayLength",
                ty,
                evidence,
                fallback_address,
                &["obj"],
            )?,
            "new_object" | "struct_init" | "object_init" => {
                self.read_new_object(value, ty, evidence, fallback_address)?
            }
            "new_array" => self.read_new_array(value, ty, evidence, fallback_address)?,
            "call_result" => self.read_local(value, ty, evidence, "call", "call"),
            "phi" => self.read_local(value, ty, evidence, "phi", "phi"),
            "out_ref" => {
                let op =
                    LegacyJson::optional_string(value, "op").unwrap_or_else(|| "ref".to_owned());
                let kind_space = format!("out:{op}");
                self.read_local(value, ty, evidence, &kind_space, &op)
            }
            "method_ref" => {
                self.intrinsic(value, "MethodRef", ty, evidence, fallback_address, &[])?
            }
            "return_buffer" => {
                self.intrinsic(value, "ReturnBuffer", ty, evidence, fallback_address, &[])?
            }
            "stack_slot" => {
                self.intrinsic(value, "StackSlot", ty, evidence, fallback_address, &["obj"])?
            }
            "thread_pointer" => {
                self.intrinsic(value, "ThreadPointer", ty, evidence, fallback_address, &[])?
            }
            "vector" => {
                let name =
                    LegacyJson::optional_string(value, "op").unwrap_or_else(|| "Vector".to_owned());
                self.intrinsic(
                    value,
                    &name,
                    ty,
                    evidence,
                    fallback_address,
                    &["lhs", "rhs", "operand"],
                )?
            }
            "struct_lane" => self.intrinsic(
                value,
                "StructLane",
                ty,
                evidence,
                fallback_address,
                &["obj"],
            )?,
            "default_value" => {
                self.intrinsic(value, "Default", ty, evidence, fallback_address, &[])?
            }
            "unknown" => Self::unknown(
                LegacyJson::optional_string(value, "reason")
                    .unwrap_or_else(|| "旧 IR 未提供原因".to_owned()),
                LegacyJson::optional_u_int64(value, "address").unwrap_or(fallback_address),
                ty,
                evidence,
            ),
            _ => Self::unknown(
                format!("不支持的旧 IR 值种类：{kind}"),
                fallback_address,
                ty,
                evidence,
            ),
        })
    }

    fn read_argument(
        &self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> SemanticExpression {
        let index = LegacyJson::optional_int32(value, "index").unwrap_or(0);
        if index >= 0 && (index as usize) < self.parameters.len() {
            return self.parameters[index as usize].clone();
        }
        SemanticExpression::parameter(index, format!("arg{index}"), ty, evidence)
    }

    fn read_binary(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        let op = LegacyJson::optional_string(value, "op").unwrap_or_else(|| "?".to_owned());
        let operator: Arc<str> = Arc::from(LegacyJson::operator(&op));
        Ok(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator,
                left: Arc::new(self.read_child(value, "lhs", address)?),
                right: Arc::new(self.read_child(value, "rhs", address)?),
            },
            ty,
            evidence,
        ))
    }

    fn read_unary(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        let op = LegacyJson::optional_string(value, "op").unwrap_or_else(|| "?".to_owned());
        let operator: Arc<str> = Arc::from(LegacyJson::operator(&op));
        Ok(SemanticExpression::new(
            SemanticExpressionKind::Unary {
                operator,
                operand: Arc::new(self.read_child(value, "operand", address)?),
            },
            ty,
            evidence,
        ))
    }

    fn read_field(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
        is_static: bool,
    ) -> Result<SemanticExpression, String> {
        let raw_symbol = LegacyJson::optional_string(value, "symbol").unwrap_or_else(|| {
            format!(
                "field_0x{:X}",
                LegacyJson::optional_int32(value, "offset").unwrap_or(0)
            )
        });
        let receiver = if is_static {
            None
        } else {
            self.read_optional_child(value, "obj", address)?
        };
        let (owner, name) = Self::resolve_field_owner_and_name(
            value,
            &raw_symbol,
            receiver.as_ref(),
            &self.declaring_type,
        );
        Ok(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: FieldKey::new(owner, name),
                receiver: receiver.map(Arc::new),
                is_static,
            },
            ty,
            evidence,
        ))
    }

    /// C# `internal static (TypeKey Owner, string Name) ResolveFieldOwnerAndName(...)`。
    pub fn resolve_field_owner_and_name(
        node: &Value,
        raw_symbol: &str,
        receiver: Option<&SemanticExpression>,
        fallback_declaring_type: &TypeKey,
    ) -> (TypeKey, String) {
        let mut name = raw_symbol.to_owned();
        let mut qualified_owner: Option<TypeKey> = None;
        if let Some(separator) = raw_symbol.rfind("::") {
            if separator > 0 {
                qualified_owner = Some(ManagedTypeParser::parse_type_key(&raw_symbol[..separator]));
                name = raw_symbol[separator + 2..].to_owned();
            }
        }

        let explicit_owner = LegacyJson::optional_string(node, "owner_type")
            .or_else(|| LegacyJson::optional_string(node, "declaring_type"));
        if let Some(explicit_owner) = explicit_owner {
            if !explicit_owner.trim().is_empty() {
                return (ManagedTypeParser::parse_type_key(&explicit_owner), name);
            }
        }

        if let Some(parsed_qualified) = qualified_owner {
            return (parsed_qualified, name);
        }

        if let Some(receiver) = receiver {
            if let Some(receiver_type) = Self::try_extract_type_key(&receiver.ty) {
                return (receiver_type, name);
            }
        }

        (fallback_declaring_type.clone(), name)
    }

    fn try_extract_type_key(constraint: &TypeConstraint) -> Option<TypeKey> {
        match constraint {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty, .. } => ty.clone(),
            TypeConstraint::NativePointer {
                pointee: Some(pointee),
                ..
            } => Self::try_extract_type_key(pointee),
            _ => None,
        }
    }

    fn read_global(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        if value.get("offset").is_some() {
            return self.read_field(value, ty, evidence, address, true);
        }

        let literal_address = LegacyJson::optional_u_int64(value, "address").unwrap_or(0);
        Ok(Self::runtime_intrinsic(
            "ReadGlobal",
            vec![Self::constant(
                ConstValue::U64(literal_address),
                ManagedTypeParser::parse(Some("ulong"), None),
                evidence.clone(),
            )],
            ty,
            evidence,
        ))
    }

    fn read_element(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        Ok(SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(self.read_child(value, "base", address)?),
                index: Arc::new(self.read_child(value, "index_value", address)?),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            ty,
            evidence,
        ))
    }

    fn read_new_object(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        let type_name = LegacyJson::optional_string(value, "type_name")
            .unwrap_or_else(|| "System.Object".to_owned());
        Ok(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: ManagedTypeParser::parse_type_key(&type_name),
                arguments: self.read_array(value, "arguments", address)?,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::<FieldKey>::new()),
                collection_items: Arc::from(
                    Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                ),
            },
            ty,
            evidence,
        ))
    }

    fn read_new_array(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        let type_name = LegacyJson::optional_string(value, "type_name")
            .unwrap_or_else(|| "System.Object".to_owned());
        Ok(SemanticExpression::new(
            SemanticExpressionKind::NewArray {
                element_type: ManagedTypeParser::parse_type_key(&type_name),
                length: Arc::new(self.read_child(value, "index_value", address)?),
                extra_lengths: Arc::from(Vec::<SemanticExpression>::new()),
                elements: Arc::from(Vec::<SemanticExpression>::new()),
                raw_byte_elements: Arc::from(Vec::<u8>::new()),
            },
            ty,
            evidence,
        ))
    }

    fn read_local(
        &mut self,
        value: &Value,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        kind_space: &str,
        prefix: &str,
    ) -> SemanticExpression {
        let raw_id = match kind_space {
            "call" => LegacyJson::optional_int32(value, "call_index")
                .or_else(|| LegacyJson::optional_int32(value, "index"))
                .unwrap_or(0),
            "phi" => LegacyJson::optional_int32(value, "phi_slot")
                .or_else(|| LegacyJson::optional_int32(value, "index"))
                .unwrap_or(0),
            _ => LegacyJson::optional_int32(value, "index")
                .or_else(|| LegacyJson::optional_int32(value, "call_index"))
                .or_else(|| LegacyJson::optional_int32(value, "phi_slot"))
                .unwrap_or(0),
        };
        self.get_local(kind_space, raw_id, ty, evidence, prefix)
    }

    /// C# `internal SemanticExpression.Local GetLocal(...)`：同一
    /// `(kindSpace, rawId)` 复用首个分配的本地，类型/证据以首建为准。
    pub fn get_local(
        &mut self,
        kind_space: &str,
        raw_id: i32,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        prefix: &str,
    ) -> SemanticExpression {
        let key = (kind_space.to_owned(), raw_id);
        if let Some(local) = self.locals.get(&key) {
            return local.clone();
        }
        let unique_id = self.next_local_id;
        self.next_local_id += 1;
        let local = SemanticExpression::local(
            unique_id,
            Some(Arc::from(format!("{prefix}{raw_id}").as_str())),
            ty,
            evidence,
        );
        self.locals.insert(key, local.clone());
        local
    }

    fn intrinsic(
        &mut self,
        value: &Value,
        name: &str,
        ty: TypeConstraint,
        evidence: EvidenceSet,
        address: u64,
        children: &[&str],
    ) -> Result<SemanticExpression, String> {
        let mut arguments = Vec::new();
        for child in children {
            if let Some(expr) = self.read_optional_child(value, child, address)? {
                arguments.push(expr);
            }
        }
        Ok(Self::runtime_intrinsic(name, arguments, ty, evidence))
    }

    fn read_child(
        &mut self,
        value: &Value,
        name: &str,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        match self.read_optional_child(value, name, address)? {
            Some(expr) => Ok(expr),
            None => Ok(Self::unknown(
                format!("旧 IR 缺少 {name}"),
                address,
                TypeConstraint::unknown(EvidenceSet::empty()),
                EvidenceSet::empty(),
            )),
        }
    }

    fn read_optional_child(
        &mut self,
        value: &Value,
        name: &str,
        address: u64,
    ) -> Result<Option<SemanticExpression>, String> {
        match value.get(name) {
            Some(child) if child.is_object() => Ok(Some(self.read(child, address)?)),
            _ => Ok(None),
        }
    }

    fn read_array(
        &mut self,
        value: &Value,
        name: &str,
        address: u64,
    ) -> Result<Arc<[SemanticExpression]>, String> {
        match value.get(name) {
            Some(array) if array.is_array() => {
                let mut items = Vec::new();
                for item in array.as_array().expect("is_array checked").iter() {
                    items.push(self.read(item, address)?);
                }
                Ok(Arc::from(items))
            }
            _ => Ok(Arc::from(Vec::<SemanticExpression>::new())),
        }
    }

    fn constant(
        value: ConstValue,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::constant(value, ty, evidence)
    }

    fn unknown(
        reason: impl Into<String>,
        address: u64,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::Unknown {
                reason: Arc::from(reason.into().as_str()),
                address: Some(address),
            },
            ty,
            evidence,
        )
    }

    fn runtime_intrinsic(
        name: &str,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(arguments),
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
            ty,
            evidence,
        )
    }

    /// C# `JsonElement.GetInt64()`：存在但非数字时 .NET 抛
    /// `InvalidOperationException`；这里 panic 镜像该运行时失败（见
    /// `legacy_json::required_string` 的同类处理）。
    fn get_i64(number: &Value) -> i64 {
        number
            .as_i64()
            .expect("JsonElement.GetInt64 called on non-integer property")
    }

    fn get_f64(number: &Value) -> f64 {
        number
            .as_f64()
            .expect("JsonElement.GetDouble called on non-number property")
    }
}
