//! Port of `Khymics.Decompiler/Compatibility/LegacyStatementReader.cs` (227 lines)
//! + `LegacyStatementReader.Control.cs` (82 lines, 同一 partial class 的第二
//! 个 impl 块)。
//!
//! 旧 Python IR 语句节点 → 结构化语句 AST：`nop` 丢弃、`label`/`goto` 成标签
//! 跳转、`goto_if` 摊成单语句 `if`、存储/调用/返回/抛掷等叶语句同时登记进
//! `_flatStatements`（供无控制流时摊平为语义块），控制语句
//! (`if`/`while`/`loop`) 在第二个 impl 块里与 C# 对应文件同名同序。
//! `unsupported` 与未知语句种类照旧向 `DiagnosticBag` 发一条 Warn 并产出
//! 一条 `Unknown` 表达式语句。
//!
//! 错误面同 `legacy_value_reader`：`RequiredString` 的缺失以 `Err(String)`
//! 传播，其余可选字段走默认回退。

use std::sync::Arc;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    CallDispatch, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{DiagnosticBag, FieldKey, ManagedTypeParser, MethodKey, TypeKey};
use khymics_passes::structuring::structured_ast::StructuredStatement;
use serde_json::Value;

use crate::compatibility::legacy_json::LegacyJson;
use crate::compatibility::legacy_value_reader::LegacyValueReader;

/// C# `internal sealed partial class LegacyStatementReader`。
pub struct LegacyStatementReader {
    flat_statements: Vec<SemanticStatement>,
    declaring_type: TypeKey,
    values: LegacyValueReader,
    diagnostics: DiagnosticBag,
}

impl LegacyStatementReader {
    /// C# `LegacyStatementReader(TypeKey declaringType, LegacyValueReader
    /// values, DiagnosticBag diagnostics)`。Rust 侧诊断袋按值持有（C# 按
    /// 引用共享，导入器读回时用 `diagnostics()` 访问器取同一只袋子）。
    pub fn new(
        declaring_type: TypeKey,
        values: LegacyValueReader,
        diagnostics: DiagnosticBag,
    ) -> Self {
        Self {
            flat_statements: Vec::new(),
            declaring_type,
            values,
            diagnostics,
        }
    }

    /// C# `FlatStatements`（只读面）：已登记的叶语义语句（顺序即遇到顺序）。
    pub fn flat_statements(&self) -> &[SemanticStatement] {
        &self.flat_statements
    }

    /// 持有诊断袋的访问器（C# 导入器在 `ReadBlock` 后读 `diagnostics.Items`）。
    pub fn diagnostics(&self) -> &DiagnosticBag {
        &self.diagnostics
    }

    /// C# `ReadBlock(JsonElement statements)`：数组逐个 `Read` 并滤掉 `null`
    /// （`nop`）；非数组为空块。
    pub fn read_block(&mut self, statements: &Value) -> Result<StructuredStatement, String> {
        let mut result = Vec::new();
        if statements.is_array() {
            for statement in statements.as_array().expect("is_array checked").iter() {
                if let Some(item) = self.read(statement)? {
                    result.push(item);
                }
            }
        }
        Ok(StructuredStatement::Block {
            statements: Arc::from(result),
            evidence: EvidenceSet::empty(),
        })
    }

    fn read(&mut self, statement: &Value) -> Result<Option<StructuredStatement>, String> {
        let kind = LegacyJson::required_string(statement, "kind")?;
        let address = LegacyJson::optional_u_int64(statement, "address").unwrap_or(0);
        let evidence = EvidenceSet::new([EvidenceRef::instruction(
            address,
            0,
            format!("legacy.statement.{kind}"),
            "由旧 Python IR 导入",
        )]);

        Ok(match kind.as_str() {
            "nop" => None,
            "label" => Some(StructuredStatement::Label {
                name: Arc::from(
                    format!(
                        "L{}",
                        LegacyJson::optional_int32(statement, "label").unwrap_or(0)
                    )
                    .as_str(),
                ),
                evidence,
            }),
            "goto" => Some(StructuredStatement::Goto {
                target_label: Arc::from(
                    format!(
                        "L{}",
                        LegacyJson::optional_int32(statement, "label").unwrap_or(0)
                    )
                    .as_str(),
                ),
                evidence,
            }),
            "goto_if" => Some(self.read_goto_if(statement, address, evidence)?),
            "field_store" => {
                let stmt = self.read_field_store(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "static_store" => {
                let stmt = self.read_static_store(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "element_store" => {
                let stmt = self.read_element_store(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "materialize" => {
                let stmt = self.read_materialize(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "call" => {
                let stmt = self.read_call(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "return" => {
                let stmt = self.read_return(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "throw" => {
                let stmt = self.read_throw(statement, address, evidence)?;
                Some(Self::wrap(stmt))
            }
            "if" => Some(self.read_if(statement, address, evidence)?),
            "while" => Some(self.read_while(statement, address, evidence)?),
            "loop" => Some(self.read_do_while(statement, address, evidence)?),
            "break" => Some(StructuredStatement::Break { evidence }),
            "continue" => Some(StructuredStatement::Continue { evidence }),
            "unsupported" => Some(self.read_unsupported(statement, address, evidence)?),
            _ => Some(self.read_unknown_kind(&kind, address, evidence)?),
        })
    }

    fn read_goto_if(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        let target = format!(
            "L{}",
            LegacyJson::optional_int32(statement, "label").unwrap_or(0)
        );
        let body = StructuredStatement::Block {
            statements: Arc::from(vec![StructuredStatement::Goto {
                target_label: Arc::from(target.as_str()),
                evidence: evidence.clone(),
            }]),
            evidence: evidence.clone(),
        };
        Ok(StructuredStatement::If {
            condition: Arc::new(self.read_value(statement, "condition", address)?),
            then: Box::new(body),
            otherwise: None,
            evidence,
        })
    }

    fn read_field_store(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let raw_symbol = LegacyJson::optional_string(statement, "symbol").unwrap_or_else(|| {
            format!(
                "field_0x{:X}",
                LegacyJson::optional_int32(statement, "offset").unwrap_or(0)
            )
        });
        let value = self.read_value(statement, "value", address)?;
        let receiver = self.read_optional_value(statement, "obj", address)?;
        let (owner, name) = LegacyValueReader::resolve_field_owner_and_name(
            statement,
            &raw_symbol,
            receiver.as_ref(),
            &self.declaring_type,
        );
        let target = SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: FieldKey::new(owner, name),
                receiver: receiver.map(Arc::new),
                is_static: false,
            },
            value.ty.clone(),
            evidence.clone(),
        );
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(target),
                value: Arc::new(value),
            },
            evidence,
        )))
    }

    fn read_static_store(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let target = self.read_value(statement, "obj", address)?;
        let value = self.read_value(statement, "value", address)?;
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(target),
                value: Arc::new(value),
            },
            evidence,
        )))
    }

    fn read_element_store(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let value = self.read_value(statement, "value", address)?;
        let target = SemanticExpression::new(
            SemanticExpressionKind::ArrayElement {
                array: Arc::new(self.read_value(statement, "obj", address)?),
                index: Arc::new(self.read_value(statement, "index_value", address)?),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            value.ty.clone(),
            evidence.clone(),
        );
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(target),
                value: Arc::new(value),
            },
            evidence,
        )))
    }

    fn read_materialize(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let value = self.read_value(statement, "value", address)?;
        let slot = LegacyJson::optional_int32(statement, "phi_slot").unwrap_or(0);
        let target = self
            .values
            .get_local("phi", slot, value.ty.clone(), evidence.clone(), "phi");
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(target),
                value: Arc::new(value),
            },
            evidence,
        )))
    }

    fn read_call(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let name = LegacyJson::optional_string(statement, "target_name").unwrap_or_else(|| {
            format!(
                "func_0x{:X}",
                LegacyJson::optional_u_int64(statement, "target_address").unwrap_or(0)
            )
        });
        let result = self.read_optional_value(statement, "result", address)?;
        let call_type = result
            .as_ref()
            .map(|r| r.ty.clone())
            .unwrap_or_else(|| ManagedTypeParser::parse(Some("void"), Some(&evidence)));
        let dispatch = match statement.get("is_virtual") {
            Some(flag) => {
                if flag
                    .as_bool()
                    .expect("JsonElement.GetBoolean called on non-boolean property")
                {
                    CallDispatch::Virtual
                } else {
                    CallDispatch::Direct
                }
            }
            None => CallDispatch::Direct,
        };
        let call = SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: Self::parse_method(&name),
                display_name: Arc::from(name.as_str()),
                receiver: self
                    .read_optional_value(statement, "receiver", address)?
                    .map(Arc::new),
                arguments: self.read_array(statement, "arguments", address)?,
                dispatch,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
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
            call_type,
            evidence.clone(),
        );

        match result {
            None => Ok(self.track(SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Arc::new(call),
                },
                evidence,
            ))),
            Some(result) => Ok(self.track(SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: Arc::new(result),
                    value: Arc::new(call),
                },
                evidence,
            ))),
        }
    }

    fn read_return(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        let value = self
            .read_optional_value(statement, "result", address)?
            .map(Arc::new);
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Return { value },
            evidence,
        )))
    }

    fn read_throw(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<SemanticStatement, String> {
        // C# `ReadOptionalValue(statement, "value", address)
        //      ?? ReadValue(statement, "result", address)`：value 缺失才读 result
        //（读不到 result 时 ReadValue 给 Unknown 占位）。
        let value = match self.read_optional_value(statement, "value", address)? {
            Some(value) => value,
            None => self.read_value(statement, "result", address)?,
        };
        Ok(self.track(SemanticStatement::new(
            SemanticStatementKind::Throw {
                value: Arc::new(value),
                runtime_raised: false,
                is_rethrow: false,
            },
            evidence,
        )))
    }

    fn read_value(
        &mut self,
        statement: &Value,
        name: &str,
        address: u64,
    ) -> Result<SemanticExpression, String> {
        match self.read_optional_value(statement, name, address)? {
            Some(value) => Ok(value),
            None => Ok(SemanticExpression::new(
                SemanticExpressionKind::Unknown {
                    reason: Arc::from(format!("旧 IR 语句缺少 {name}").as_str()),
                    address: Some(address),
                },
                TypeConstraint::unknown(EvidenceSet::empty()),
                EvidenceSet::empty(),
            )),
        }
    }

    fn read_optional_value(
        &mut self,
        statement: &Value,
        name: &str,
        address: u64,
    ) -> Result<Option<SemanticExpression>, String> {
        match statement.get(name) {
            Some(value) if value.is_object() => Ok(Some(self.values.read(value, address)?)),
            _ => Ok(None),
        }
    }

    fn read_array(
        &mut self,
        statement: &Value,
        name: &str,
        address: u64,
    ) -> Result<Arc<[SemanticExpression]>, String> {
        match statement.get(name) {
            Some(array) if array.is_array() => {
                let mut items = Vec::new();
                for item in array.as_array().expect("is_array checked").iter() {
                    items.push(self.values.read(item, address)?);
                }
                Ok(Arc::from(items))
            }
            _ => Ok(Arc::from(Vec::<SemanticExpression>::new())),
        }
    }

    fn parse_method(name: &str) -> Option<MethodKey> {
        let separator = name.rfind("::")?;
        let owner = ManagedTypeParser::parse_type_key(&name[..separator]);
        Some(MethodKey::new(owner, &name[separator + 2..]))
    }

    fn track(&mut self, statement: SemanticStatement) -> SemanticStatement {
        self.flat_statements.push(statement.clone());
        statement
    }

    fn wrap(statement: SemanticStatement) -> StructuredStatement {
        let evidence = statement.evidence.clone();
        StructuredStatement::Semantic {
            statement,
            evidence,
        }
    }
}

// ---------------------------------------------------------------------------
// LegacyStatementReader.Control.cs（同一 partial class 的控制分支部分）
// ---------------------------------------------------------------------------

impl LegacyStatementReader {
    fn read_if(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        let condition = self.read_value(statement, "condition", address)?;
        let then_body = self.read_nested(statement, "then_body")?;
        let otherwise = match statement.get("else_body") {
            Some(else_body)
                if else_body.is_array()
                    && else_body.as_array().expect("is_array checked").len() > 0 =>
            {
                Some(Box::new(self.read_block(else_body)?))
            }
            _ => None,
        };
        Ok(StructuredStatement::If {
            condition: Arc::new(condition),
            then: Box::new(then_body),
            otherwise,
            evidence,
        })
    }

    fn read_while(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        Ok(StructuredStatement::While {
            condition: Arc::new(self.read_value(statement, "condition", address)?),
            body: Box::new(self.read_nested(statement, "then_body")?),
            evidence,
        })
    }

    fn read_do_while(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        Ok(StructuredStatement::DoWhile {
            body: Box::new(self.read_nested(statement, "then_body")?),
            condition: Arc::new(self.read_value(statement, "condition", address)?),
            evidence,
        })
    }

    fn read_unsupported(
        &mut self,
        statement: &Value,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        let mnemonic =
            LegacyJson::optional_string(statement, "mnemonic").unwrap_or_else(|| "?".to_owned());
        let reason = LegacyJson::optional_string(statement, "reason")
            .unwrap_or_else(|| "未提供原因".to_owned());
        self.diagnostics.warn(
            "LEGACY_UNSUPPORTED",
            format!("旧 IR 含未支持指令 {mnemonic}：{reason}"),
            Some(address),
        );
        let unknown = SemanticExpression::new(
            SemanticExpressionKind::Unknown {
                reason: Arc::from(format!("{mnemonic}: {reason}").as_str()),
                address: Some(address),
            },
            TypeConstraint::unknown(evidence.clone()),
            evidence.clone(),
        );
        Ok(Self::wrap(self.track(SemanticStatement::new(
            SemanticStatementKind::Expression {
                value: Arc::new(unknown),
            },
            evidence,
        ))))
    }

    fn read_unknown_kind(
        &mut self,
        kind: &str,
        address: u64,
        evidence: EvidenceSet,
    ) -> Result<StructuredStatement, String> {
        self.diagnostics.warn(
            "LEGACY_STATEMENT_KIND",
            format!("未知旧 IR 语句：{kind}"),
            Some(address),
        );
        let unknown = SemanticExpression::new(
            SemanticExpressionKind::Unknown {
                reason: Arc::from(format!("未知旧 IR 语句：{kind}").as_str()),
                address: Some(address),
            },
            TypeConstraint::unknown(evidence.clone()),
            evidence.clone(),
        );
        Ok(Self::wrap(self.track(SemanticStatement::new(
            SemanticStatementKind::Expression {
                value: Arc::new(unknown),
            },
            evidence,
        ))))
    }

    fn read_nested(
        &mut self,
        statement: &Value,
        name: &str,
    ) -> Result<StructuredStatement, String> {
        match statement.get(name) {
            Some(nested) => self.read_block(nested),
            None => Ok(StructuredStatement::Block {
                statements: Arc::from(Vec::<StructuredStatement>::new()),
                evidence: EvidenceSet::empty(),
            }),
        }
    }
}
