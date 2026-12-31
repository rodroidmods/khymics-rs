//! Port of `Khymics.Decompiler/Compatibility/LegacyIrImporter.cs` (399 lines).
//!
//! 旧 Python IR（LiftedMethod JSON）导入器：解析 `name` / `declaring_type` /
//! 参数表 / 返回类型，用 `LegacyValueReader` + `LegacyStatementReader` 把语句
//! 读成结构化 AST，再双轨产出：
//! - `SemanticMethod`：无控制流时整棵摊平进 0 号块；有控制流时由内嵌的
//!   `LegacyCfgBuilder` 按标签预分配 + 结构化语句逐个下译（label/goto/if/
//!   while/do-while/break/continue、return/throw 截断当前块）成基本块图；
//! - `StructuredMethod`：结构化体本身，含 goto 时的 `StructuringFallback::Goto`。
//!
//! 错误面：C# 的 `InvalidDataException`（`不支持旧 IR schema {version}。`、
//! `输入不是 LiftedMethod IR：缺少 statements。` 以及 `LegacyJson` 的缺字段
//! 文案）以 `Err(String)` 传播；文件读入（`File.OpenRead` + `JsonDocument.Parse`）
//! 对应 `std::fs::read` + `serde_json::from_slice`，IO/解析错误转字符串文案。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticMethod, SemanticStatement, SemanticStatementKind,
};
use khymics_core::model::{DiagnosticBag, ManagedTypeParser, MethodKey};
use khymics_passes::structuring::structured_ast::{
    StructuredMethod, StructuredStatement, StructuringFallback,
};
use serde_json::Value;

use crate::compatibility::legacy_ir_import_result::LegacyIrImportResult;
use crate::compatibility::legacy_json::LegacyJson;
use crate::compatibility::legacy_statement_reader::LegacyStatementReader;
use crate::compatibility::legacy_value_reader::LegacyValueReader;

/// C# `public static class LegacyIrImporter`。
pub struct LegacyIrImporter;

impl LegacyIrImporter {
    /// C# `ImportFile(string path)`。
    pub fn import_file(path: &str) -> Result<LegacyIrImportResult, String> {
        // NOTE(port): 文件/进程缝 — C# `File.OpenRead` + `JsonDocument.Parse(stream)`；
        // 此处 std::fs::read + serde_json::from_slice，错误信息转字符串。
        let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
        let root: Value = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
        Self::import(&root)
    }

    /// C# `Import(JsonElement root)`。
    pub fn import(root: &Value) -> Result<LegacyIrImportResult, String> {
        let version = match root.get("schema_version") {
            Some(schema) => schema
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .expect("JsonElement.GetInt32 called on non-integer schema_version"),
            None => 0,
        };
        if version != 0 && version != 1 {
            return Err(format!("不支持旧 IR schema {version}。"));
        }

        let statements = match root.get("statements") {
            Some(statements) if statements.is_array() => statements,
            _ => return Err("输入不是 LiftedMethod IR：缺少 statements。".to_owned()),
        };

        let address = LegacyJson::optional_u_int64(root, "address").unwrap_or(0);
        let full_name = LegacyJson::required_string(root, "name")?;
        let declaring_name = LegacyJson::optional_string(root, "declaring_type")
            .unwrap_or_else(|| Self::owner_from(&full_name));
        let declaring_type = ManagedTypeParser::parse_type_key(&declaring_name);
        let method_name = Self::method_from(&full_name);
        let method = MethodKey::new(declaring_type.clone(), method_name);
        let is_static = match root.get("is_static") {
            Some(flag) => flag
                .as_bool()
                .expect("JsonElement.GetBoolean called on non-boolean is_static"),
            None => false,
        };
        let method_evidence = EvidenceSet::new([EvidenceRef::instruction(
            address,
            0,
            "legacy.method",
            "由旧 Python IR 导入",
        )]);

        let parameter_types = Self::read_strings(root, "parameter_types");
        let parameter_names = Self::read_strings(root, "parameter_names");
        let argument_count = LegacyJson::optional_int32(root, "argument_count")
            .unwrap_or_else(|| parameter_types.len().max(parameter_names.len()) as i32);
        let mut parameters: Vec<SemanticExpression> = Vec::new();
        for index in 0..argument_count {
            let type_name: Option<String> = if (index as usize) < parameter_types.len() {
                Some(parameter_types[index as usize].clone())
            } else {
                None
            };
            let name = if (index as usize) < parameter_names.len()
                && !parameter_names[index as usize].trim().is_empty()
            {
                parameter_names[index as usize].clone()
            } else {
                format!("arg{index}")
            };
            parameters.push(SemanticExpression::parameter(
                index,
                name,
                ManagedTypeParser::parse(type_name.as_deref(), Some(&method_evidence)),
                method_evidence.clone(),
            ));
        }
        let parameters: Arc<[SemanticExpression]> = Arc::from(parameters);

        let diagnostics = DiagnosticBag::new();
        let value_reader = LegacyValueReader::new(declaring_type.clone(), parameters.clone());
        let mut statement_reader =
            LegacyStatementReader::new(declaring_type, value_reader, diagnostics);
        let body = statement_reader.read_block(statements)?;
        let return_type_name =
            LegacyJson::optional_string(root, "return_type").unwrap_or_else(|| "void".to_owned());
        let return_type = ManagedTypeParser::parse(Some(&return_type_name), Some(&method_evidence));

        let mut semantic = SemanticMethod::new(
            method.clone(),
            is_static,
            return_type.clone(),
            parameters.clone(),
        );
        semantic.entry_block_id = 0;
        Self::populate_semantic_blocks(&mut semantic, &body);
        let diagnostic_items = statement_reader.diagnostics().items();
        for diagnostic in &diagnostic_items {
            semantic.diagnostics.add(diagnostic.clone());
        }

        let in_top_level = match &body {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_goto)
            }
            _ => false,
        };
        let fallback = if in_top_level {
            StructuringFallback::Goto
        } else {
            StructuringFallback::Structured
        };
        // NOTE(port): locals/edge_coverage 在 C# 是 init-only 面、此构造点不设
        //（默认 null），Rust 结构字面量里显式填 None 与之对应，不走
        // StructuredMethod::new（它会把 semantic.locals 回填）。
        let structured = StructuredMethod {
            method: method.clone(),
            is_static,
            return_type,
            parameters,
            body: Box::new(body),
            fallback,
            diagnostics: Arc::from(diagnostic_items),
            edge_coverage: None,
            locals: None,
        };
        Ok(LegacyIrImportResult::new(semantic, structured))
    }

    fn populate_semantic_blocks(semantic: &mut SemanticMethod, root: &StructuredStatement) {
        if !Self::has_control_flow(root) {
            let mut flat: Vec<SemanticStatement> = Vec::new();
            Self::collect_flat_semantics(root, &mut flat);
            semantic.add_block(SemanticBlock::new(0, Arc::from(flat)));
            return;
        }

        let mut builder = LegacyCfgBuilder::new();
        let mut label_blocks: HashMap<String, i32> = HashMap::new();
        Self::preallocate_labels(root, &mut builder, &mut label_blocks);
        let entry = builder.new_block();
        semantic.entry_block_id = entry;
        let _end = Self::lower_block(
            root,
            Some(entry),
            &mut builder,
            &mut label_blocks,
            None,
            None,
        );
        for block in builder.finish() {
            semantic.add_block(block);
        }
    }

    fn has_control_flow(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::has_control_flow)
            }
            StructuredStatement::Semantic { .. } => false,
            _ => true,
        }
    }

    fn collect_flat_semantics(statement: &StructuredStatement, flat: &mut Vec<SemanticStatement>) {
        match statement {
            StructuredStatement::Semantic {
                statement: leaf, ..
            } => flat.push(leaf.clone()),
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_flat_semantics(child, flat);
                }
            }
            _ => {}
        }
    }

    fn preallocate_labels(
        statement: &StructuredStatement,
        builder: &mut LegacyCfgBuilder,
        label_blocks: &mut HashMap<String, i32>,
    ) {
        match statement {
            StructuredStatement::Label { name, .. } => {
                if !label_blocks.contains_key(&**name) {
                    let id = builder.new_block();
                    label_blocks.insert((**name).to_owned(), id);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::preallocate_labels(child, builder, label_blocks);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::preallocate_labels(then, builder, label_blocks);
                if let Some(else_body) = otherwise {
                    Self::preallocate_labels(else_body, builder, label_blocks);
                }
            }
            StructuredStatement::While { body, .. } => {
                Self::preallocate_labels(body, builder, label_blocks);
            }
            StructuredStatement::DoWhile { body, .. } => {
                Self::preallocate_labels(body, builder, label_blocks);
            }
            _ => {}
        }
    }

    fn lower_block(
        block: &StructuredStatement,
        mut current: Option<i32>,
        builder: &mut LegacyCfgBuilder,
        label_blocks: &mut HashMap<String, i32>,
        break_target: Option<i32>,
        continue_target: Option<i32>,
    ) -> Option<i32> {
        if let StructuredStatement::Block { statements, .. } = block {
            for statement in statements.iter() {
                current = Self::lower_statement(
                    statement,
                    current,
                    builder,
                    label_blocks,
                    break_target,
                    continue_target,
                );
            }
        }
        current
    }

    fn lower_statement(
        statement: &StructuredStatement,
        current: Option<i32>,
        builder: &mut LegacyCfgBuilder,
        label_blocks: &mut HashMap<String, i32>,
        break_target: Option<i32>,
        continue_target: Option<i32>,
    ) -> Option<i32> {
        match statement {
            StructuredStatement::Label { name, evidence } => {
                let target = label_blocks[&**name];
                if let Some(open) = current {
                    builder.terminate(
                        open,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: target,
                            },
                            evidence.clone(),
                        ),
                    );
                }
                Some(target)
            }
            StructuredStatement::Semantic {
                statement: leaf, ..
            } => {
                let Some(open) = current else {
                    return None;
                };
                builder.add(open, leaf.clone());
                match leaf.kind {
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                        None
                    }
                    _ => Some(open),
                }
            }
            StructuredStatement::Block { .. } => Self::lower_block(
                statement,
                current,
                builder,
                label_blocks,
                break_target,
                continue_target,
            ),
            StructuredStatement::Goto {
                target_label,
                evidence,
            } => {
                let Some(open) = current else {
                    return None;
                };
                // C# TryGetValue 未命中时就地 NewBlock 并登记回字典（同一悬空
                // 标签后续 goto 复用同一块）。
                let target = if label_blocks.contains_key(&**target_label) {
                    label_blocks[&**target_label]
                } else {
                    let target = builder.new_block();
                    label_blocks.insert((**target_label).to_owned(), target);
                    target
                };
                builder.terminate(
                    open,
                    SemanticStatement::new(
                        SemanticStatementKind::Branch {
                            target_block: target,
                        },
                        evidence.clone(),
                    ),
                );
                None
            }
            StructuredStatement::Break { evidence } => {
                if let (Some(open), Some(target)) = (current, break_target) {
                    builder.terminate(
                        open,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: target,
                            },
                            evidence.clone(),
                        ),
                    );
                }
                None
            }
            StructuredStatement::Continue { evidence } => {
                if let (Some(open), Some(target)) = (current, continue_target) {
                    builder.terminate(
                        open,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: target,
                            },
                            evidence.clone(),
                        ),
                    );
                }
                None
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let Some(open) = current else {
                    return None;
                };
                let then_entry = builder.new_block();
                let merge_block = builder.new_block();
                let else_entry = if otherwise.is_some() {
                    builder.new_block()
                } else {
                    merge_block
                };
                builder.terminate(
                    open,
                    SemanticStatement::new(
                        SemanticStatementKind::ConditionalBranch {
                            condition: condition.clone(),
                            true_block: then_entry,
                            false_block: else_entry,
                        },
                        evidence.clone(),
                    ),
                );

                let then_end = Self::lower_block(
                    then,
                    Some(then_entry),
                    builder,
                    label_blocks,
                    break_target,
                    continue_target,
                );
                if let Some(open_then) = then_end {
                    builder.terminate(
                        open_then,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: merge_block,
                            },
                            evidence.clone(),
                        ),
                    );
                }

                if let Some(else_body) = otherwise {
                    let else_end = Self::lower_block(
                        else_body,
                        Some(else_entry),
                        builder,
                        label_blocks,
                        break_target,
                        continue_target,
                    );
                    if let Some(open_else) = else_end {
                        builder.terminate(
                            open_else,
                            SemanticStatement::new(
                                SemanticStatementKind::Branch {
                                    target_block: merge_block,
                                },
                                evidence.clone(),
                            ),
                        );
                    }
                }

                Some(merge_block)
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let Some(open) = current else {
                    return None;
                };
                let header = builder.new_block();
                let body_entry = builder.new_block();
                let exit = builder.new_block();
                builder.terminate(
                    open,
                    SemanticStatement::new(
                        SemanticStatementKind::Branch {
                            target_block: header,
                        },
                        evidence.clone(),
                    ),
                );
                builder.terminate(
                    header,
                    SemanticStatement::new(
                        SemanticStatementKind::ConditionalBranch {
                            condition: condition.clone(),
                            true_block: body_entry,
                            false_block: exit,
                        },
                        evidence.clone(),
                    ),
                );

                let body_end = Self::lower_block(
                    body,
                    Some(body_entry),
                    builder,
                    label_blocks,
                    Some(exit),
                    Some(header),
                );
                if let Some(open_body) = body_end {
                    builder.terminate(
                        open_body,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: header,
                            },
                            evidence.clone(),
                        ),
                    );
                }

                Some(exit)
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let Some(open) = current else {
                    return None;
                };
                let body_entry = builder.new_block();
                let latch = builder.new_block();
                let exit = builder.new_block();
                builder.terminate(
                    open,
                    SemanticStatement::new(
                        SemanticStatementKind::Branch {
                            target_block: body_entry,
                        },
                        evidence.clone(),
                    ),
                );

                let body_end = Self::lower_block(
                    body,
                    Some(body_entry),
                    builder,
                    label_blocks,
                    Some(exit),
                    Some(latch),
                );
                if let Some(open_body) = body_end {
                    builder.terminate(
                        open_body,
                        SemanticStatement::new(
                            SemanticStatementKind::Branch {
                                target_block: latch,
                            },
                            evidence.clone(),
                        ),
                    );
                }

                builder.terminate(
                    latch,
                    SemanticStatement::new(
                        SemanticStatementKind::ConditionalBranch {
                            condition: condition.clone(),
                            true_block: body_entry,
                            false_block: exit,
                        },
                        evidence.clone(),
                    ),
                );
                Some(exit)
            }
            _ => current,
        }
    }

    fn contains_goto(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(Self::contains_goto)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_goto(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|else_body| Self::contains_goto(else_body))
            }
            StructuredStatement::While { body, .. } => Self::contains_goto(body),
            StructuredStatement::DoWhile { body, .. } => Self::contains_goto(body),
            _ => false,
        }
    }

    fn read_strings(root: &Value, name: &str) -> Vec<String> {
        match root.get(name) {
            Some(array) if array.is_array() => array
                .as_array()
                .expect("is_array checked")
                .iter()
                .map(|item| match item.as_str() {
                    Some(s) => s.to_owned(),
                    None if item.is_null() => String::new(),
                    None => panic!("JsonElement.GetString called on non-string array item"),
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    fn owner_from(name: &str) -> String {
        match name.rfind("::") {
            None => "UnknownType".to_owned(),
            Some(separator) => name[..separator].to_owned(),
        }
    }

    fn method_from(name: &str) -> String {
        match name.rfind("::") {
            None => name.to_owned(),
            Some(separator) => name[separator + 2..].to_owned(),
        }
    }
}

/// C# `private sealed class LegacyCfgBuilder`。
struct LegacyCfgBuilder {
    blocks: Vec<Vec<SemanticStatement>>,
}

impl LegacyCfgBuilder {
    fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    fn new_block(&mut self) -> i32 {
        let id = self.blocks.len() as i32;
        self.blocks.push(Vec::new());
        id
    }

    fn add(&mut self, block_id: i32, statement: SemanticStatement) {
        self.blocks[block_id as usize].push(statement);
    }

    fn terminate(&mut self, block_id: i32, terminator: SemanticStatement) {
        self.blocks[block_id as usize].push(terminator);
    }

    fn finish(self) -> Vec<SemanticBlock> {
        self.blocks
            .into_iter()
            .enumerate()
            .map(|(id, statements)| SemanticBlock::new(id as i32, Arc::from(statements)))
            .collect()
    }
}
