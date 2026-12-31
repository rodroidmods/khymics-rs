//! Port of `Khymics.Decompiler/Metadata/AdaptiveMetadataCodec*.cs`.
//!
//! `AdaptiveMetadataCodec` reads the il2cpp metadata tables two ways:
//!
//! * **Exact** — `MetadataMemberReader` solves the per-version record layout
//!   (`段长 ÷ 条数 = 记录宽`) and every member is read straight out of it. This is
//!   the v29+ path and yields `EvidenceConfidence::Fact`.
//! * **Heuristic** — for v24–v28 the codec probes the columns
//!   (`DetectWidth`/`DetectTokenOffset`/`DetectSpanStart`/…). Every heuristic is a
//!   direct port, including its fallbacks and the `exact ? Fact : Candidate`
//!   confidence choice.
//!
//! The `[InlineArray]` attribute fallback for v29–v105 needs a slice of
//! `CustomAttributeCatalog`; only the `InlineArrayAttribute` decode is ported here
//! (see [`InlineArrayCatalog`]) because that is the sole consumer in this codec.

use std::collections::{HashMap, HashSet};

use khymics_core::evidence::{
    EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind, ProvenFact,
};

use super::BinaryImageError;
use super::fact_db::FactDb;
use super::fact_models::{FieldDefinition, MethodDefinition, TypeDefinition};
use super::global_metadata::GlobalMetadata;
use super::global_metadata_models::GlobalMetadataTable;
use super::metadata_blob_reader::MetadataBlobReader;
use super::metadata_codec::{IMetadataCodec, MetadataCodecLayout, MetadataTableLayout};
use super::metadata_member_reader;
use super::metadata_members::{DefinitionRange, MetadataMemberModel, MetadataMethodMember};

/// `ParameterTableLayout` (`AdaptiveMetadataCodec.Parameters.cs`).
#[derive(Clone, Copy, Debug)]
struct ParameterTableLayout {
    entry_size: i32,
    #[allow(dead_code)] // faithful layout mirror; not yet read
    token_offset: i32,
    type_offset: i32,
    type_width: i32,
    count: i32,
}

/// `MethodParameterColumns` (`AdaptiveMetadataCodec.Parameters.cs`).
#[derive(Clone, Copy, Debug)]
struct MethodParameterColumns {
    start_offset: i32,
    count_offset: i32,
}

/// `AdaptiveMetadataCodec`.
pub struct AdaptiveMetadataCodec<'a> {
    metadata: &'a GlobalMetadata,
    types: &'a GlobalMetadataTable,
    methods: &'a GlobalMetadataTable,
    fields: &'a GlobalMetadataTable,
    parameters: Option<&'a GlobalMetadataTable>,
    parameter_layout: Option<ParameterTableLayout>,
    parameter_columns: Option<MethodParameterColumns>,
    members: Option<MetadataMemberModel>,
    layout: MetadataCodecLayout,
    type_count: i32,
    method_count: i32,
    field_count: i32,
}

impl<'a> AdaptiveMetadataCodec<'a> {
    /// `AdaptiveMetadataCodec(GlobalMetadata)`.
    pub fn new(metadata: &'a GlobalMetadata) -> Result<Self, BinaryImageError> {
        let types = metadata.get_table("typeDefinitions")?;
        let methods = metadata.get_table("methods")?;
        let fields = metadata.get_table("fields")?;
        let parameters = metadata.try_get_table("parameters");

        let type_width = detect_width(metadata, types, 40, 160, 4)?;
        let method_width = detect_width(metadata, methods, 16, 80, 2)?;
        let field_width = detect_width(metadata, fields, 8, 24, 2)?;
        let type_count = count_table(types, type_width)?;
        let method_count = count_table(methods, method_width)?;
        let field_count = count_table(fields, field_width)?;

        let members = match metadata_member_reader::try_read(metadata) {
            Some(parsed)
                if parsed.types.len() as i32 == type_count
                    && parsed.methods.len() as i32 == method_count
                    && parsed.fields.len() as i32 == field_count =>
            {
                Some(parsed)
            }
            _ => None,
        };

        let type_token = detect_token_offset(metadata, types, type_width, 0x02)?;
        let method_token = detect_token_offset(metadata, methods, method_width, 0x06)?;
        let field_token = detect_token_offset(metadata, fields, field_width, 0x04)?;
        let method_start = detect_span_start(
            metadata,
            types,
            type_width,
            type_count,
            method_count,
            &[Some(0), Some(4), Some(8), Some(12), Some(16), type_token],
        )?;
        let field_start = detect_span_start(
            metadata,
            types,
            type_width,
            type_count,
            field_count,
            &[
                Some(0),
                Some(4),
                Some(8),
                Some(12),
                Some(16),
                type_token,
                method_start,
            ],
        )?;

        let declaring_type_offset =
            detect_likely_type_index(metadata, methods, method_width, type_count)?;
        let parameter_layout = if members.is_none() {
            detect_parameter_table(metadata, parameters)?
        } else {
            None
        };
        let parameter_columns = match &parameter_layout {
            Some(layout) => detect_method_parameter_columns(
                metadata,
                methods,
                method_width,
                method_count,
                layout.count,
            )?,
            None => None,
        };

        // MetadataMemberReader 已用「段长 ÷ 条数 = 记录宽」代数解出 v29–v39+（含紧凑 1/2 字节下标列与非 4 字节
        // 对齐列）的完整精确布局，置信度为 Fact；仅在旧版 v24–v28 回退到列启发式探测。
        let exact = members.is_some();
        let layout = MetadataCodecLayout::new(
            MetadataTableLayout::new(
                type_width,
                0,
                Some(4),
                type_token,
                None,
                method_start,
                field_start,
                if exact {
                    EvidenceConfidence::Fact
                } else {
                    confidence(&[type_token, method_start, field_start])
                },
            ),
            MetadataTableLayout::new(
                method_width,
                0,
                None,
                method_token,
                declaring_type_offset,
                None,
                None,
                if exact {
                    EvidenceConfidence::Fact
                } else {
                    confidence(&[method_token])
                },
            ),
            MetadataTableLayout::new(
                field_width,
                0,
                None,
                field_token,
                if field_width >= 8 { Some(4) } else { None },
                None,
                None,
                if exact {
                    EvidenceConfidence::Fact
                } else {
                    confidence(&[field_token])
                },
            ),
        );

        Ok(Self {
            metadata,
            types,
            methods,
            fields,
            parameters,
            parameter_layout,
            parameter_columns,
            members,
            layout,
            type_count,
            method_count,
            field_count,
        })
    }

    fn populate_fact_db_inner(&self, database: &mut FactDb) -> Result<(), BinaryImageError> {
        let type_count = self.type_count;
        let method_count = self.method_count;
        let field_count = self.field_count;

        let fallback = if self.members.is_none() {
            metadata_member_reader::try_read(self.metadata)
        } else {
            None
        };
        let members = self.members.as_ref().or(fallback.as_ref());

        // 类型形参的约束与 InlineArray 特性都按 populate 时拿到的 members 建（含 fallback），
        // 与 C# 在 PopulateFactDb 里就地构造 CustomAttributeCatalog 的顺序一致。
        let inline_array = match members {
            Some(model)
                if self.metadata.version() >= 29
                    && self.metadata.version() < 106
                    && self
                        .metadata
                        .try_get_table("attributeDataRange")
                        .map(|table| table.size > 0)
                        .unwrap_or(false) =>
            {
                InlineArrayCatalog::build(self.metadata, model)
            }
            _ => None,
        };

        let use_exact_members = match members {
            Some(model) => {
                model.types.len() as i32 == type_count
                    && model.methods.len() as i32 == method_count
                    && model.fields.len() as i32 == field_count
            }
            None => false,
        };

        let method_ranges: Vec<DefinitionRange> = if use_exact_members {
            members
                .map(|model| model.types.iter().map(|t| t.methods).collect())
                .unwrap_or_default()
        } else {
            build_ranges(
                self.metadata,
                self.types,
                self.layout.types.entry_size,
                type_count,
                self.layout.types.method_start_offset,
                method_count,
            )?
        };
        let field_ranges: Vec<DefinitionRange> = if use_exact_members {
            members
                .map(|model| model.types.iter().map(|t| t.fields).collect())
                .unwrap_or_default()
        } else {
            build_ranges(
                self.metadata,
                self.types,
                self.layout.types.entry_size,
                type_count,
                self.layout.types.field_start_offset,
                field_count,
            )?
        };
        let method_owners = owners(&method_ranges, method_count);

        let mut parents: Vec<Option<i32>> = vec![None; type_count.max(0) as usize];
        if use_exact_members {
            if let Some(model) = members {
                let mut owner_by_byval: HashMap<i32, i32> = HashMap::new();
                for ty in &model.types {
                    if ty.byval_type_index >= 0 {
                        owner_by_byval
                            .entry(ty.byval_type_index)
                            .or_insert(ty.index);
                    }
                }

                for index in 0..type_count {
                    let parent_type_index = model.types[index as usize].parent_type_index;
                    if parent_type_index >= 0 {
                        if let Some(&parent_def_index) = owner_by_byval.get(&parent_type_index) {
                            if parent_def_index != index {
                                parents[index as usize] = Some(parent_def_index);
                            }
                        }
                    }
                }
            }
        } else {
            parents = detect_parents(
                self.metadata,
                self.types,
                self.layout.types.entry_size,
                type_count,
                &[
                    Some(self.layout.types.name_index_offset),
                    self.layout.types.namespace_index_offset,
                    self.layout.types.token_offset,
                    self.layout.types.method_start_offset,
                    self.layout.types.field_start_offset,
                ],
            )?;
        }

        let field_owners = owners(&field_ranges, field_count);

        let mut member_methods: &[MetadataMethodMember] = &[];
        let mut declaring_types: indexmap::IndexMap<i32, i32> = indexmap::IndexMap::new();
        if let Some(model) = members {
            member_methods = &model.methods;
            declaring_types = model.declaring_types();
            for parameter in &model.generic_parameters {
                database.set_generic_parameter_position(parameter.index, parameter.number);
            }

            // 类型形参的约束（where T : Base, IFoo）：共享实现里对 T 的字段 / 虚调用按约束类的布局编出来。
            let parameters_by_index: HashMap<
                i32,
                &super::metadata_members::MetadataGenericParameter,
            > = model
                .generic_parameters
                .iter()
                .map(|parameter| (parameter.index, parameter))
                .collect();
            for container in &model.generic_containers {
                for position in 0..container.type_argument_count {
                    let Some(parameter) =
                        parameters_by_index.get(&(container.generic_parameter_start + position))
                    else {
                        continue;
                    };

                    database.set_generic_parameter_info(
                        parameter.index,
                        container.is_method != 0,
                        container.owner_index,
                        position,
                        parameter.name.clone(),
                    );

                    database.set_generic_parameter_flags(
                        container.is_method != 0,
                        container.owner_index,
                        position,
                        parameter.flags,
                    );

                    if parameter.constraints_count <= 0 {
                        continue;
                    }

                    let mut constraints: Vec<i32> = Vec::new();
                    for step in 0..parameter.constraints_count {
                        let slot = parameter.constraints_start as i64 + step as i64;
                        if slot >= 0 && (slot as usize) < model.generic_parameter_constraints.len()
                        {
                            constraints.push(model.generic_parameter_constraints[slot as usize]);
                        }
                    }
                    if !constraints.is_empty() {
                        database.add_generic_constraints(
                            container.is_method != 0,
                            container.owner_index,
                            parameter.name.clone(),
                            constraints.clone(),
                        );
                        // 语义层的类型形参键只按位置写（T、T1、T2…，见 TypeParameterKey），真名（TValueUxmlAttributeType）
                        // 在那里看不到：同一份约束再按容器内位置登记一次。键用 `#位置`，不和恰好叫 T1 的真名撞。
                        database.add_generic_constraints(
                            container.is_method != 0,
                            container.owner_index,
                            FactDb::positional_parameter_key(position),
                            constraints,
                        );
                    }
                }
            }
        }

        for index in 0..type_count {
            let member = members.and_then(|model| model.type_at(index));
            let name = if use_exact_members {
                member.map(|value| value.name.clone()).unwrap_or_default()
            } else {
                read_name(self.metadata, self.types, &self.layout.types, index)?
                    .unwrap_or_else(|| format!("<type_{index}>"))
            };
            let namespace = if use_exact_members {
                member
                    .map(|value| value.namespace.clone())
                    .unwrap_or_default()
            } else {
                read_string_index(
                    self.metadata,
                    self.types,
                    self.layout.types.entry_size,
                    index,
                    self.layout.types.namespace_index_offset,
                )?
                .unwrap_or_default()
            };
            let token = if use_exact_members {
                member.map(|value| value.token)
            } else {
                read_token(self.metadata, self.types, &self.layout.types, index)?
            };

            let mut inline_array_length: Option<i32> = None;
            if let (Some(value), Some(model)) = (member, members) {
                match model.inline_array_lengths.get(&value.byval_type_index) {
                    Some(&declared_inline_len) if declared_inline_len > 0 => {
                        inline_array_length = Some(declared_inline_len);
                    }
                    _ => {
                        if let Some(catalog) = &inline_array {
                            if value.is_value_type() && !value.is_enum() && value.fields.count >= 1
                            {
                                inline_array_length =
                                    catalog.inline_array_length(model, index, self.metadata);
                            }
                        }
                    }
                }
            }

            let mut type_definition = TypeDefinition::new(
                index,
                name,
                namespace,
                String::new(),
                token,
                parents.get(index as usize).copied().flatten(),
                method_ranges
                    .get(index as usize)
                    .copied()
                    .unwrap_or_default(),
                field_ranges
                    .get(index as usize)
                    .copied()
                    .unwrap_or_default(),
            );
            type_definition.declaring_type_index = declaring_types.get(&index).copied();
            type_definition.is_value_type_flag = member.map(|value| value.is_value_type());
            type_definition.parent_type_spec_index = member.and_then(|value| {
                if value.parent_type_index >= 0 {
                    Some(value.parent_type_index)
                } else {
                    None
                }
            });
            type_definition.is_interface_flag = member.map(|value| (value.flags & 0x20) != 0);
            type_definition.visibility = member.map(|value| (value.flags & 0x07) as i32);
            type_definition.vtable_methods =
                member.map(|value| value.vtable_methods).unwrap_or_default();
            type_definition.is_by_ref_like = if self.metadata.version() >= 29 {
                member.map(|value| value.is_by_ref_like_bit())
            } else {
                None
            };
            type_definition.inline_array_length = inline_array_length;
            type_definition.is_explicit_layout = member
                .map(|value| value.is_explicit_layout())
                .unwrap_or(false);
            type_definition.is_sequential_layout = member
                .map(|value| value.is_sequential_layout())
                .unwrap_or(false);
            type_definition.packing_size = member.map(|value| value.packing_size()).unwrap_or(0);
            type_definition.is_abstract = member
                .map(|value| (value.flags & 0x80) != 0)
                .unwrap_or(false);

            if let Ok(fact) = self.fact(
                type_definition,
                self.types,
                &self.layout.types,
                index,
                "metadata.type",
            ) {
                database.add_type_definition(fact);
            }
        }

        if let Some(model) = members {
            if !model.vtable_method_tokens.is_empty() {
                database.set_vtable_methods(
                    model.vtable_method_tokens.clone(),
                    self.metadata.version(),
                );
            }

            let evidence = EvidenceSet::new([EvidenceRef::new(
                EvidenceSourceKind::Metadata,
                EvidenceConfidence::Fact,
                "metadata.image",
                "typeDefinitions 属于 metadata 的 image 范围",
            )]);
            let _ = database.bind_type_assemblies_from_images(&model.images, &evidence);
        }

        let generic_arity: HashMap<i32, i32> = if use_exact_members {
            let mut arity = HashMap::new();
            if let Some(model) = members {
                for container in &model.generic_containers {
                    if container.is_method != 0
                        && container.owner_index >= 0
                        && container.owner_index < method_count
                        && container.type_argument_count > 0
                    {
                        arity.insert(container.owner_index, container.type_argument_count);
                    }
                }
            }
            arity
        } else {
            read_method_generic_arity(self.metadata, method_count)
        };

        for index in 0..method_count {
            let (range, type_indices, names) = if use_exact_members {
                let model = members.expect("exact members present");
                let method = &model.methods[index as usize];
                if method.parameter_count > 0
                    && method.parameter_start >= 0
                    && (method.parameter_start as i64 + method.parameter_count as i64)
                        <= model.parameters.len() as i64
                {
                    let mut parameter_types: Vec<i32> = Vec::new();
                    let mut parameter_names: Vec<String> = Vec::new();
                    for p_slot in 0..method.parameter_count {
                        let parameter =
                            &model.parameters[(method.parameter_start + p_slot) as usize];
                        parameter_types.push(parameter.type_index);
                        parameter_names.push(if parameter.name.is_empty() {
                            format!("arg{p_slot}")
                        } else {
                            parameter.name.clone()
                        });
                    }
                    (
                        DefinitionRange::new(method.parameter_start, method.parameter_count),
                        parameter_types,
                        parameter_names,
                    )
                } else {
                    (
                        DefinitionRange::new(method.parameter_start.max(0), 0),
                        Vec::new(),
                        Vec::new(),
                    )
                }
            } else {
                self.read_parameters(self.layout.methods.entry_size, index)?
            };

            // METHOD_ATTRIBUTE_STATIC = 0x0010，和外壳发射用的是同一位。
            let is_static = if (index as usize) < member_methods.len() {
                Some((member_methods[index as usize].flags & 0x0010) != 0)
            } else {
                None
            };
            // kInvalidIl2CppMethodSlot = 65535：非虚方法没有 vtable 下标。
            let slot = if (index as usize) < member_methods.len()
                && member_methods[index as usize].slot != u16::MAX
            {
                Some(member_methods[index as usize].slot)
            } else {
                None
            };

            let method_name = if use_exact_members {
                members
                    .map(|model| model.methods[index as usize].name.clone())
                    .unwrap_or_default()
            } else {
                read_name(self.metadata, self.methods, &self.layout.methods, index)?
                    .unwrap_or_else(|| format!("<method_{index}>"))
            };
            let method_token = if use_exact_members {
                members.map(|model| model.methods[index as usize].token)
            } else {
                read_token(self.metadata, self.methods, &self.layout.methods, index)?
            };
            let return_type_index = if (index as usize) < member_methods.len() {
                Some(member_methods[index as usize].return_type_index)
            } else {
                None
            };
            let access = if (index as usize) < member_methods.len() {
                Some((member_methods[index as usize].flags & 0x0007) as i32)
            } else {
                None
            };

            let mut method = MethodDefinition::new(
                index,
                method_name,
                method_owners.get(index as usize).copied().unwrap_or(-1),
                method_token,
                return_type_index,
                range,
                None,
            );
            method.is_static = is_static;
            method.parameter_type_indices = std::sync::Arc::from(type_indices);
            method.parameter_names = std::sync::Arc::from(names);
            method.slot = slot;
            method.generic_arity = generic_arity.get(&index).copied().unwrap_or(0);
            method.access = access;

            if let Ok(fact) = self.fact(
                method,
                self.methods,
                &self.layout.methods,
                index,
                "metadata.method",
            ) {
                database.add_method_definition(fact);
            }
        }

        for index in 0..field_count {
            let field = if use_exact_members {
                let model = members.expect("exact members present");
                let member = &model.fields[index as usize];
                FieldDefinition::new(
                    index,
                    member.name.clone(),
                    field_owners.get(index as usize).copied().unwrap_or(-1),
                    Some(member.token),
                    Some(member.type_index),
                    None,
                )
            } else {
                FieldDefinition::new(
                    index,
                    read_name(self.metadata, self.fields, &self.layout.fields, index)?
                        .unwrap_or_else(|| format!("<field_{index}>")),
                    field_owners.get(index as usize).copied().unwrap_or(-1),
                    read_token(self.metadata, self.fields, &self.layout.fields, index)?,
                    read_compact_index(
                        self.metadata,
                        self.fields,
                        self.layout.fields.entry_size,
                        index,
                        self.layout.fields.type_index_offset,
                        self.layout.fields.token_offset,
                    )?,
                    None,
                )
            };

            if let Ok(fact) = self.fact(
                field,
                self.fields,
                &self.layout.fields,
                index,
                "metadata.field",
            ) {
                database.add_field_definition(fact);
            }
        }

        Ok(())
    }

    fn read_parameters(
        &self,
        method_width: i32,
        index: i32,
    ) -> Result<(DefinitionRange, Vec<i32>, Vec<String>), BinaryImageError> {
        let (Some(parameter_layout), Some(parameter_columns), Some(parameters)) = (
            self.parameter_layout,
            self.parameter_columns,
            self.parameters,
        ) else {
            return Ok((DefinitionRange::new(0, 0), Vec::new(), Vec::new()));
        };

        let count = read_raw_uint16(
            self.metadata,
            self.methods,
            method_width,
            index,
            parameter_columns.count_offset,
        )? as i32;
        let start = read_raw_int32(
            self.metadata,
            self.methods,
            method_width,
            index,
            parameter_columns.start_offset,
        )?;
        if count == 0 || start < 0 || (start as i64 + count as i64) > parameter_layout.count as i64
        {
            return Ok((
                DefinitionRange::new(start.max(0), 0),
                Vec::new(),
                Vec::new(),
            ));
        }

        let mut types: Vec<i32> = Vec::with_capacity(count.max(0) as usize);
        let mut names: Vec<String> = Vec::with_capacity(count.max(0) as usize);
        for offset in 0..count {
            let slot = start + offset;
            types.push(read_parameter_type(
                self.metadata,
                parameters,
                parameter_layout,
                slot,
            )?);
            names.push(
                read_string_index(
                    self.metadata,
                    parameters,
                    parameter_layout.entry_size,
                    slot,
                    Some(0),
                )?
                .unwrap_or_else(|| format!("arg{offset}")),
            );
        }

        Ok((DefinitionRange::new(start, count), types, names))
    }

    #[allow(clippy::too_many_arguments)]
    fn fact<T>(
        &self,
        value: T,
        table: &GlobalMetadataTable,
        layout: &MetadataTableLayout,
        index: i32,
        rule: &str,
    ) -> Result<ProvenFact<T>, BinaryImageError> {
        if layout.entry_size < 0 {
            return Err(BinaryImageError::Overflow);
        }
        let product = index
            .checked_mul(layout.entry_size)
            .ok_or(BinaryImageError::Overflow)?;
        let sum = table
            .offset
            .checked_add(product)
            .ok_or(BinaryImageError::Overflow)?;
        if sum < 0 {
            return Err(BinaryImageError::Overflow);
        }
        let start = sum as u64;
        let end = start
            .checked_add(layout.entry_size as u64)
            .ok_or(BinaryImageError::Overflow)?;

        let mut reference = EvidenceRef::new(
            EvidenceSourceKind::Metadata,
            layout.confidence,
            rule,
            format!("metadata v{} 自适应 codec", self.version()),
        );
        reference.address_start = Some(start);
        reference.address_end = Some(end);

        Ok(ProvenFact::new(
            value,
            layout.confidence,
            EvidenceSet::new([reference]),
        ))
    }
}

impl<'a> IMetadataCodec for AdaptiveMetadataCodec<'a> {
    fn version(&self) -> i32 {
        self.metadata.version()
    }

    fn layout(&self) -> &MetadataCodecLayout {
        &self.layout
    }

    fn populate_fact_db(&self, database: &mut FactDb) {
        // `IMetadataCodec::populate_fact_db` cannot report failure; malformed
        // metadata leaves the already-inserted facts in place.
        let _ = self.populate_fact_db_inner(database);
    }
}

fn confidence(offsets: &[Option<i32>]) -> EvidenceConfidence {
    if offsets.iter().all(|offset| offset.is_some()) {
        EvidenceConfidence::Fact
    } else {
        EvidenceConfidence::Candidate
    }
}

fn count_table(table: &GlobalMetadataTable, width: i32) -> Result<i32, BinaryImageError> {
    if width <= 0 || table.size % width != 0 {
        return Err(BinaryImageError::invalid_data(format!(
            "metadata 表 {} 长度不能被条目宽度 {width} 整除。",
            table.name
        )));
    }
    Ok(table.size / width)
}

/// `AdaptiveMetadataCodec.DetectWidth`.
fn detect_width(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    minimum: i32,
    maximum: i32,
    step: i32,
) -> Result<i32, BinaryImageError> {
    if !table.extra_fields.is_empty()
        && table.extra_fields[0] > 0
        && table.size % table.extra_fields[0] == 0
    {
        let measured = table.size / table.extra_fields[0];
        if measured >= minimum && measured <= maximum {
            return Ok(measured);
        }
    }

    let mut candidates: Vec<i32> = Vec::new();
    let mut width = minimum;
    while width <= maximum {
        if table.size != 0 && table.size % width == 0 {
            let count = table.size / width;
            let probes = count.min(200);
            if probes >= count.min(8) {
                let mut valid = 0;
                for index in 0..probes {
                    let name_index = read_raw_int32(metadata, table, width, index, 0)?;
                    if is_metadata_name(metadata.string_at(name_index).as_deref()) {
                        valid += 1;
                    }
                }

                if valid == probes {
                    candidates.push(width);
                }
            }
        }
        width += step;
    }

    for candidate in &candidates {
        if detect_any_token_offset(metadata, table, *candidate)?.is_some() {
            return Ok(*candidate);
        }
    }

    match candidates.first() {
        Some(&fallback) => Ok(fallback),
        None => Err(BinaryImageError::invalid_data(format!(
            "无法确定 metadata 表 {} 的条目宽度。",
            table.name
        ))),
    }
}

/// `AdaptiveMetadataCodec.DetectTokenOffset`.
fn detect_token_offset(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    table_id: u8,
) -> Result<Option<i32>, BinaryImageError> {
    let count = count_table(table, width)?;
    let probes = count.min(512);
    if probes == 0 {
        return Ok(None);
    }

    let mut candidates: Vec<(i32, i32)> = Vec::new();
    let mut offset = 0;
    while offset + 4 <= width {
        let mut matches = 0;
        for index in 0..probes {
            let token = read_raw_int32(metadata, table, width, index, offset)? as u32;
            if (token >> 24) == table_id as u32 && (token & 0x00FF_FFFF) != 0 {
                matches += 1;
            }
        }

        if matches * 100 >= probes * 98 {
            candidates.push((offset, matches));
        }
        offset += 2;
    }

    let mut ranked = candidates;
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Ok(
        if ranked.len() == 1 || (ranked.len() > 1 && ranked[0].1 > ranked[1].1) {
            Some(ranked[0].0)
        } else {
            None
        },
    )
}

/// `AdaptiveMetadataCodec.DetectAnyTokenOffset`.
fn detect_any_token_offset(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
) -> Result<Option<i32>, BinaryImageError> {
    for table_id in [0x02u8, 0x04, 0x06] {
        if let Some(found) = detect_token_offset(metadata, table, width, table_id)? {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// `AdaptiveMetadataCodec.DetectSpanStart`.
fn detect_span_start(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    count: i32,
    target_count: i32,
    excluded: &[Option<i32>],
) -> Result<Option<i32>, BinaryImageError> {
    if target_count == 0 {
        return Ok(None);
    }

    let skip: HashSet<i32> = excluded.iter().filter_map(|value| *value).collect();
    let mut candidates: Vec<(i32, i32)> = Vec::new();
    let mut offset = 0;
    while offset + 4 <= width {
        if skip.contains(&offset) {
            offset += 2;
            continue;
        }

        let mut values: Vec<i32> = Vec::with_capacity(count.max(0) as usize);
        for index in 0..count {
            values.push(read_raw_int32(metadata, table, width, index, offset)?);
        }
        let present: Vec<i32> = values.iter().copied().filter(|value| *value >= 0).collect();
        if present.len() < 1.max(count / 4) as usize
            || values.iter().any(|value| *value < -1)
            || present.iter().any(|value| *value >= target_count)
            || !present.contains(&0)
        {
            offset += 2;
            continue;
        }

        let distinct = present.iter().copied().collect::<HashSet<i32>>().len() as i32;
        let reach = *present.iter().max().unwrap_or(&0);
        if (reach as i64) < target_count as i64 * 9 / 10 {
            offset += 2;
            continue;
        }
        let score = distinct * 4 + ((100i64 * reach as i64 / target_count as i64) as i32);
        candidates.push((offset, score));
        offset += 2;
    }

    let mut ranked = candidates;
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Ok(
        if ranked.len() == 1 || (ranked.len() > 1 && ranked[0].1 > ranked[1].1) {
            Some(ranked[0].0)
        } else {
            None
        },
    )
}

/// `AdaptiveMetadataCodec.DetectParents`.
fn detect_parents(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    count: i32,
    excluded: &[Option<i32>],
) -> Result<Vec<Option<i32>>, BinaryImageError> {
    let mut parents: Vec<Option<i32>> = vec![None; count.max(0) as usize];
    if count == 0 {
        return Ok(parents);
    }

    let skip: HashSet<i32> = excluded.iter().filter_map(|value| *value).collect();
    let mut columns: indexmap::IndexMap<i32, Vec<i32>> = indexmap::IndexMap::new();
    let mut offset = 0;
    while offset + 4 <= width {
        if skip.contains(&offset) {
            offset += 2;
            continue;
        }

        let mut values: Vec<i32> = Vec::with_capacity(count as usize);
        for index in 0..count {
            values.push(read_raw_int32(metadata, table, width, index, offset)?);
        }
        columns.insert(offset, values);
        offset += 2;
    }

    let mut best = 0;
    for (&self_offset, self_values) in &columns {
        if self_values.iter().copied().collect::<HashSet<i32>>().len() as i32 != count {
            continue;
        }

        let mut owner_by_value: HashMap<i32, i32> = HashMap::with_capacity(count as usize);
        for index in 0..count {
            owner_by_value.insert(self_values[index as usize], index);
        }

        for (&column_offset, values) in &columns {
            if column_offset == self_offset {
                continue;
            }

            let mut links: Vec<Option<i32>> = vec![None; count as usize];
            let mut linked = 0;
            let mut absent = 0;
            for index in 0..count {
                match owner_by_value.get(&values[index as usize]) {
                    Some(&owner) if owner != index => {
                        links[index as usize] = Some(owner);
                        linked += 1;
                    }
                    _ => {
                        if values[index as usize] == -1 {
                            // 基类缺失只有 System.Object 与接口两种情况，数量必然很少。
                            absent += 1;
                        }
                    }
                }
            }

            if linked <= best || linked < count / 2 || absent > count / 4 || has_cycle(&links) {
                continue;
            }

            best = linked;
            parents = links;
        }
    }

    Ok(parents)
}

/// `AdaptiveMetadataCodec.HasCycle`.
fn has_cycle(links: &[Option<i32>]) -> bool {
    // 0 未访问、1 在当前链上、2 已确认无环
    let mut state = vec![0u8; links.len()];
    let mut path: Vec<i32> = Vec::new();
    for start in 0..links.len() {
        if state[start] != 0 {
            continue;
        }

        path.clear();
        let mut current = Some(start as i32);
        while let Some(node) = current {
            let slot = node as usize;
            if slot >= state.len() || state[slot] != 0 {
                break;
            }
            state[slot] = 1;
            path.push(node);
            current = links[slot];
        }

        if let Some(repeated) = current {
            let slot = repeated as usize;
            if slot < state.len() && state[slot] == 1 {
                return true;
            }
        }

        for node in &path {
            state[*node as usize] = 2;
        }
    }

    false
}

/// `AdaptiveMetadataCodec.BuildRanges`.
fn build_ranges(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    count: i32,
    start_offset: Option<i32>,
    target_count: i32,
) -> Result<Vec<DefinitionRange>, BinaryImageError> {
    let mut result = vec![DefinitionRange::new(0, 0); count.max(0) as usize];
    let Some(start_offset) = start_offset else {
        return Ok(result);
    };

    let data = metadata.get_table_slice(&table.name)?;
    let mut starts: Vec<i32> = vec![0; count.max(0) as usize];
    for index in 0..count {
        let at = index as i64 * width as i64 + start_offset as i64;
        let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
        let end = at.checked_add(4).ok_or(BinaryImageError::Overflow)?;
        let bytes = data
            .get(at..end)
            .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
        starts[index as usize] = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }

    let mut ordered: Vec<i32> = starts
        .iter()
        .copied()
        .filter(|value| *value >= 0 && *value < target_count)
        .collect::<HashSet<i32>>()
        .into_iter()
        .collect();
    ordered.sort_unstable();
    for index in 0..count {
        let start = starts[index as usize];
        if start < 0 || start >= target_count {
            continue;
        }

        let next = ordered
            .iter()
            .copied()
            .find(|value| *value > start)
            .unwrap_or(target_count);
        result[index as usize] = DefinitionRange::new(start, 0.max(next - start));
    }

    Ok(result)
}

/// `AdaptiveMetadataCodec.Owners`.
fn owners(ranges: &[DefinitionRange], total: i32) -> Vec<i32> {
    let mut result = vec![-1; total.max(0) as usize];
    for (owner, range) in ranges.iter().enumerate() {
        if range.count <= 0 {
            continue;
        }
        let start = range.start.max(0);
        let end = range.start.saturating_add(range.count);
        let mut index = start;
        while index < end && index < total {
            if index >= 0 {
                result[index as usize] = owner as i32;
            }
            index += 1;
        }
    }
    result
}

/// `AdaptiveMetadataCodec.DetectLikelyTypeIndex`.
fn detect_likely_type_index(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    type_count: i32,
) -> Result<Option<i32>, BinaryImageError> {
    if type_count == 0 || width < 8 {
        return Ok(None);
    }

    let count = count_table(table, width)?;
    let mut offset = 4;
    while offset + 4 <= width {
        let mut valid = true;
        for index in 0..count.min(256) {
            let value = read_raw_int32(metadata, table, width, index, offset)?;
            if value < -1 || value >= type_count {
                valid = false;
                break;
            }
        }

        if valid {
            return Ok(Some(offset));
        }
        offset += 2;
    }

    Ok(None)
}

/// `AdaptiveMetadataCodec.Parameters.DetectParameterTable`.
fn detect_parameter_table(
    metadata: &GlobalMetadata,
    parameters: Option<&GlobalMetadataTable>,
) -> Result<Option<ParameterTableLayout>, BinaryImageError> {
    let Some(parameters) = parameters else {
        return Ok(None);
    };
    if parameters.size == 0 {
        return Ok(None);
    }

    for width in entry_widths(parameters, 8, 16) {
        let count = parameters.size / width;
        let probes = count.min(512);
        let mut names: Vec<Option<String>> = Vec::with_capacity(probes.max(0) as usize);
        for index in 0..probes {
            names.push(read_string_index(
                metadata,
                parameters,
                width,
                index,
                Some(0),
            )?);
        }

        // 形参名允许是空的：il2cpp 对编译器生成的参数不一定存名字。一个都不容错的话，
        // 几个空名就会把整张表判废，全库方法就都没有形参类型可用了——实参定型、
        // bool/枚举转换全都跟着失效。
        //
        // 但真读到名字列时，多数条目该是 `value`、`id` 这样的标识符。非空却不合法说明
        // 列位置错了；全空或大半是空同样说明这一列不是名字（比如撞在了某个索引列上）。
        let non_empty = names
            .iter()
            .filter(|name| name.as_deref().is_some_and(|value| !value.is_empty()))
            .count() as i32;
        if names.iter().any(|name| {
            name.as_deref()
                .is_some_and(|value| !value.is_empty() && !is_metadata_name(Some(value)))
        }) || non_empty * 2 <= probes
        {
            continue;
        }

        let Some(token) = detect_token_offset(metadata, parameters, width, 0x08)? else {
            continue;
        };
        if token < 4 {
            continue;
        }

        // 名字占 [0,4)，token 占 [token,token+4)；类型索引就是剩下那一段（1/2/4 字节）。
        let type_offset = if token == 4 { 8 } else { 4 };
        let type_width = if token == 4 { width - 8 } else { token - 4 };
        if matches!(type_width, 1 | 2 | 4) {
            return Ok(Some(ParameterTableLayout {
                entry_size: width,
                token_offset: token,
                type_offset,
                type_width,
                count,
            }));
        }
    }

    Ok(None)
}

/// `AdaptiveMetadataCodec.Parameters.DetectMethodParameterColumns`.
fn detect_method_parameter_columns(
    metadata: &GlobalMetadata,
    methods: &GlobalMetadataTable,
    method_width: i32,
    method_count: i32,
    parameter_count: i32,
) -> Result<Option<MethodParameterColumns>, BinaryImageError> {
    if parameter_count == 0 || method_count == 0 {
        return Ok(None);
    }

    let mut matches: Vec<MethodParameterColumns> = Vec::new();
    let mut start = 0;
    while start + 4 <= method_width {
        let mut counts = 0;
        while counts + 2 <= method_width {
            if counts >= start && counts < start + 4 {
                counts += 2;
                continue;
            }

            if tiles_the_parameter_table(
                metadata,
                methods,
                method_width,
                method_count,
                parameter_count,
                start,
                counts,
            )? {
                matches.push(MethodParameterColumns {
                    start_offset: start,
                    count_offset: counts,
                });
            }
            counts += 2;
        }
        start += 2;
    }

    Ok(if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    })
}

/// `AdaptiveMetadataCodec.Parameters.TilesTheParameterTable`.
#[allow(clippy::too_many_arguments)]
fn tiles_the_parameter_table(
    metadata: &GlobalMetadata,
    methods: &GlobalMetadataTable,
    method_width: i32,
    method_count: i32,
    parameter_count: i32,
    start_offset: i32,
    count_offset: i32,
) -> Result<bool, BinaryImageError> {
    let mut cursor = 0;
    for index in 0..method_count {
        let count = read_raw_uint16(metadata, methods, method_width, index, count_offset)? as i32;
        if count == 0 {
            continue;
        }

        if count > 512
            || read_raw_int32(metadata, methods, method_width, index, start_offset)? != cursor
        {
            return Ok(false);
        }

        cursor += count;
    }

    Ok(cursor == parameter_count)
}

fn read_parameter_type(
    metadata: &GlobalMetadata,
    parameters: &GlobalMetadataTable,
    layout: ParameterTableLayout,
    index: i32,
) -> Result<i32, BinaryImageError> {
    if layout.type_width == 1 {
        let at = parameters.offset as i64
            + index as i64 * layout.entry_size as i64
            + layout.type_offset as i64;
        let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
        let value = *metadata
            .data()
            .get(at)
            .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
        return Ok(if value == u8::MAX { -1 } else { value as i32 });
    }

    if layout.type_width == 2 {
        let value = read_raw_uint16(
            metadata,
            parameters,
            layout.entry_size,
            index,
            layout.type_offset,
        )?;
        return Ok(if value == u16::MAX { -1 } else { value as i32 });
    }

    read_raw_int32(
        metadata,
        parameters,
        layout.entry_size,
        index,
        layout.type_offset,
    )
}

/// `AdaptiveMetadataCodec.Parameters.EntryWidths`.
fn entry_widths(table: &GlobalMetadataTable, minimum: i32, maximum: i32) -> Vec<i32> {
    if !table.extra_fields.is_empty()
        && table.extra_fields[0] > 0
        && table.size % table.extra_fields[0] == 0
    {
        let measured = table.size / table.extra_fields[0];
        if measured >= minimum && measured <= maximum {
            return vec![measured];
        }
    }

    let mut widths: Vec<i32> = Vec::new();
    let mut width = minimum;
    while width <= maximum {
        if table.size % width == 0 {
            widths.push(width);
        }
        width += 2;
    }
    widths
}

/// `AdaptiveMetadataCodec.GenericContainers.ReadMethodGenericArity`.
fn read_method_generic_arity(metadata: &GlobalMetadata, method_count: i32) -> HashMap<i32, i32> {
    const GENERIC_CONTAINER_SIZE: i32 = 16;
    const MAXIMUM_TYPE_ARGUMENT_COUNT: i32 = 64;

    let mut result: HashMap<i32, i32> = HashMap::new();
    let Some(table) = metadata.try_get_table("genericContainers") else {
        return result;
    };
    if table.size <= 0 {
        return result;
    }

    let declared_count = if !table.extra_fields.is_empty() && table.extra_fields[0] > 0 {
        table.extra_fields[0]
    } else {
        0
    };
    let entry_size: i32;
    let compact_v106: bool;
    if declared_count > 0 && table.size % declared_count == 0 {
        entry_size = table.size / declared_count;
        compact_v106 = metadata.version() >= 106 || matches!(entry_size, 8 | 9 | 11);
        let invalid_entry = if compact_v106 {
            !matches!(entry_size, 8 | 9 | 11)
        } else {
            entry_size != GENERIC_CONTAINER_SIZE
        };
        if invalid_entry {
            return result;
        }
    } else if metadata.version() >= 106 {
        let gp_count = metadata
            .try_get_table("genericParameters")
            .filter(|gp_table| !gp_table.extra_fields.is_empty())
            .map(|gp_table| gp_table.extra_fields[0])
            .unwrap_or(0);
        let gp_size = if gp_count <= 0 {
            4
        } else if gp_count <= u8::MAX as i32 {
            1
        } else if gp_count <= u16::MAX as i32 {
            2
        } else {
            4
        };
        entry_size = 7 + gp_size;
        compact_v106 = true;
        if table.size % entry_size != 0 {
            return result;
        }
    } else {
        entry_size = GENERIC_CONTAINER_SIZE;
        compact_v106 = false;
        if table.size % entry_size != 0 {
            return result;
        }
    }

    let count = table.size / entry_size;
    let data = metadata.data();
    for index in 0..count {
        let at = table.offset as i64 + index as i64 * entry_size as i64;
        let at = match usize::try_from(at) {
            Ok(value) => value,
            Err(_) => return HashMap::new(),
        };
        let owner = read_i32_at(data, at);
        let argument_count = if compact_v106 {
            read_u16_at(data, at + 4) as i32
        } else {
            read_i32_at(data, at + 4)
        };
        let is_method = if compact_v106 {
            *data.get(at + 6).unwrap_or(&0) as i32
        } else {
            read_i32_at(data, at + 8)
        };

        // 列顺序对不上时这三个值几乎不可能同时落在合理范围里：is_method 是个标志位，
        // type_argc 是个小正数，owner 是张表里的下标。有一条不合就整张表不认——宁可
        // 没有 arity，也不能按错的列给出一个假的。
        if !matches!(is_method, 0 | 1)
            || !(1..=MAXIMUM_TYPE_ARGUMENT_COUNT).contains(&argument_count)
            || owner < 0
            || (is_method == 1 && owner >= method_count)
        {
            return HashMap::new();
        }

        if is_method == 1 {
            result.insert(owner, argument_count);
        }
    }

    result
}

fn read_i32_at(data: &[u8], at: usize) -> i32 {
    match data.get(at..at.saturating_add(4)) {
        Some(bytes) => i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        None => 0,
    }
}

fn read_u16_at(data: &[u8], at: usize) -> u16 {
    match data.get(at..at.saturating_add(2)) {
        Some(bytes) => u16::from_le_bytes([bytes[0], bytes[1]]),
        None => 0,
    }
}

fn read_raw_int32(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    index: i32,
    offset: i32,
) -> Result<i32, BinaryImageError> {
    let at = table.offset as i64 + index as i64 * width as i64 + offset as i64;
    let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
    let end = at.checked_add(4).ok_or(BinaryImageError::Overflow)?;
    let bytes = metadata
        .data()
        .get(at..end)
        .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
    Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_raw_uint16(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    index: i32,
    offset: i32,
) -> Result<u16, BinaryImageError> {
    let at = table.offset as i64 + index as i64 * width as i64 + offset as i64;
    let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
    let end = at.checked_add(2).ok_or(BinaryImageError::Overflow)?;
    let bytes = metadata
        .data()
        .get(at..end)
        .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// `AdaptiveMetadataCodec.IsMetadataName`.
fn is_metadata_name(value: Option<&str>) -> bool {
    match value {
        Some(value) => {
            !value.is_empty()
                && value.encode_utf16().count() <= 1024
                && !value.chars().any(char::is_control)
        }
        None => false,
    }
}

fn read_name(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    layout: &MetadataTableLayout,
    index: i32,
) -> Result<Option<String>, BinaryImageError> {
    read_string_index(
        metadata,
        table,
        layout.entry_size,
        index,
        Some(layout.name_index_offset),
    )
}

fn read_string_index(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    index: i32,
    offset: Option<i32>,
) -> Result<Option<String>, BinaryImageError> {
    match read_int32(metadata, table, width, index, offset)? {
        Some(string_index) => Ok(metadata.string_at(string_index)),
        None => Ok(None),
    }
}

fn read_token(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    layout: &MetadataTableLayout,
    index: i32,
) -> Result<Option<u32>, BinaryImageError> {
    Ok(read_int32(
        metadata,
        table,
        layout.entry_size,
        index,
        layout.token_offset,
    )?
    .map(|value| value as u32))
}

fn read_int32(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    index: i32,
    field_offset: Option<i32>,
) -> Result<Option<i32>, BinaryImageError> {
    let Some(field_offset) = field_offset else {
        return Ok(None);
    };
    if field_offset < 0 || field_offset + 4 > width {
        return Ok(None);
    }

    let at = table.offset as i64 + index as i64 * width as i64 + field_offset as i64;
    let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
    let end = at.checked_add(4).ok_or(BinaryImageError::Overflow)?;
    let bytes = metadata
        .data()
        .get(at..end)
        .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
    Ok(Some(i32::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3],
    ])))
}

fn read_compact_index(
    metadata: &GlobalMetadata,
    table: &GlobalMetadataTable,
    width: i32,
    index: i32,
    field_offset: Option<i32>,
    next_field_offset: Option<i32>,
) -> Result<Option<i32>, BinaryImageError> {
    let Some(field_offset) = field_offset else {
        return Ok(None);
    };
    if field_offset < 0 {
        return Ok(None);
    }

    let available = next_field_offset.unwrap_or(width) - field_offset;
    let at = table.offset as i64 + index as i64 * width as i64 + field_offset as i64;
    let at = usize::try_from(at).map_err(|_| BinaryImageError::Overflow)?;
    let data = metadata.data();
    if available >= 4 && field_offset + 4 <= width {
        let bytes = data
            .get(at..at.saturating_add(4))
            .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
        return Ok(Some(i32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])));
    }

    if available >= 2 && field_offset + 2 <= width {
        let bytes = data
            .get(at..at.saturating_add(2))
            .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
        let value = u16::from_le_bytes([bytes[0], bytes[1]]);
        return Ok(Some(if value == u16::MAX { -1 } else { value as i32 }));
    }

    if available >= 1 && field_offset + 1 <= width {
        let value = *data
            .get(at)
            .ok_or_else(|| BinaryImageError::invalid_data("metadata 记录越界。"))?;
        return Ok(Some(if value == u8::MAX { -1 } else { value as i32 }));
    }

    Ok(None)
}

/// Minimal `CustomAttributeCatalog` slice: decodes only `[InlineArrayAttribute]`
/// for the v29–v105 `attributeDataRange`/`attributeData` layout.
struct InlineArrayCatalog {
    type_to_image: HashMap<i32, i32>,
    byval_to_def: HashMap<i32, i32>,
    ranges: HashMap<(i32, u32), (i32, i32)>,
    data_offset: usize,
}

/// A decoded custom-attribute value, narrowed to what `TryAsInt32` accepts.
#[derive(Clone, Copy, Debug)]
enum AttrValue {
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    #[allow(dead_code)]
    // payload kept for faithful mirroring; read as i64 via as_i32 arms elsewhere
    U64(u64),
    Other,
}

impl AttrValue {
    fn as_i32(&self) -> Option<i32> {
        match *self {
            AttrValue::I8(value) => Some(value as i32),
            AttrValue::U8(value) => Some(value as i32),
            AttrValue::I16(value) => Some(value as i32),
            AttrValue::U16(value) => Some(value as i32),
            AttrValue::I32(value) => Some(value),
            AttrValue::U32(value) if value <= i32::MAX as u32 => Some(value as i32),
            AttrValue::I64(value) if value >= i32::MIN as i64 && value <= i32::MAX as i64 => {
                Some(value as i32)
            }
            _ => None,
        }
    }
}

struct DecodedAttribute {
    namespace: String,
    name: String,
    ctor_args: Vec<AttrValue>,
}

impl InlineArrayCatalog {
    fn build(metadata: &GlobalMetadata, model: &MetadataMemberModel) -> Option<Self> {
        let ranges_slice = metadata.get_table_slice("attributeDataRange").ok()?;
        let data_slice = metadata.get_table_slice("attributeData").ok()?;
        let data_offset = metadata.get_table("attributeData").ok()?.offset as usize;

        let total_entries = (ranges_slice.len() / 8) as i64;
        let mut ranges: HashMap<(i32, u32), (i32, i32)> = HashMap::new();
        for image in &model.images {
            if image.custom_attribute_start < 0 || image.custom_attribute_count <= 0 {
                continue;
            }

            let end_index = ((image.custom_attribute_start as i64)
                + image.custom_attribute_count as i64)
                .min(total_entries);
            let mut index = image.custom_attribute_start as i64;
            while index < end_index {
                let base = (index as usize) * 8;
                let Some(head) = ranges_slice.get(base..base + 8) else {
                    break;
                };
                let token = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
                let start = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as i32;
                let end = if index + 1 < total_entries {
                    let next_base = ((index as usize) + 1) * 8;
                    match ranges_slice.get(next_base + 4..next_base + 8) {
                        Some(bytes) => {
                            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i32
                        }
                        None => data_slice.len() as i32,
                    }
                } else {
                    data_slice.len() as i32
                };
                if start >= 0 && end <= data_slice.len() as i32 && start < end {
                    ranges.entry((image.index, token)).or_insert((start, end));
                }
                index += 1;
            }
        }

        let mut type_to_image: HashMap<i32, i32> = HashMap::new();
        for image in &model.images {
            let mut t = image.type_start;
            while t < image.type_start.saturating_add(image.type_count)
                && (t as usize) < model.types.len()
            {
                if t >= 0 {
                    type_to_image.insert(t, image.index);
                }
                t += 1;
            }
        }

        let mut byval_to_def: HashMap<i32, i32> = HashMap::new();
        for ty in &model.types {
            if ty.byval_type_index >= 0 {
                byval_to_def.entry(ty.byval_type_index).or_insert(ty.index);
            }
        }

        Some(Self {
            type_to_image,
            byval_to_def,
            ranges,
            data_offset,
        })
    }

    fn inline_array_length(
        &self,
        model: &MetadataMemberModel,
        index: i32,
        metadata: &GlobalMetadata,
    ) -> Option<i32> {
        let type_definition = model.type_at(index)?;
        let image = *self.type_to_image.get(&index)?;
        let (start, end) = *self.ranges.get(&(image, type_definition.token))?;
        let data = metadata.data();
        let absolute_start = self.data_offset.checked_add(start as usize)?;
        let absolute_end = self.data_offset.checked_add(end as usize)?;
        let blob = data.get(absolute_start..absolute_end)?;
        self.decode_inline_array(model, blob)
    }

    fn decode_inline_array(&self, model: &MetadataMemberModel, blob: &[u8]) -> Option<i32> {
        for attribute in self.decode_v29_blob(model, blob) {
            if attribute.namespace == "System.Runtime.CompilerServices"
                && attribute.name == "InlineArrayAttribute"
            {
                if let Some(first) = attribute.ctor_args.first() {
                    if let Some(length) = first.as_i32() {
                        if length > 0 {
                            return Some(length);
                        }
                    }
                }
                return None;
            }
        }
        None
    }

    fn decode_v29_blob(&self, model: &MetadataMemberModel, blob: &[u8]) -> Vec<DecodedAttribute> {
        let mut position = 0usize;
        let Some(count) = read_compressed_u32(blob, &mut position) else {
            return Vec::new();
        };
        if count == 0 || count > 4096 || (position as i64) + (count as i64) * 4 > blob.len() as i64
        {
            return Vec::new();
        }

        let mut ctors: Vec<i32> = Vec::with_capacity(count as usize);
        for i in 0..count {
            let at = position + (i as usize) * 4;
            match blob.get(at..at + 4) {
                Some(bytes) => {
                    ctors.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i32)
                }
                None => ctors.push(-1),
            }
        }
        position += count as usize * 4;

        let mut result: Vec<DecodedAttribute> = Vec::new();
        let mut blob_aligned = true;
        for i in 0..count {
            let ctor = ctors[i as usize];
            let attr_type = if ctor >= 0 && (ctor as usize) < model.methods.len() {
                model.type_at(model.methods[ctor as usize].declaring_type_index)
            } else {
                None
            };

            let mut ctor_args: Vec<AttrValue> = Vec::new();
            if blob_aligned && position < blob.len() {
                match self.try_decode_attribute_arguments(model, blob, &mut position) {
                    Some(args) => ctor_args = args,
                    None => blob_aligned = false,
                }
            }

            if let Some(attr_type) = attr_type {
                result.push(DecodedAttribute {
                    namespace: attr_type.namespace.clone(),
                    name: attr_type.name.clone(),
                    ctor_args,
                });
            }
        }

        result
    }

    fn try_decode_attribute_arguments(
        &self,
        model: &MetadataMemberModel,
        blob: &[u8],
        position: &mut usize,
    ) -> Option<Vec<AttrValue>> {
        let ctor_arg_count = read_compressed_u32(blob, position)?;
        let field_arg_count = read_compressed_u32(blob, position)?;
        let prop_arg_count = read_compressed_u32(blob, position)?;
        if ctor_arg_count > 256 || field_arg_count > 256 || prop_arg_count > 256 {
            return None;
        }

        let mut ctor_args: Vec<AttrValue> = Vec::with_capacity(ctor_arg_count as usize);
        for _ in 0..ctor_arg_count {
            ctor_args.push(self.try_read_attribute_value(model, blob, position, 0)?);
        }

        for _ in 0..field_arg_count {
            let _value = self.try_read_attribute_value(model, blob, position, 0)?;
            let raw_field_index = read_compressed_i32(blob, position)?;
            if raw_field_index < 0 {
                let _declaring = read_compressed_u32(blob, position)?;
            }
        }

        for _ in 0..prop_arg_count {
            let _value = self.try_read_attribute_value(model, blob, position, 0)?;
            let raw_prop_index = read_compressed_i32(blob, position)?;
            if raw_prop_index < 0 {
                let _declaring = read_compressed_u32(blob, position)?;
            }
        }

        Some(ctor_args)
    }

    fn try_read_attribute_value(
        &self,
        model: &MetadataMemberModel,
        blob: &[u8],
        position: &mut usize,
        depth: i32,
    ) -> Option<AttrValue> {
        if depth > 8 {
            return None;
        }
        let element_type = self.try_read_encoded_type_enum(model, blob, position)?;
        self.try_read_constant_by_type_enum(model, blob, position, element_type, depth)
    }

    fn try_read_encoded_type_enum(
        &self,
        model: &MetadataMemberModel,
        blob: &[u8],
        position: &mut usize,
    ) -> Option<u8> {
        let raw = *blob.get(*position)?;
        *position += 1;
        if raw == 0x55 {
            let enum_type_index = read_compressed_i32(blob, position)?;
            Some(self.resolve_enum_underlying_type_enum(model, enum_type_index))
        } else {
            Some(raw)
        }
    }

    fn try_read_constant_by_type_enum(
        &self,
        model: &MetadataMemberModel,
        blob: &[u8],
        position: &mut usize,
        type_enum: u8,
        depth: i32,
    ) -> Option<AttrValue> {
        if depth > 8 {
            return None;
        }

        match type_enum {
            0x02 => {
                let byte = *blob.get(*position)?;
                *position += 1;
                let _ = byte != 0;
                Some(AttrValue::Other)
            }
            0x04 => {
                let byte = *blob.get(*position)?;
                *position += 1;
                Some(AttrValue::I8(byte as i8))
            }
            0x05 => {
                let byte = *blob.get(*position)?;
                *position += 1;
                Some(AttrValue::U8(byte))
            }
            0x03 => {
                let bytes = blob.get(*position..*position + 2)?;
                *position += 2;
                let _ = u16::from_le_bytes([bytes[0], bytes[1]]);
                Some(AttrValue::Other)
            }
            0x06 => {
                let bytes = blob.get(*position..*position + 2)?;
                *position += 2;
                Some(AttrValue::I16(i16::from_le_bytes([bytes[0], bytes[1]])))
            }
            0x07 => {
                let bytes = blob.get(*position..*position + 2)?;
                *position += 2;
                Some(AttrValue::U16(u16::from_le_bytes([bytes[0], bytes[1]])))
            }
            0x08 => Some(AttrValue::I32(read_compressed_i32(blob, position)?)),
            0x09 => Some(AttrValue::U32(read_compressed_u32(blob, position)?)),
            0x0A => {
                let bytes = blob.get(*position..*position + 8)?;
                *position += 8;
                Some(AttrValue::I64(i64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])))
            }
            0x0B => {
                let bytes = blob.get(*position..*position + 8)?;
                *position += 8;
                Some(AttrValue::U64(u64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])))
            }
            0x0C => {
                blob.get(*position..*position + 4)?;
                *position += 4;
                Some(AttrValue::Other)
            }
            0x0D => {
                blob.get(*position..*position + 8)?;
                *position += 8;
                Some(AttrValue::Other)
            }
            0x0E => {
                let length = read_compressed_i32(blob, position)?;
                if length == -1 {
                    return Some(AttrValue::Other);
                }
                if length < 0 || length as usize > blob.len().saturating_sub(*position) {
                    return None;
                }
                *position += length as usize;
                Some(AttrValue::Other)
            }
            0x50 => {
                let _type_index = read_compressed_i32(blob, position)?;
                Some(AttrValue::Other)
            }
            0x1D => {
                let array_len = read_compressed_i32(blob, position)?;
                if array_len == -1 {
                    return Some(AttrValue::Other);
                }
                if array_len < 0 || array_len > 65536 {
                    return None;
                }
                let element_type = self.try_read_encoded_type_enum(model, blob, position)?;
                let elements_different = *blob.get(*position)?;
                *position += 1;
                for _ in 0..array_len {
                    let mut item_type = element_type;
                    if elements_different == 1 {
                        item_type = self.try_read_encoded_type_enum(model, blob, position)?;
                    }
                    self.try_read_constant_by_type_enum(
                        model,
                        blob,
                        position,
                        item_type,
                        depth + 1,
                    )?;
                }
                Some(AttrValue::Other)
            }
            0x12 | 0x15 | 0x1C => Some(AttrValue::Other),
            _ => None,
        }
    }

    fn resolve_enum_underlying_type_enum(
        &self,
        model: &MetadataMemberModel,
        enum_type_index: i32,
    ) -> u8 {
        if let Some(&def_index) = self.byval_to_def.get(&enum_type_index) {
            if let Some(type_definition) = model.type_at(def_index) {
                let mut f = type_definition.fields.start;
                let end = type_definition
                    .fields
                    .start
                    .saturating_add(type_definition.fields.count);
                while f < end && (f as usize) < model.fields.len() {
                    if f >= 0 {
                        let field = &model.fields[f as usize];
                        if field.name == "value__" {
                            if let Some(&prim_def_index) = self.byval_to_def.get(&field.type_index)
                            {
                                if let Some(prim) = model.type_at(prim_def_index) {
                                    if prim.namespace == "System" {
                                        return match prim.name.as_str() {
                                            "Boolean" => 0x02,
                                            "Char" => 0x03,
                                            "SByte" => 0x04,
                                            "Byte" => 0x05,
                                            "Int16" => 0x06,
                                            "UInt16" => 0x07,
                                            "Int32" => 0x08,
                                            "UInt32" => 0x09,
                                            "Int64" => 0x0A,
                                            "UInt64" => 0x0B,
                                            _ => 0x08,
                                        };
                                    }
                                }
                            }
                        }
                    }
                    f += 1;
                }
            }
        }

        // C# 枚举默认底层类型为 int32 (IL2CPP_TYPE_I4)
        0x08
    }
}

fn read_compressed_u32(blob: &[u8], position: &mut usize) -> Option<u32> {
    let slice = blob.get(*position..)?;
    let mut value = 0u32;
    let mut consumed = 0i32;
    if !MetadataBlobReader::try_read_compressed_uint32(slice, &mut value, &mut consumed) {
        return None;
    }
    *position += consumed as usize;
    Some(value)
}

fn read_compressed_i32(blob: &[u8], position: &mut usize) -> Option<i32> {
    let slice = blob.get(*position..)?;
    let mut value = 0i32;
    let mut consumed = 0i32;
    if !MetadataBlobReader::try_read_compressed_int32(slice, &mut value, &mut consumed) {
        return None;
    }
    *position += consumed as usize;
    Some(value)
}
