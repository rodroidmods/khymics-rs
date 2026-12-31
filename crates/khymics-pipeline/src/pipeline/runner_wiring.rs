//! Runner 接线：把 `layered_benchmark_runner` 的虚构缝替换为真实实现。
//!
//! - [`RealPipelineFactory`] 镜像 C# `LayeredBenchmarkRunner.cs:255-263` 的五阶段
//!   构造（`DecompilerPipeline(Arm64MachineAnalysisStage(decoder),
//!   DefaultSsaAnalysisStage, DefaultSemanticAnalysisStage(typeModel, resolvers,
//!   helperBindings), DefaultStructuringStage, CSharpEmitter)`），单步分析委托
//!   真实的 [`DecompilerPipeline`]。
//! - [`RealBenchmarkPreparation`] 逐行移植 C# `EvaluateProfile`（:492-749）、
//!   `RejectedProfile`（:750-766）与 `LoadRuntimeHelperBindings`（:767-865），
//!   含同类静态助手 `FileHash`/`HelperEffects`/`IsSha256`/`CountTables`。
//!
//! NOTE(port): C# 的上述静态方法直接用 `SHA256.HashData` 与
//! `BenchmarkArtifacts.ComputeInputFingerprint`（crate 内以
//! [`Sha256Provider`] 缝表达，见 `verification::cutover_gate` 模块头），故
//! [`RealBenchmarkPreparation`] 持有一份提供者（与 runner 本体同一缝），
//! 而非纯单元结构体；[`Default`] 取诚实占位 [`UnavailableSha256`]（未接线时
//! 哈希即 panic，不静默产出错误指纹）。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use khymics_core::evidence::EvidenceConfidence;
use khymics_core::model::CancellationToken;
use khymics_emit::csharp_emitter::CSharpEmitter;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::disasm::arm64_control_flow_graph::ControlFlowGraphOptions;
use khymics_frontend::disasm::method_boundaries::IMethodBoundaryProvider;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{CodeRegistration, MetadataRegistration};
use khymics_frontend::metadata::generic_inst_binder::GenericInstBinder;
use khymics_frontend::metadata::global_metadata::GlobalMetadata;
use khymics_frontend::metadata::instance_field_layout_binder::InstanceFieldLayoutBinder;
use khymics_frontend::metadata::metadata_codec::IMetadataCodec;
use khymics_frontend::metadata::metadata_member_reader;
use khymics_frontend::metadata::metadata_usage_slot_scanner::MetadataUsageSlotScanner;
use khymics_frontend::metadata::method_spec_binder::MethodSpecBinder;
use khymics_frontend::metadata::registration_discovery::RegistrationDiscovery;
use khymics_frontend::metadata::registration_metadata_usage_binder::RegistrationMetadataUsageBinder;
use khymics_frontend::metadata::registration_reader::RegistrationReader;
use khymics_frontend::metadata::rgctx_binder::RgctxBinder;
use khymics_frontend::metadata::type_model_binder::TypeModelBinder;
use khymics_frontend::profiles::compiled_layout_lookup::CompiledLayoutLookup;
use khymics_frontend::profiles::portable_registration_layout::PortableRegistrationLayout;
use khymics_frontend::profiles::source_profile_generator::SourceProfileGenerator;
use khymics_frontend::profiles::source_profile_json::SourceProfileJson;
use khymics_frontend::profiles::source_profile_models::{
    CodegenHelperProfile, SourceProfileBundle, schemas,
};
use khymics_frontend::profiles::target_registration_acceptance::TargetRegistrationAcceptance;
use khymics_passes::semantics::helper_operation_map::HelperOperationMap;
use khymics_passes::semantics::helper_symbol_binder::HelperSymbolBinder;
use khymics_passes::semantics::runtime_operations::{
    HelperAddressBinding, HelperAddressBindingTable, HelperEffect, RuntimeOperation,
};
use khymics_passes::semantics::semantic_resolvers::ISemanticTypeModel;

use crate::benchmarking::layered_benchmark_runner::{
    Arm64AnalysisContextSeam, BenchmarkError, BenchmarkGameConfiguration, BenchmarkPreparationSeam,
    DecompilerPipelineFactory, DecompilerPipelineSeam, MethodAnalysisOutcome,
    MethodAnalysisRequest as RunnerRequest, PipelineBuildEnv, PipelineFailure, ProfileEvaluation,
};
use crate::benchmarking::registration_method_binder::RegistrationMethodBinder;
use crate::benchmarking::script_method_catalog::{ScriptMethodRecord, ScriptStringRecord};
use crate::dynamic::runtime_evidence::RuntimeEvidence;
use crate::dynamic::runtime_fact_artifacts::RuntimeFactArtifacts;
use crate::pipeline::arm32_machine_analysis_stage::{
    ArchMachineAnalysisStage, Arm32MachineAnalysisStage,
};
use crate::pipeline::arm64_machine_analysis_stage::{
    Arm64AnalysisContext, Arm64MachineAnalysisStage,
};
use crate::pipeline::x64_machine_analysis_stage::X64MachineAnalysisStage;
use crate::pipeline::decompiler_pipeline::DecompilerPipeline;
use crate::pipeline::default_semantic_analysis_stage::{
    DefaultSemanticAnalysisStage, SemanticFieldLookupViews,
};
use crate::pipeline::default_ssa_analysis_stage::DefaultSsaAnalysisStage;
use crate::pipeline::default_structuring_stage::DefaultStructuringStage;
use crate::pipeline::pipeline_contracts::MethodAnalysisRequest as ContractsRequest;
use crate::verification::benchmark_artifacts::BenchmarkArtifacts;
use crate::verification::cutover_gate::{Sha256Provider, UnavailableSha256};
use crate::verification::verification_models::SourceProfileAcceptanceMetrics;

// ---------------------------------------------------------------------------
// A) DecompilerPipelineFactory 的真实实现
// ---------------------------------------------------------------------------

/// C# 五参构造中被 runner 缝放大的管线层：薄包装真实 [`DecompilerPipeline`]，
/// 把 runner 缝的请求/结果形态互转（见模块头）。
pub struct RealPipeline {
    pipeline: DecompilerPipeline,
}

impl RealPipeline {
    /// 测试与接线用：取回内层真实管线。
    pub fn inner(&self) -> &DecompilerPipeline {
        &self.pipeline
    }
}

impl DecompilerPipelineSeam for RealPipeline {
    fn analyze(&self, request: &RunnerRequest) -> Result<MethodAnalysisOutcome, PipelineFailure> {
        // FactContext 互转：runner 缝的 Arm64AnalysisContextSeam →
        // contracts 的 Arm64AnalysisContext（boundaryMap/graphOptions/readWord
        // 同形；classifyEmptyRet 在 runner 缝中不存在，取 None；拆尾与特化
        // 方案由管线在分析中自行演进，初始为空）。
        let fact_context = request
            .fact_context
            .as_ref()
            .and_then(|context| context.clone().downcast::<Arm64AnalysisContextSeam>().ok())
            .map(|seam| {
                let graph_options = ControlFlowGraphOptions {
                    treat_targets_outside_method_as_tail_calls: seam
                        .graph_options
                        .treat_targets_outside_method_as_tail_calls,
                    treat_register_branches_as_tail_calls: seam
                        .graph_options
                        .treat_register_branches_as_tail_calls,
                    no_return_targets: seam.graph_options.no_return_targets.clone(),
                    exception_regions: seam.graph_options.exception_regions.clone(),
                    outlined_thunks: seam.graph_options.outlined_thunks.clone(),
                    call_clones: seam.graph_options.call_clones.clone(),
                    jump_tables: seam.graph_options.jump_tables.clone(),
                    jump_table_registry: seam.graph_options.jump_table_registry.clone(),
                };
                let context = Arm64AnalysisContext::new(
                    Some(
                        seam.boundary_map.clone() as Arc<dyn IMethodBoundaryProvider + Send + Sync>
                    ),
                    Some(Arc::new(graph_options)),
                    Some(seam.read_word.clone()),
                    None,
                );
                Arc::new(context) as Arc<dyn std::any::Any + Send + Sync>
            });

        let contracts_request = ContractsRequest {
            method: request.method.clone(),
            entry_address: request.entry_address,
            bytes: Arc::from(request.bytes.clone()),
            abi: request.abi.clone(),
            fact_context,
            // C# runner 不传 Export（记录默认 true，LayeredBenchmarkRunner.cs:305-313）。
            export: true,
            origins: None,
        };
        // runner 缝无取消令牌：取永不取消的令牌（runner 本体的取消检查在外层
        // 每方法首行，PipelineError 的取消面在此不可达）。
        let token = CancellationToken::new();
        let result = self
            .pipeline
            .analyze(&contracts_request, &token)
            .map_err(|error| {
                let (type_name, message) = error.type_and_message();
                PipelineFailure::new(type_name, message)
            })?;

        let crate::pipeline::pipeline_contracts::MethodAnalysisResult { unit, emission } = result;
        let mut unit = unit;
        // C# 处处 `Unit.Machine!` 等 `!` 解引用；此处收为 InvalidOperationException 面。
        let missing = |slot: &str| {
            PipelineFailure::new(
                "InvalidOperationException",
                format!("管线结果缺少 {slot} 阶段产物。"),
            )
        };
        let machine = unit.machine.take().ok_or_else(|| missing("机器层"))?;
        let ssa = unit.ssa.take().ok_or_else(|| missing("SSA 层"))?;
        let semantic = unit.semantic.take().ok_or_else(|| missing("语义层"))?;
        let structured = unit.structured.take().ok_or_else(|| missing("结构化层"))?;
        Ok(MethodAnalysisOutcome {
            machine,
            ssa,
            semantic,
            structured,
            diagnostics: unit.diagnostics,
            emission,
        })
    }
}

/// C# `new DecompilerPipeline(new Arm64MachineAnalysisStage(decoder),
/// new DefaultSsaAnalysisStage(), new DefaultSemanticAnalysisStage(typeModel,
/// resolvers, helperBindings), new DefaultStructuringStage(), new CSharpEmitter())`
/// （`LayeredBenchmarkRunner.cs:255-263`）的工厂面。
///
/// 与会话装配的差异（按 C# runner 调用点逐字）：无参 `DefaultSsaAnalysisStage`
/// （不注 entryUses/指针范围闭包）、三件套版 `DefaultSemanticAnalysisStage`
/// （视图经同一适配器 Arc 的各面派生，含无 resolvers 槽位的直装面；须转接层
/// 的面——声明视图/平凡构造/访问器策略/调用规划——在 runner 路径仍为 None）、
/// 全默认 `CSharpEmitter`。
pub struct RealPipelineFactory;

impl RealPipelineFactory {
    pub fn new() -> Self {
        Self
    }
}

impl Default for RealPipelineFactory {
    fn default() -> Self {
        Self::new()
    }
}

impl DecompilerPipelineFactory for RealPipelineFactory {
    type Pipeline = RealPipeline;

    fn build_pipeline(&self, env: &PipelineBuildEnv) -> RealPipeline {
        // env.type_model 是 Arc<ScriptSignatureTypeModel>（具体型），它实现
        // ISemanticTypeModel（script_signature_type_model.rs:368），Arc 可直接
        // 上转型为 Arc<dyn ISemanticTypeModel>（会话装配处同一写法）。
        let type_model = env.type_model.clone() as Arc<dyn ISemanticTypeModel>;
        // C# 三件套版 `DefaultSemanticAnalysisStage(typeModel, resolvers,
        // helperBindings)`：其内部从同一适配器对象取各 cast 视图。Rust 的
        // `with_primary` 视图全空，此处按 C# 口径派生：有 `SemanticResolverSet`
        // 槽位的三面从 resolvers 取（同一适配器 Arc 的各面），无槽位的视图
        // （getters/delegate_facts/init_only/value_type_parts/
        // constructor_signatures/usage_addresses/field_initializer_data）从
        // `PipelineBuildEnv.adapters` 直装——与会话装配处逐项同形。
        let resolvers = env.resolvers.clone();
        let adapters = env.adapters.clone();
        let views = SemanticFieldLookupViews {
            getters: Some(adapters.clone()),
            delegate_facts: Some(adapters.clone()),
            init_only: Some(adapters.clone()),
            statics: resolvers.static_fields.clone(),
            method_returns: resolvers.method_returns.clone(),
            runtime_structure_facts: resolvers.runtime_structure_facts.clone(),
            value_type_parts: Some(adapters.clone()),
            constructor_signatures: Some(adapters.clone()),
            usage_addresses: Some(adapters.clone()),
            field_initializer_data: Some(adapters.clone()),
            ..SemanticFieldLookupViews::default()
        };
        let field_lookup = resolvers.instance_fields.clone();
        let pipeline = DecompilerPipeline::new(
            Arc::new(ArchMachineAnalysisStage::new(
                Arc::new(Arm64MachineAnalysisStage::with_exarmo_decoder()),
                Arc::new(Arm32MachineAnalysisStage::with_exarmo_decoder()),
                Arc::new(X64MachineAnalysisStage::with_x64_decoder()),
            )),
            Arc::new(DefaultSsaAnalysisStage::new(None, None, None, None, None)),
            Arc::new(DefaultSemanticAnalysisStage::new(
                type_model,
                Some(resolvers),
                Some((*env.helper_bindings).clone()),
                None,
                field_lookup,
                None,
                None,
                None,
                None,
                views,
            )),
            Arc::new(DefaultStructuringStage::new()),
            CSharpEmitter::new(None, None, None, None, None),
        );
        RealPipeline { pipeline }
    }
}

// ---------------------------------------------------------------------------
// B) BenchmarkPreparationSeam 的真实实现（C# EvaluateProfile /
//    RejectedProfile / LoadRuntimeHelperBindings 逐行移植）
// ---------------------------------------------------------------------------

/// `BenchmarkPreparationSeam` 的真实实现（见模块头 NOTE(port) 关于持有
/// SHA-256 提供者的说明）。
pub struct RealBenchmarkPreparation {
    sha256: Arc<dyn Sha256Provider + Send + Sync>,
}

impl RealBenchmarkPreparation {
    pub fn new(sha256: Arc<dyn Sha256Provider + Send + Sync>) -> Self {
        Self { sha256 }
    }
}

impl Default for RealBenchmarkPreparation {
    fn default() -> Self {
        Self {
            sha256: Arc::new(UnavailableSha256),
        }
    }
}

impl BenchmarkPreparationSeam for RealBenchmarkPreparation {
    fn evaluate_profile(
        &self,
        configuration: &BenchmarkGameConfiguration,
        image: &ElfImage,
        metadata: &GlobalMetadata,
        facts: &mut FactDb,
        script_methods: &[ScriptMethodRecord],
        script_strings: &[ScriptStringRecord],
        codec: Option<&dyn IMetadataCodec>,
    ) -> ProfileEvaluation {
        let has_profile_file = is_non_blank(configuration.source_profile_path.as_deref());
        let has_profile_source = is_non_blank(configuration.source_profile_root.as_deref())
            && is_non_blank(configuration.source_profile_unity_version.as_deref());
        if !has_profile_file && !has_profile_source {
            return ProfileEvaluation::new(None, 0, 0, None, false);
        }

        let mut fingerprint = "0".repeat(64);
        let mut profile: SourceProfileBundle;
        if has_profile_file {
            let source_profile_path = configuration.source_profile_path.clone().unwrap();
            let mut evidence_paths: Vec<PathBuf> = vec![PathBuf::from(&source_profile_path)];
            if let Some(paths) = &configuration.profile_evidence_paths {
                evidence_paths.extend(paths.iter().map(PathBuf::from));
            }
            match BenchmarkArtifacts::compute_input_fingerprint(
                &evidence_paths,
                None,
                self.sha256.as_ref(),
            ) {
                Ok(value) => fingerprint = value,
                Err(_) => {
                    return rejected_profile(configuration, metadata.version(), &fingerprint, "");
                }
            }
            match std::fs::read_to_string(&source_profile_path) {
                Ok(text) => match SourceProfileJson::deserialize::<SourceProfileBundle>(&text) {
                    Ok(parsed) => profile = parsed,
                    Err(_) => {
                        return rejected_profile(
                            configuration,
                            metadata.version(),
                            &fingerprint,
                            "",
                        );
                    }
                },
                Err(_) => {
                    return rejected_profile(configuration, metadata.version(), &fingerprint, "");
                }
            }
        } else {
            let root = configuration.source_profile_root.clone().unwrap();
            let unity_version = configuration.source_profile_unity_version.clone().unwrap();
            match SourceProfileGenerator::new().generate(Path::new(&root), &unity_version) {
                Ok(generated) => {
                    fingerprint = generated.content_hash.clone();
                    profile = generated;
                }
                Err(_) => {
                    return rejected_profile(configuration, metadata.version(), &fingerprint, "");
                }
            }
        }

        let hash_valid = SourceProfileJson::with_content_hash(&profile)
            .content_hash
            .eq_ignore_ascii_case(&profile.content_hash);
        if !hash_valid || profile.schema != schemas::BUNDLE {
            return rejected_profile(
                configuration,
                metadata.version(),
                &fingerprint,
                &profile.unity_version,
            );
        }
        let exact_source = profile.metadata_version == metadata.version();
        profile = PortableRegistrationLayout::attach_with_pointer_size(
            &profile,
            image.pointer_size() as u64,
        );

        // C# 第二个 try：InvalidData / Argument / Overflow → RejectedProfile。
        // Rust 侧的读写/绑定错误（BinaryImageError 等）一律收口为该面。
        let confidence = if exact_source {
            EvidenceConfidence::Fact
        } else {
            EvidenceConfidence::Candidate
        };
        let type_count = facts.types().len() as i32;
        let (code, registration) = match (
            configuration.code_registration_address,
            configuration.metadata_registration_address,
        ) {
            (Some(code_address), Some(metadata_address)) => {
                let reader = RegistrationReader::new(image, &profile, confidence);
                let code = match reader.read_code_registration(code_address) {
                    Ok(value) => value,
                    Err(_) => {
                        return rejected_profile(
                            configuration,
                            metadata.version(),
                            &fingerprint,
                            &profile.unity_version,
                        );
                    }
                };
                let registration = match reader.read_metadata_registration(metadata_address) {
                    Ok(value) => value,
                    Err(_) => {
                        return rejected_profile(
                            configuration,
                            metadata.version(),
                            &fingerprint,
                            &profile.unity_version,
                        );
                    }
                };
                (code, registration)
            }
            (None, None) => {
                match RegistrationDiscovery::discover_with_confidence(
                    image, &profile, type_count, confidence,
                ) {
                    Ok(discovered) => (discovered.code, discovered.metadata),
                    Err(_) => {
                        return rejected_profile(
                            configuration,
                            metadata.version(),
                            &fingerprint,
                            &profile.unity_version,
                        );
                    }
                }
            }
            _ => {
                // C# 抛 InvalidDataException("CodeRegistration 与
                // MetadataRegistration 必须同时显式给出或同时自动发现。")，
                // 被第二个 catch 收为 RejectedProfile。
                return rejected_profile(
                    configuration,
                    metadata.version(),
                    &fingerprint,
                    &profile.unity_version,
                );
            }
        };

        let reader = RegistrationReader::new(image, &profile, confidence);
        let checked_pointers = count_tables(&code.value, &registration.value);
        let mut failures: Vec<String> = Vec::new();
        let valid = reader.validate_pointer_graph(&code.value, &registration.value, &mut failures);
        let mut validation_failures = failures;
        // 先验版本只决定怎么找到候选；能否当事实用由目标自身的不变量决定。
        let image_count = metadata_member_reader::try_read(metadata)
            .map(|members| members.images.len() as i32)
            .unwrap_or(0);
        let acceptance = TargetRegistrationAcceptance::evaluate(
            metadata,
            &code.value,
            &registration.value,
            valid,
            type_count,
            image_count,
        );
        let prior = format!("{}/md{}", profile.unity_version, profile.metadata_version);
        let code = TargetRegistrationAcceptance::promote(&code, &acceptance, &prior);
        let registration =
            TargetRegistrationAcceptance::promote(&registration, &acceptance, &prior);
        if valid {
            facts.set_code_registration(code.clone());
            facts.set_metadata_registration(registration.clone());
            let read_code_gen_module = |address: u64| reader.read_code_gen_module(address);
            let method_bindings = RegistrationMethodBinder::bind(
                image,
                &read_code_gen_module,
                &code,
                facts,
                script_methods,
            );
            if method_bindings.modules_exactly_matched <= 0
                || method_bindings.methods_bound <= 0
                || !method_bindings.contains_module(&configuration.image_name)
            {
                validation_failures.push(format!(
                    "{} 的 CodeGenModule 与 script 方法全序未 100% 对齐；usage / 字段偏移仍按 registration 绑定。",
                    configuration.image_name
                ));
            }

            // C# 的 `_ = Binder.Bind(...)`：计数丢弃，但异常上抛由第二个
            // catch 收为 RejectedProfile；Rust 的 Result 错误同面收口。
            // （绑定计数不影响 Evaluation 的任一字段，本处只保留成败面。）
            if RegistrationMethodBinder::bind_field_offsets(image, &registration, facts).is_err()
                || RegistrationMethodBinder::bind_type_definition_sizes(image, &registration, facts)
                    .is_err()
                || RegistrationMetadataUsageBinder::bind(image, metadata, &registration, facts)
                    .is_err()
            {
                return rejected_profile(
                    configuration,
                    metadata.version(),
                    &fingerprint,
                    &profile.unity_version,
                );
            }
            let string_records: Vec<(u64, String)> = script_strings
                .iter()
                .map(|item| (item.address, item.value.clone()))
                .collect();
            if RegistrationMetadataUsageBinder::bind_string_literals(
                image,
                metadata,
                &registration,
                facts,
                &string_records,
            )
            .is_err()
            {
                return rejected_profile(
                    configuration,
                    metadata.version(),
                    &fingerprint,
                    &profile.unity_version,
                );
            }
            // v27 起 usage 槽不在 MetadataRegistration 里集中列出，只能从数据段的
            // 自校验 token 认出来；v39 上前两个 binder 都会零命中。
            if MetadataUsageSlotScanner::bind(
                image,
                metadata,
                &registration,
                facts,
                codec,
                Some(
                    CompiledLayoutLookup::size_of(
                        Some(&profile.compiled_layouts),
                        "Il2CppFieldRef",
                    )
                    .unwrap_or(MetadataUsageSlotScanner::IL2CPP_FIELD_REF_ENTRY_SIZE),
                ),
            )
            .is_err()
            {
                return rejected_profile(
                    configuration,
                    metadata.version(),
                    &fingerprint,
                    &profile.unity_version,
                );
            }
            // GenericMethod 槽存的是 methodSpec 下标，TypeInfo/Type 槽存的是
            // Il2CppType 表下标；都要先解表才能落到名字。
            MethodSpecBinder::bind(image, &registration, facts, Some(metadata));
            if TypeModelBinder::bind(image, &registration, facts).is_err() {
                return rejected_profile(
                    configuration,
                    metadata.version(),
                    &fingerprint,
                    &profile.unity_version,
                );
            }
            GenericInstBinder::bind(image, &registration, facts);
            InstanceFieldLayoutBinder::bind(
                facts,
                image.pointer_size(),
                image.pointer_size() * 2,
                None,
            );
            RgctxBinder::bind(image, facts, Some(&profile), Some(metadata));
        }
        let accepted_pointers = if valid {
            checked_pointers
        } else {
            // validationFailures 在 valid 时只可能被追加（模块未对齐诊断），
            // 不影响 acceptedPointers（C# 同位：valid 分支直接取 checked）。
            (checked_pointers - validation_failures.len() as i32).max(0)
        };

        let evidence_facts = code
            .evidence
            .items()
            .iter()
            .filter(|item| item.confidence == EvidenceConfidence::Fact)
            .count() as i32
            + registration
                .evidence
                .items()
                .iter()
                .filter(|item| item.confidence == EvidenceConfidence::Fact)
                .count() as i32;
        let target_fingerprint = BenchmarkArtifacts::compute_input_fingerprint(
            &[],
            Some(&[
                fingerprint.clone(),
                format!("code=0x{:x}", code.value.address),
                format!("metadata=0x{:x}", registration.value.address),
            ]),
            self.sha256.as_ref(),
        )
        .unwrap_or_default();
        let checks = checked_pointers + 3;
        let passed = if valid {
            checks
        } else {
            (checks - validation_failures.len() as i32).max(0)
        };
        ProfileEvaluation::new(
            Some(SourceProfileAcceptanceMetrics::new(
                configuration.game.clone(),
                1,
                if valid { 1 } else { 0 },
                if exact_source { 1 } else { 0 },
                checks,
                passed,
                metadata.version(),
                if valid {
                    format!("{}@{}", profile.unity_version, profile.content_hash)
                } else {
                    String::new()
                },
                target_fingerprint,
                evidence_facts,
            )),
            checked_pointers,
            accepted_pointers,
            if valid { Some(profile) } else { None },
            valid && exact_source,
        )
    }

    fn load_runtime_helper_bindings(
        &self,
        configuration: &BenchmarkGameConfiguration,
        profile: Option<&SourceProfileBundle>,
        image: &ElfImage,
    ) -> Result<HelperAddressBindingTable, BenchmarkError> {
        let Some(evidence_path) = configuration
            .runtime_fact_evidence_path
            .as_deref()
            .filter(|path| is_non_blank(Some(path)))
        else {
            return Ok(HelperAddressBindingTable::new(Vec::new()));
        };

        let Some(profile) = profile else {
            return Err(BenchmarkError::message(format!(
                "{} 提供了运行时事实，但 source-profile 未通过目标验收。",
                configuration.game
            )));
        };

        let evidence = RuntimeFactArtifacts::read(Path::new(evidence_path))
            .map_err(BenchmarkError::message)?;
        let image_hash = file_hash(&configuration.elf_path, self.sha256.as_ref())
            .map_err(BenchmarkError::message)?;
        // GroupBy(Name, Ordinal) + OrderBy(Declaration, Ordinal)
        let mut helpers: BTreeMap<String, Vec<&CodegenHelperProfile>> = BTreeMap::new();
        for helper in &profile.helper.helpers {
            helpers.entry(helper.name.clone()).or_default().push(helper);
        }
        for group in helpers.values_mut() {
            group.sort_by(|left, right| left.declaration.cmp(&right.declaration));
        }
        for item in &evidence {
            if !helpers.contains_key(&item.source_rule.rule_id) {
                return Err(BenchmarkError::message(format!(
                    "运行时规则 {} 不在已接受 helper catalog 中。",
                    item.source_rule.rule_id
                )));
            }
            if !item
                .layout
                .profile_hash
                .eq_ignore_ascii_case(&profile.content_hash)
            {
                return Err(BenchmarkError::message(format!(
                    "运行时规则 {} 的布局哈希不属于已接受 profile。",
                    item.source_rule.rule_id
                )));
            }
        }

        let mut bindings: Vec<HelperAddressBinding> = Vec::new();
        for fact in RuntimeFactArtifacts::promote(&evidence, self.sha256.as_ref())
            .map_err(BenchmarkError::message)?
        {
            let source = helpers
                .get(&fact.rule_id)
                .expect("上面已逐条校验 rule 存在于 catalog");
            if !fact.image_hash.eq_ignore_ascii_case(&image_hash) {
                return Err(BenchmarkError::message(format!(
                    "运行时事实 {} 不属于当前 ELF。",
                    fact.rule_id
                )));
            }
            let entry_in_executable = image.load_segments.iter().any(|segment| {
                segment.is_executable() && segment.contains_memory_address(fact.entry_address)
            });
            if !is_sha256(&fact.config_hash)
                || !is_sha256(&fact.stability_fingerprint)
                || !entry_in_executable
            {
                return Err(BenchmarkError::message(format!(
                    "运行时事实 {} 的配置、摘要或入口地址无效。",
                    fact.rule_id
                )));
            }

            let allowed_operation = source
                .first()
                .and_then(|helper| HelperOperationMap::from_name(Some(&helper.name)));
            let semantic_name = if fact.semantic_id.starts_with("il2cpp.") {
                fact.semantic_id.clone()
            } else {
                format!("il2cpp.{}", fact.semantic_id)
            };
            let actual_operation = RuntimeOperation::try_parse_intrinsic(&semantic_name);
            if allowed_operation.is_none() || actual_operation != allowed_operation {
                return Err(BenchmarkError::message(format!(
                    "运行时规则 {} 的语义 {} 未由 helper catalog 唯一授权。",
                    fact.rule_id, fact.semantic_id
                )));
            }

            let binding = RuntimeEvidence::try_create_helper_binding(&fact, helper_effects(source))
                .ok_or_else(|| {
                    BenchmarkError::message(format!(
                        "运行时事实 {} 的语义名 {} 未受支持。",
                        fact.rule_id, fact.semantic_id
                    ))
                })?;
            bindings.push(binding);
        }

        Ok(HelperAddressBindingTable::new(bindings))
    }

    fn bind_helper_symbols(
        &self,
        image: &ElfImage,
        profile: &SourceProfileBundle,
    ) -> HelperAddressBindingTable {
        HelperSymbolBinder::bind(image, profile)
    }
}

/// C# `RejectedProfile(configuration, metadataVersion, fingerprint, profile = "")`。
fn rejected_profile(
    configuration: &BenchmarkGameConfiguration,
    metadata_version: i32,
    fingerprint: &str,
    profile: &str,
) -> ProfileEvaluation {
    ProfileEvaluation::new(
        Some(SourceProfileAcceptanceMetrics::new(
            configuration.game.clone(),
            1,
            0,
            0,
            1,
            0,
            metadata_version,
            profile.to_string(),
            fingerprint.to_string(),
            0,
        )),
        0,
        0,
        None,
        false,
    )
}

/// C# `CountTables(code, metadata)`。
fn count_tables(code: &CodeRegistration, metadata: &MetadataRegistration) -> i32 {
    [
        code.reverse_pinvoke_wrappers.is_some(),
        code.generic_method_pointers.is_some(),
        code.invoker_pointers.is_some(),
        code.code_gen_modules.is_some(),
        metadata.generic_classes.is_some(),
        metadata.generic_instantiations.is_some(),
        metadata.generic_method_table.is_some(),
        metadata.types.is_some(),
        metadata.method_specs.is_some(),
        metadata.field_offsets.is_some(),
        metadata.type_definition_sizes.is_some(),
        metadata.metadata_usages.is_some(),
    ]
    .iter()
    .filter(|present| **present)
    .count() as i32
}

fn is_non_blank(value: Option<&str>) -> bool {
    value.is_some_and(|text| !text.trim().is_empty())
}

/// C# `FileHash(path)`：整文件 SHA-256 小写 hex（提供者缝见模块头）。
fn file_hash(path: &str, sha256: &dyn Sha256Provider) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let digest = sha256.sha256(&bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    Ok(out)
}

/// C# `IsSha256(value)`。
fn is_sha256(value: &str) -> bool {
    value.chars().count() == 64 && value.chars().all(|c| c.is_ascii_hexdigit())
}

/// C# `HelperEffects(helpers)`。
fn helper_effects(helpers: &[&CodegenHelperProfile]) -> HelperEffect {
    let mut result = HelperEffect::NONE;
    let mut no_return = false;
    for helper in helpers {
        no_return |= helper.is_no_return;
        for effect in &helper.effects {
            result |= match effect.as_str() {
                "allocate" => HelperEffect::ALLOCATES | HelperEffect::WRITES_MEMORY,
                "throw" => HelperEffect::MAY_THROW,
                "write-barrier" => HelperEffect::WRITES_MEMORY,
                "class-init" => HelperEffect::INITIALIZES_RUNTIME | HelperEffect::WRITES_MEMORY,
                "invoke" => HelperEffect::DISPATCHES_CALL | HelperEffect::INVOKES_MANAGED_CODE,
                "metadata" => HelperEffect::USES_METADATA | HelperEffect::READS_MEMORY,
                "memory-copy" => HelperEffect::READS_MEMORY | HelperEffect::WRITES_MEMORY,
                "type-check" => HelperEffect::READS_MEMORY,
                "no-return" => HelperEffect::NO_RETURN,
                _ => HelperEffect::NONE,
            };
        }
    }

    if no_return {
        result |= HelperEffect::NO_RETURN;
    }

    result
}
