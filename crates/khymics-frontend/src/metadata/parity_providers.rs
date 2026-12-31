//! Port of `Khymics.Decompiler/Metadata/ParityProviders.cs`.

use khymics_core::evidence::{EvidenceConfidence, ProvenFact};

use super::fact_db::FactDb;
use super::fact_models::{FieldDefinition, MethodDefinition, TypeDefinition};

/// `ParitySourceKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParitySourceKind {
    ScriptJson,
    DumpCs,
    Il2CppHeader,
}

/// `ParityFactBatch`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityFactBatch {
    pub source: ParitySourceKind,
    pub types: Vec<ProvenFact<TypeDefinition>>,
    pub methods: Vec<ProvenFact<MethodDefinition>>,
    pub fields: Vec<ProvenFact<FieldDefinition>>,
}

impl ParityFactBatch {
    pub fn new(
        source: ParitySourceKind,
        types: Vec<ProvenFact<TypeDefinition>>,
        methods: Vec<ProvenFact<MethodDefinition>>,
        fields: Vec<ProvenFact<FieldDefinition>>,
    ) -> Self {
        Self {
            source,
            types,
            methods,
            fields,
        }
    }
}

/// `IParityFactProvider`.
pub trait ParityFactProvider {
    fn kind(&self) -> ParitySourceKind;

    fn read(&self) -> ParityFactBatch;
}

/// `ParityFactImporter`.
pub struct ParityFactImporter;

impl ParityFactImporter {
    /// `ParityFactImporter.Import`.
    pub fn import(database: &mut FactDb, provider: &dyn ParityFactProvider) {
        let batch = provider.read();
        for type_fact in batch.types {
            database.add_type_definition(Self::force_candidate(type_fact));
        }

        for method in batch.methods {
            database.add_method_definition(Self::force_candidate(method));
        }

        for field in batch.fields {
            database.add_field_definition(Self::force_candidate(field));
        }
    }

    fn force_candidate<T>(fact: ProvenFact<T>) -> ProvenFact<T> {
        if fact.confidence == EvidenceConfidence::Fact {
            let value = fact.value;
            let evidence = fact.evidence;
            ProvenFact::new(value, EvidenceConfidence::Candidate, evidence)
        } else {
            fact
        }
    }
}
