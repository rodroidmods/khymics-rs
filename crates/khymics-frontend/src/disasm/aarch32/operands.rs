//! Maps `exarmo-aarch32` operands onto the shared `DecodedInstruction`
//! operand model, and arm32 registers onto the arm64-compatible register
//! vocabulary (see the module doc of `aarch32`).

use exarmo_aarch32::{
    Cond, Instruction, ListFile, Modifier, Offset, Operand as ExOperand, Reg as ExReg,
    RegOperand as ExRegOperand, Writeback,
};
use khymics_core::ir::OperandShiftKind;

use super::super::instruction_model::{
    ConditionCode, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};

/// The register number `sp` (r13) and `lr` (r14), `pc` (r15).
const SP: u8 = 13;
const LR: u8 = 14;
const PC: u8 = 15;

/// `lr` is lifted as `x30` so the arm64-oriented passes see the link register
/// where they expect it.
const LR_CANONICAL_INDEX: i32 = 30;

pub(crate) fn map_condition(cond: Cond) -> ConditionCode {
    match cond {
        Cond::Eq => ConditionCode::Eq,
        Cond::Ne => ConditionCode::Ne,
        Cond::Cs => ConditionCode::Cs,
        Cond::Cc => ConditionCode::Cc,
        Cond::Mi => ConditionCode::Mi,
        Cond::Pl => ConditionCode::Pl,
        Cond::Vs => ConditionCode::Vs,
        Cond::Vc => ConditionCode::Vc,
        Cond::Hi => ConditionCode::Hi,
        Cond::Ls => ConditionCode::Ls,
        Cond::Ge => ConditionCode::Ge,
        Cond::Lt => ConditionCode::Lt,
        Cond::Gt => ConditionCode::Gt,
        Cond::Le => ConditionCode::Le,
        Cond::Al => ConditionCode::None,
    }
}

pub(crate) fn map_register(reg: ExReg) -> Register {
    match reg {
        ExReg::Core(gp) => {
            let number = gp.num();
            match number {
                SP => Register::full("sp", 32, RegisterClass::StackPointer, SP as i32, None, 0, 0),
                LR => Register::full("lr", 32, RegisterClass::GeneralPurpose, LR_CANONICAL_INDEX, None, 0, 0),
                PC => Register::full("pc", 32, RegisterClass::System, PC as i32, None, 0, 0),
                other => Register::full(
                    format!("r{other}"),
                    32,
                    RegisterClass::GeneralPurpose,
                    other as i32,
                    None,
                    0,
                    0,
                ),
            }
        }
        ExReg::Single(s) => {
            // `s0` and `s1` are distinct 32-bit registers (the two halves of
            // `d0`): keep each under its own name instead of collapsing both
            // onto `v0`.
            let number = s.num();
            Register::full(
                format!("s{number}"),
                32,
                RegisterClass::Vector,
                -1,
                None,
                0,
                0,
            )
        }
        ExReg::Double(d) => {
            let number = d.num();
            Register::full(
                format!("d{number}"),
                64,
                RegisterClass::Vector,
                number as i32,
                None,
                0,
                0,
            )
        }
        ExReg::Quad(q) => {
            // `qN` is `{d(2N), d(2N+1)}`: share the canonical name of its low
            // half (`v{2N}`) so writes through `qN` reach reads of `d(2N)`.
            let number = q.num();
            Register::full(
                format!("q{number}"),
                128,
                RegisterClass::Vector,
                2 * number as i32,
                None,
                0,
                0,
            )
        }
    }
}

fn shift_kind(kind: exarmo_aarch32::ModifierKind) -> OperandShiftKind {
    match kind {
        exarmo_aarch32::ModifierKind::Lsl => OperandShiftKind::Lsl,
        exarmo_aarch32::ModifierKind::Lsr => OperandShiftKind::Lsr,
        exarmo_aarch32::ModifierKind::Asr => OperandShiftKind::Asr,
        exarmo_aarch32::ModifierKind::Ror => OperandShiftKind::Ror,
        exarmo_aarch32::ModifierKind::Rrx => OperandShiftKind::Ror,
    }
}

fn modifier_text(modifier: &Modifier) -> String {
    let kind = modifier.kind.name();
    match (modifier.amount, modifier.by) {
        (Some(amount), _) => format!("{kind} #{amount}"),
        (None, Some(by)) => format!("{kind} {}", map_register(ExReg::Core(by)).name),
        (None, None) => kind.to_string(),
    }
}

fn modifier_shift(modifier: &Modifier) -> i32 {
    modifier.amount.map(|amount| amount as i32).unwrap_or(0)
}

fn push_modifier(operands: &mut Vec<Operand>, modifier: &Modifier) {
    let is_noop = matches!(modifier.kind, exarmo_aarch32::ModifierKind::Lsl)
        && modifier.by.is_none()
        && modifier.amount.unwrap_or(0) == 0;
    if is_noop {
        return;
    }
    operands.push(Operand::other(modifier_text(modifier)));
}

fn register_operand(reg: &ExRegOperand) -> Operand {
    let register = map_register(reg.reg);
    let mut operand = Operand::register_value(register);
    if let Some(index) = reg.index {
        operand.text = Some(format!("{}[{index}]", operand.text.unwrap_or_default()));
    }
    operand
}

fn memory_operand(mem: &exarmo_aarch32::Mem) -> Operand {
    let base = Some(map_register(mem.base));
    let mut parsed = MemoryOperand::new(base);
    parsed.write_back = !matches!(mem.writeback, Writeback::None);
    parsed.post_indexed = matches!(mem.writeback, Writeback::Post);
    match mem.offset {
        Offset::None => {}
        Offset::Imm { value, .. } => {
            parsed.displacement = value;
        }
        Offset::Reg {
            reg,
            subtract,
            modifier,
        } => {
            parsed.index = Some(map_register(reg));
            parsed.subtract_index = subtract;
            if let Some(modifier) = modifier.as_ref() {
                parsed.shift = modifier_shift(modifier);
                parsed.extend_kind = shift_kind(modifier.kind);
            }
        }
    }
    let mut operand = Operand::memory_value(parsed, None);
    operand.kind = OperandKind::Memory;
    operand
}

fn list_operand(list: &exarmo_aarch32::RegList) -> Vec<Operand> {
    let mut result = Vec::new();
    match list.file {
        ListFile::Core | ListFile::Single | ListFile::Double => {
            for reg in list.regs() {
                let register = map_register(reg);
                let mut operand = Operand::register_value(register);
                operand.kind = OperandKind::RegisterList;
                result.push(operand);
            }
        }
    }
    result
}

/// The condition an instruction runs under: `Cond::Al` (or no condition
/// operand at all) means unconditional.
pub(crate) fn condition_of(instruction: &Instruction) -> ConditionCode {
    for operand in instruction.operands().as_slice() {
        if let ExOperand::Cond(cond) = operand {
            return map_condition(*cond);
        }
    }
    ConditionCode::None
}

/// Map the instruction's operands, dropping the leading condition operand
/// (carried by `DecodedInstruction::condition` instead).
pub(crate) fn map_operands(instruction: &Instruction, address: u64) -> Vec<Operand> {
    let mut result: Vec<Operand> = Vec::new();
    for operand in instruction.operands().as_slice() {
        match operand {
            ExOperand::Cond(_) => {}
            ExOperand::Reg(reg) => {
                result.push(register_operand(reg));
                if let Some(modifier) = reg.modifier.as_ref() {
                    push_modifier(&mut result, modifier);
                }
            }
            ExOperand::Imm { value, modifier } => {
                result.push(Operand::immediate_value(*value, Some(format!("#{value}"))));
                if let Some(modifier) = modifier.as_ref() {
                    push_modifier(&mut result, modifier);
                }
            }
            ExOperand::FpImm { value, bits, .. } => {
                let mut operand = Operand::immediate_value(*bits as i64, Some(format!("#{value}")));
                operand.kind = OperandKind::Other;
                result.push(operand);
            }
            ExOperand::Label { offset, pc } => {
                let target = pc.target(address, *offset, 32);
                result.push(Operand::immediate_value(
                    target as i64,
                    Some(format!("{target:#x}")),
                ));
            }
            ExOperand::Mem(mem) => {
                result.push(memory_operand(mem));
            }
            ExOperand::List(list) => {
                let mut registers = list_operand(list);
                // A register list is one operand in the shared model: keep the
                // registers reachable through `text` and put the first one in
                // `register` so arm64-shaped consumers still see a register.
                let text = registers
                    .iter()
                    .filter_map(|operand| operand.text.clone())
                    .collect::<Vec<_>>()
                    .join(",");
                let mut combined = Operand::new(OperandKind::RegisterList);
                combined.register = registers.first().and_then(|operand| operand.register.clone());
                combined.text = Some(format!("{{{text}}}"));
                result.push(combined);
                registers.clear();
            }
            ExOperand::Symbol(symbol) => {
                if !symbol.name.is_empty() {
                    result.push(Operand::other(symbol.name));
                }
            }
            ExOperand::Modifier(modifier) => push_modifier(&mut result, modifier),
            ExOperand::Other => {
                result.push(Operand::other("?"));
            }
        }
    }
    result
}

/// Parse a register name back into the shared `Register` model (the inverse
/// of `map_register`, for register lists carried as text).
pub(crate) fn register_from_name(name: &str) -> Option<Register> {
    let name = name.trim().to_lowercase();
    if name == "sp" {
        return Some(Register::full("sp", 32, RegisterClass::StackPointer, SP as i32, None, 0, 0));
    }
    if name == "lr" {
        return Some(Register::full("lr", 32, RegisterClass::GeneralPurpose, LR_CANONICAL_INDEX, None, 0, 0));
    }
    if name == "pc" {
        return Some(Register::full("pc", 32, RegisterClass::System, PC as i32, None, 0, 0));
    }
    if name == "fp" || name == "ip" {
        let number = if name == "fp" { 11 } else { 12 };
        return Some(Register::full(
            format!("r{number}"),
            32,
            RegisterClass::GeneralPurpose,
            number,
            None,
            0,
            0,
        ));
    }
    let (prefix, rest) = name.split_at(1);
    let number: u8 = rest.parse().ok()?;
    match prefix {
        "r" if number <= 12 => Some(Register::full(
            format!("r{number}"),
            32,
            RegisterClass::GeneralPurpose,
            number as i32,
            None,
            0,
            0,
        )),
        "s" if number < 32 => Some(Register::full(
            format!("s{number}"),
            32,
            RegisterClass::Vector,
            -1,
            None,
            0,
            0,
        )),
        "d" if number < 32 => Some(Register::full(
            format!("d{number}"),
            64,
            RegisterClass::Vector,
            number as i32,
            None,
            0,
            0,
        )),
        "q" if number < 16 => Some(Register::full(
            format!("q{number}"),
            128,
            RegisterClass::Vector,
            2 * number as i32,
            None,
            0,
            0,
        )),
        "v" if number < 32 => Some(Register::full(
            format!("v{number}"),
            64,
            RegisterClass::Vector,
            number as i32,
            None,
            0,
            0,
        )),
        _ => None,
    }
}
