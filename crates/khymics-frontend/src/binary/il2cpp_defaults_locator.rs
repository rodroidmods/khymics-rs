//! Port of `Khymics.Decompiler/Binary/Il2CppDefaultsLocator.cs`.
//!
//! 找 `il2cpp_defaults` 这张全局表的地址。它不在导出表里，但导出的 API
//! `il2cpp_get_corlib()` 在 2020–6000 的 libil2cpp 里都是
//! `return Image::GetCorlib();`，而 `Image::GetCorlib()` 就是
//! `return il2cpp_defaults.corlib;`。
//! 所以顺着这个导出函数（跟进开头的 `b`）在几条指令内模拟 `adrp / add / ldr`：
//! 写进 `x0` 的那次 `ldr` 的地址就是 `&il2cpp_defaults.corlib`；
//! 中间那次 `ldr` 落在重定位槽（GOT）上时，读出的值取重定位目标。
//! 再减去画像量出的 corlib 位移，就是表的起点。哪一步对不上都返回空，不猜。

use std::collections::HashMap;

use crate::disasm::instruction_model::{IInstructionDecoder, Operand, RegisterClass};

use super::elf_image::ElfImage;

/// `Il2CppDefaultsLocator`.
pub struct Il2CppDefaultsLocator;

impl Il2CppDefaultsLocator {
    /// C# `Find(ElfImage image, IInstructionDecoder decoder, long corlibOffset)`.
    pub fn find(
        image: &ElfImage,
        decoder: &dyn IInstructionDecoder,
        corlib_offset: i64,
    ) -> Option<u64> {
        let entry = image
            .dynamic_symbols
            .iter()
            .find(|symbol| symbol.name == "il2cpp_get_corlib" && symbol.value != 0)?;

        let mut address = entry.value;
        let mut registers: HashMap<i32, u64> = HashMap::new();
        for _step in 0..12 {
            // C# catches only InvalidDataException here; Rust has no exceptions, so
            // any read/decode failure is treated the same way (return null).
            let bytes = image.read_bytes(address, 4).ok()?;
            let decoded = decoder.decode(bytes, address, 1);
            if !decoded.success() || decoded.instructions.is_empty() {
                return None;
            }

            let instruction = &decoded.instructions[0];
            let mnemonic = instruction.normalized_mnemonic();
            let operands = &instruction.operands;

            // `continue` in the C# switch skips `address = NextAddress`; model that
            // with `advance`.
            let mut advance = true;
            match mnemonic.as_str() {
                "bti" | "paciasp" | "pacibsp" | "hint" | "nop" => {}
                "b" => {
                    let Some(target) = instruction.branch_target else {
                        return None;
                    };

                    address = target;
                    registers.clear();
                    advance = false;
                }
                "adrp" => {
                    if operands.len() != 2 {
                        return None;
                    }

                    let page = register_of(&operands[0])?;
                    let value = operands[1].immediate?;
                    registers.insert(page.index, value as u64);
                }
                "add" => {
                    if operands.len() != 3 {
                        return None;
                    }

                    let target = register_of(&operands[0])?;
                    let source = register_of(&operands[1])?;
                    let addend = operands[2].immediate?;
                    let Some(source_value) = registers.get(&source.index).copied() else {
                        return None;
                    };

                    registers.insert(target.index, source_value.wrapping_add(addend as u64));
                }
                "ldr" => {
                    if operands.len() != 2 {
                        return None;
                    }

                    let target = register_of(&operands[0])?;
                    let memory = operands[1].memory.as_ref()?;
                    if memory.index.is_some() {
                        return None;
                    }

                    let basis = memory.base.as_ref()?;
                    let Some(base_value) = registers.get(&basis.index).copied() else {
                        return None;
                    };

                    let slot = base_value.wrapping_add(memory.displacement as u64);
                    // 若槽位带重定位目标（无论是否有节头、GotRanges 是否为空，或是否写回 x0），
                    // 说明这是一步 GOT 间接取址（il2cpp_defaults.corlib 本身在 .bss 中永不带重定位）。
                    if let Some(got_target) = image.try_get_relocation_target(slot) {
                        registers.insert(target.index, got_target);
                    } else if target.index == 0 && target.class == RegisterClass::GeneralPurpose {
                        // 写 x0 的这次读：地址就是 &il2cpp_defaults.corlib。
                        return Some(slot.wrapping_sub(corlib_offset as u64));
                    } else {
                        return None;
                    }
                }
                "ret" | "retaa" | "retab" => return None,
                _ => return None,
            }

            if advance {
                // C# `checked(Address + (ulong)Size)`; a malformed size is a null
                // result here instead of a panic.
                let size = u64::try_from(instruction.size).ok()?;
                address = instruction.address.checked_add(size)?;
            }
        }

        None
    }
}

fn register_of(operand: &Operand) -> Option<&crate::disasm::instruction_model::Register> {
    operand.register.as_ref()
}
