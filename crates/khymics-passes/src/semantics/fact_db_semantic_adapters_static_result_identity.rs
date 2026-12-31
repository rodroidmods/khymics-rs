//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.StaticResultIdentity.cs`
//! (additional `impl FactDbSemanticAdapters` block; 指纹扫描为纯函数，无实例状态)。

use std::collections::HashMap;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;

impl FactDbSemanticAdapters {
    /// 初始化块同一性分不出的那类 getter 的指纹（`StaticResultSignature`）。
    /// 把那几次读归一成（目标寄存器、usage 槽、类结构里的位移、静态存储里的位移、宽度），
    /// 按返回寄存器排好，作为指纹。函数体里出现初始化块之外的别的跳转、别的调用，
    /// 或返回寄存器的值不全来自这种读时不出指纹。
    pub fn static_result_signature(
        &self,
        start: u64,
        read: &dyn Fn(u64) -> Option<u32>,
        got_target: &dyn Fn(u64) -> Option<u64>,
        is_usage_slot: &dyn Fn(u64) -> bool,
    ) -> Option<String> {
        static_result_signature(start, read, got_target, is_usage_slot)
    }
}

/// 扫描上限（C# `InitializationScanLimit`，与 InitializationIdentity 同一常量）。
pub const INITIALIZATION_SCAN_LIMIT: u64 = 96;

pub fn static_result_signature(
    start: u64,
    read: &dyn Fn(u64) -> Option<u32>,
    got_target: &dyn Fn(u64) -> Option<u64>,
    is_usage_slot: &dyn Fn(u64) -> bool,
) -> Option<String> {
    let mut pages: [Option<u64>; 32] = [None; 32];
    let mut addresses: [Option<u64>; 32] = [None; 32];
    let mut klasses: [Option<u64>; 32] = [None; 32];
    let mut parts: [Option<(u64, i64)>; 32] = [None; 32];
    let mut results: HashMap<String, String> = HashMap::new();
    let mut saw_initialization_call = false;

    fn forget(
        pages: &mut [Option<u64>; 32],
        addresses: &mut [Option<u64>; 32],
        klasses: &mut [Option<u64>; 32],
        parts: &mut [Option<(u64, i64)>; 32],
        results: &mut HashMap<String, String>,
        register: usize,
    ) {
        pages[register] = None;
        addresses[register] = None;
        klasses[register] = None;
        parts[register] = None;
        results.remove(&format!("x{register}"));
    }

    fn read_into(
        results: &mut HashMap<String, String>,
        parts: &[Option<(u64, i64)>; 32],
        register: String,
        base_register: usize,
        offset: i64,
        width: i64,
    ) {
        results.remove(&register);
        if let Some((slot, displacement)) = parts[base_register] {
            results.insert(
                register,
                format!("{slot:X}+{displacement}:{offset}/{width}"),
            );
        }
    }

    for index in 0..INITIALIZATION_SCAN_LIMIT {
        let address = start.wrapping_add(index * 4);
        let word = read(address)?;
        let rd = (word & 31) as usize;
        let rn = ((word >> 5) & 31) as usize;
        let rt2 = ((word >> 10) & 31) as usize;

        // ADRP
        if word & 0x9F00_0000 == 0x9000_0000 {
            let mut immediate = ((((word >> 5) & 0x7_FFFF) << 2) | ((word >> 29) & 3)) as i64;
            immediate = (immediate << 43) >> 43;
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            pages[rd] = Some((address & !0xFFF).wrapping_add((immediate << 12) as u64));
            continue;
        }

        // ADD (immediate, 64 位)
        if word & 0xFF80_0000 == 0x9100_0000 {
            let page = pages[rn];
            let shift = if word & 0x0040_0000 != 0 { 12 } else { 0 };
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            if let Some(base_page) = page {
                addresses[rd] =
                    Some(base_page.wrapping_add((((word >> 10) & 0xFFF) as u64) << shift));
            }
            continue;
        }

        // LDR Xt, [Xn, #imm]：页上一格是 GOT 项；槽里读出类指针；类指针上读出类结构里的一格
        if word & 0xFFC0_0000 == 0xF940_0000 {
            let offset = ((word >> 10) & 0xFFF) as i64 * 8;
            let page = pages[rn];
            let slot = addresses[rn];
            let klass = klasses[rn];
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            if let Some(base_page) = page
                && let Some(relocated) =
                    got_target(base_page.wrapping_add(offset as u64))
            {
                addresses[rd] = Some(relocated);
            } else if let Some(held) = slot
                && offset == 0
                && is_usage_slot(held)
            {
                klasses[rd] = Some(held);
            } else if let Some(owner) = klass {
                parts[rd] = Some((owner, offset));
            }
            continue;
        }

        // LDR Bt / Ht / St / Dt / Qt（无符号偏移）
        if word & 0x3F40_0000 == 0x3D40_0000 {
            let size = (word >> 30) as u32;
            let width = if word & 0x0080_0000 != 0 && size == 0 {
                16i64
            } else {
                1i64 << size
            };
            let offset = ((word >> 10) & 0xFFF) as i64 * width;
            read_into(
                &mut results,
                &parts,
                format!("v{rd}"),
                rn,
                offset,
                width,
            );
            continue;
        }

        // LDP St / Dt / Qt（有符号偏移）
        if word & 0x3FC0_0000 == 0x2D40_0000 {
            let width = 4i64 << (word >> 30);
            let raw = ((word >> 15) & 0x7F) as i64;
            let offset = ((raw << 57) >> 57) * width;
            read_into(
                &mut results,
                &parts,
                format!("v{rd}"),
                rn,
                offset,
                width,
            );
            read_into(
                &mut results,
                &parts,
                format!("v{rt2}"),
                rn,
                offset + width,
                width,
            );
            continue;
        }

        // LDR Wt, [Xn, #imm]
        if word & 0xFFC0_0000 == 0xB940_0000 {
            let offset = ((word >> 10) & 0xFFF) as i64 * 4;
            let source = parts[rn];
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            if source.is_some() {
                read_into(&mut results, &parts, format!("x{rd}"), rn, offset, 4);
            }
            continue;
        }

        // LDRB：初始化标志
        if word & 0xFFC0_0000 == 0x3940_0000 {
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            continue;
        }

        // CBNZ / TBNZ（标志已置就跳过初始化块）
        if (word & 0x7F00_0000 == 0x3500_0000 || word & 0x7F00_0000 == 0x3700_0000)
            && !saw_initialization_call
        {
            continue;
        }

        // BL：只容初始化 helper（实参是 usage 槽）出现一次
        if word & 0xFC00_0000 == 0x9400_0000 {
            let Some(slot) = addresses[0] else {
                return None;
            };
            if saw_initialization_call || !is_usage_slot(slot) {
                return None;
            }
            saw_initialization_call = true;
            for register in 0..=18 {
                forget(
                    &mut pages,
                    &mut addresses,
                    &mut klasses,
                    &mut parts,
                    &mut results,
                    register,
                );
            }
            continue;
        }

        // RET：只看返回寄存器（x0 / x1、v0–v3），里面得有从类静态存储读来的值
        if word & 0xFFFF_FC1F == 0xD65F_0000 {
            let mut returned: Vec<(String, String)> = results
                .into_iter()
                .filter(|(key, _)| {
                    matches!(key.as_str(), "x0" | "x1" | "v0" | "v1" | "v2" | "v3")
                })
                .collect();
            returned.sort_by(|left, right| left.0.cmp(&right.0));
            if returned.is_empty() {
                return None;
            }
            return Some(
                returned
                    .into_iter()
                    .map(|(key, value)| format!("{key}={value}"))
                    .collect::<Vec<_>>()
                    .join(";"),
            );
        }

        // 别的跳转：不是这种直线 getter
        if word & 0xFC00_0000 == 0x1400_0000
            || word & 0xFF00_0010 == 0x5400_0000
            || word & 0x7E00_0000 == 0x3400_0000
            || word & 0x7E00_0000 == 0x3600_0000
            || matches!(word & 0xFFFF_FC1F, 0xD61F_0000 | 0xD63F_0000)
        {
            return None;
        }

        // LDP Wt / Xt（序言尾声里恢复 callee-saved）
        if word & 0x7FC0_0000 == 0x2940_0000
            || word & 0x7FC0_0000 == 0x28C0_0000
            || word & 0x7FC0_0000 == 0x29C0_0000
        {
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            forget(
                &mut pages,
                &mut addresses,
                &mut klasses,
                &mut parts,
                &mut results,
                rt2,
            );
            continue;
        }

        // MOV / MOVZ
        if word & 0x7FE0_FFE0 == 0x2A00_03E0
            || word & 0xFFE0_FC00 == 0x5280_0000
            || word & 0x7F80_0000 == 0x5280_0000
        {
            forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            continue;
        }

        // 存储只容序言 / 尾声里的栈上存取（基址 sp）与初始化标志（基址是页）：别的写是副作用，那就不是 getter。
        if word & 0x3A00_0000 == 0x3800_0000 || word & 0x3A00_0000 == 0x2800_0000 {
            if word & 0x0040_0000 == 0 && rn != 31 && pages[rn].is_none() {
                return None;
            }
            if word & 0x0040_0000 != 0 {
                // 别的形式的读（前 / 后变址、未缩放位移）：目标寄存器不再是原来的值
                forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
            }
            continue;
        }

        forget(&mut pages, &mut addresses, &mut klasses, &mut parts, &mut results, rd);
    }

    None
}
