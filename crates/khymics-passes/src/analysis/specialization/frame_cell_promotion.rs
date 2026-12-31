//! Port of `Khymics.Decompiler/Analysis/Specialization/FrameCellPromotion.cs`.
//!
//! 帧格提升（mem2reg）：帧上一格的一组读写若自成一体，这一格在这组读写上就是一颗寄存器。

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};
use khymics_core::ir::{MachineOpcode, SsaMethod, SsaOperation};
use khymics_frontend::disasm::instruction_substitution::{
    InstructionSubstitutions, PromotedAccess,
};

use super::super::origins::frame_contents::{FrameContents, FrameDefinitionKind};
use super::super::origins::linear_form::OriginRootKind;
use super::super::origins::origin_analysis::OriginFacts;
use super::super::stack_reload_analysis::operation_key;
use super::runtime_specializer::{attribute, operation_match_key};

pub struct FrameCellPromotion;

struct Node {
    operation: SsaOperation,
    key: usize,
    lane: usize,
    start: i64,
    end: i64,
    is_store: bool,
    vector: bool,
}

fn signed(value: i64) -> String {
    if value >= 0 {
        format!("+{}", value)
    } else {
        format!("{}", value)
    }
}

impl FrameCellPromotion {
    /// 帧格用的伪寄存器从这里起编号。
    pub const FIRST_REGISTER: i32 = 128;

    pub fn plan(
        facts: &OriginFacts,
        frame: &FrameContents,
        address_of: &dyn Fn(&SsaOperation) -> Option<u64>,
        first_register: i32,
        trace: Option<&dyn Fn(&str)>,
        kept_in_memory: Option<&IndexSet<u64>>,
    ) -> IndexMap<u64, PromotedAccess> {
        let empty: IndexMap<u64, PromotedAccess> = IndexMap::default();
        if !frame.is_usable {
            return empty;
        }

        let method = facts.method();
        // NOTE(port): `FrameContents` 按操作数指针认身份，只有方法块里的原操作数认得；
        // 克隆出来的操作数（到达定义、读者表）按值身份对回原物。
        let mut originals: IndexMap<super::runtime_specializer::OperationMatchKey, &SsaOperation> =
            IndexMap::default();
        for block in method.blocks.values() {
            for operation in block.operations.iter() {
                originals
                    .entry(operation_match_key(operation))
                    .or_insert(operation);
            }
        }
        let mut nodes: Vec<Node> = Vec::new();
        let mut first: IndexMap<usize, (usize, SsaOperation)> = IndexMap::default();
        let mut lanes_of: IndexMap<usize, usize> = IndexMap::default();
        let mut dirty: Vec<bool> = Vec::new();
        let mut sites: IndexMap<usize, u64> = IndexMap::default();
        let mut unsupported: Vec<usize> = Vec::new();

        let mut blocks: Vec<_> = method.blocks.values().collect();
        blocks.sort_by_key(|block| block.id.0);
        for block in blocks {
            for operation in block.operations.iter() {
                if !matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store) {
                    continue;
                }
                let Some(lanes) = frame.access_of(operation) else {
                    continue;
                };
                if lanes.is_empty() {
                    continue;
                }

                let site = address_of(operation);
                let (usable, vector) = match site {
                    Some(identity)
                        if !(kept_in_memory.is_some_and(|kept| kept.contains(&identity))) =>
                    {
                        Self::supported(method, operation, &lanes)
                    }
                    _ => (false, false),
                };
                let key = operation_key(operation);
                first.insert(key, (nodes.len(), operation.clone()));
                lanes_of.insert(key, lanes.len());
                sites.insert(key, site.unwrap_or(u64::MAX));
                for (lane, (start, end)) in lanes.iter().enumerate() {
                    nodes.push(Node {
                        operation: operation.clone(),
                        key,
                        lane,
                        start: *start,
                        end: *end,
                        is_store: operation.opcode == MachineOpcode::Store,
                        vector,
                    });
                    dirty.push(!usable);
                    if !usable {
                        unsupported.push(nodes.len() - 1);
                    }
                }
            }
        }

        if nodes.is_empty() {
            return empty;
        }

        let mut reasons: Option<IndexMap<usize, String>> = if trace.is_some() {
            Some(IndexMap::default())
        } else {
            None
        };
        fn mark(
            dirty: &mut [bool],
            reasons: &mut Option<IndexMap<usize, String>>,
            item: usize,
            reason: String,
        ) {
            dirty[item] = true;
            if let Some(reasons) = reasons {
                reasons.entry(item).or_insert(reason);
            }
        }

        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        fn find(parent: &mut [usize], mut item: usize) -> usize {
            while parent[item] != item {
                parent[item] = parent[parent[item]];
                item = parent[item];
            }
            item
        }
        fn union(parent: &mut [usize], left: usize, right: usize) {
            let a = find(parent, left);
            let b = find(parent, right);
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }

        let by_identity: IndexMap<super::runtime_specializer::OperationMatchKey, usize> = first
            .iter()
            .map(|(key, (_, operation))| (operation_match_key(operation), *key))
            .collect();

        // 读：到达的定义必须都是正好写这一格的存储。
        for index in 0..nodes.len() {
            if nodes[index].is_store {
                continue;
            }
            let original = originals[&operation_match_key(&nodes[index].operation)];
            let reaching = frame.reaching_at(original, nodes[index].start, nodes[index].end);
            if reaching.is_empty() {
                mark(
                    &mut dirty,
                    &mut reasons,
                    index,
                    "读之前没有到达的定义".to_string(),
                );
            }
            for definition in &reaching {
                let Some(writer) = &definition.operation else {
                    mark(
                        &mut dirty,
                        &mut reasons,
                        index,
                        format!("读到的可能是 {:?}", definition.kind),
                    );
                    continue;
                };
                if definition.kind != FrameDefinitionKind::Store
                    || !by_identity.contains_key(&operation_match_key(writer))
                {
                    mark(
                        &mut dirty,
                        &mut reasons,
                        index,
                        format!("读到的可能是 {:?}", definition.kind),
                    );
                    continue;
                }
                let writer_key = by_identity[&operation_match_key(writer)];
                let writer_node = first[&writer_key].0;
                let mut matched = false;
                for lane in 0..lanes_of[&writer_key] {
                    let candidate = &nodes[writer_node + lane];
                    if candidate.start < nodes[index].end && candidate.end > nodes[index].start {
                        union(&mut parent, index, writer_node + lane);
                        matched |= candidate.start == nodes[index].start
                            && candidate.end == nodes[index].end;
                        if candidate.start != nodes[index].start
                            || candidate.end != nodes[index].end
                        {
                            mark(
                                &mut dirty,
                                &mut reasons,
                                index,
                                "读到的写不是正好这一格".to_string(),
                            );
                        }
                    }
                }
                if !matched {
                    mark(
                        &mut dirty,
                        &mut reasons,
                        index,
                        "读到的写不是正好这一格".to_string(),
                    );
                }
            }
        }

        // 写：读得到它的必须都是正好读这一格的读指令。
        let writers: Vec<(usize, usize, SsaOperation)> = first
            .iter()
            .map(|(key, (start, operation))| (*key, *start, operation.clone()))
            .collect();
        for (writer_key, writer_node, writer) in &writers {
            if writer.opcode != MachineOpcode::Store {
                continue;
            }
            let count = lanes_of[writer_key];
            let original_writer = originals[&operation_match_key(writer)];
            let Some(readers) = frame.readers_of(original_writer) else {
                for lane in 0..count {
                    mark(
                        &mut dirty,
                        &mut reasons,
                        writer_node + lane,
                        "写进去的字节有说不清的读者".to_string(),
                    );
                }
                continue;
            };
            for reader in &readers {
                let reader_key = by_identity.get(&operation_match_key(reader)).copied();
                if reader.opcode != MachineOpcode::Load || reader_key.is_none() {
                    for lane in 0..count {
                        mark(
                            &mut dirty,
                            &mut reasons,
                            writer_node + lane,
                            format!(
                                "写进去的字节会被 {:?}/{} 读到",
                                reader.opcode,
                                attribute(reader, "mnemonic").unwrap_or_default()
                            ),
                        );
                    }
                    continue;
                }
                let reader_key = reader_key.unwrap();
                let reader_node = first[&reader_key].0;
                for lane in 0..count {
                    let written_start = nodes[writer_node + lane].start;
                    let written_end = nodes[writer_node + lane].end;
                    for read in 0..lanes_of[&reader_key] {
                        let candidate = &nodes[reader_node + read];
                        if candidate.start < written_end && candidate.end > written_start {
                            union(&mut parent, writer_node + lane, reader_node + read);
                            if candidate.start != written_start || candidate.end != written_end {
                                mark(
                                    &mut dirty,
                                    &mut reasons,
                                    writer_node + lane,
                                    "读它的读不是正好这一格".to_string(),
                                );
                            }
                        }
                    }
                }
            }
        }

        // 同一条指令被复制成几条运算（展开时的副本）：各路必须落在同一组里。
        let mut by_site: IndexMap<u64, Vec<usize>> = IndexMap::default();
        for (key, site) in &sites {
            if *site != u64::MAX {
                by_site.entry(*site).or_default().push(*key);
            }
        }
        for copies in by_site.values() {
            for copy in 1..copies.len() {
                let same = lanes_of[&copies[copy]] == lanes_of[&copies[0]];
                for lane in 0..lanes_of[&copies[copy]].min(lanes_of[&copies[0]]) {
                    union(
                        &mut parent,
                        first[&copies[0]].0 + lane,
                        first[&copies[copy]].0 + lane,
                    );
                    if !same {
                        mark(
                            &mut dirty,
                            &mut reasons,
                            first[&copies[0]].0 + lane,
                            "同一条指令的几份副本路数不同".to_string(),
                        );
                    }
                }
            }
        }

        let mut webs: IndexMap<usize, Vec<usize>> = IndexMap::default();
        for index in 0..nodes.len() {
            let root = find(&mut parent, index);
            webs.entry(root).or_default().push(index);
        }

        // 一组分一颗伪寄存器：组里的访存必须都在同一类寄存器上。
        let web_members: Vec<Vec<usize>> = webs.values().cloned().collect();
        for members in &web_members {
            if members.iter().any(|index| nodes[*index].vector)
                && !members
                    .iter()
                    .all(|index| nodes[*index].vector || dirty[*index])
            {
                mark(
                    &mut dirty,
                    &mut reasons,
                    members[0],
                    "同一格既经通用寄存器又经浮点 / 向量寄存器访问".to_string(),
                );
            }
        }

        // 若某帧字节区间已有未提升（dirty）的读写留在内存里，绝不能把同区间里看似 0 读的
        // 初始化写单独提升成死寄存器删掉，否则异常路径上的帧变量恢复会失去支配初始化定义。
        let mut dirty_spans: Vec<(i64, i64)> = Vec::new();
        for members in &web_members {
            if members.iter().any(|index| dirty[*index]) {
                for index in members {
                    dirty_spans.push((nodes[*index].start, nodes[*index].end));
                }
            }
        }
        if !dirty_spans.is_empty() {
            for members in &web_members {
                if members.iter().any(|index| dirty[*index])
                    || members.iter().any(|index| !nodes[*index].is_store)
                {
                    continue;
                }
                for index in members {
                    let node = &nodes[*index];
                    if dirty_spans
                        .iter()
                        .any(|(start, end)| *start < node.end && *end > node.start)
                    {
                        mark(
                            &mut dirty,
                            &mut reasons,
                            *index,
                            "同格存在未提升的读写，保留内存初始化写以维持支配定义".to_string(),
                        );
                        break;
                    }
                }
            }
        }

        if let (Some(reasons_map), Some(trace_fn)) = (&mut reasons, trace) {
            for operation in method
                .blocks
                .values()
                .flat_map(|block| block.operations.iter())
            {
                if matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                ) && let Some(explained) = frame.explain(operation)
                {
                    let target = attribute(operation, "target")
                        .or_else(|| attribute(operation, "managed-call"))
                        .unwrap_or_else(|| "?".to_string());
                    trace_fn(&format!("调用 {} 对帧：{}", target, explained));
                }
            }
            for index in &unsupported {
                reasons_map.entry(*index).or_insert_with(|| {
                    format!(
                        "这条访存的形状不支持（{}）",
                        attribute(&nodes[*index].operation, "mnemonic").unwrap_or_default()
                    )
                });
            }
            for members in web_members
                .iter()
                .filter(|members| members.iter().any(|index| dirty[*index]))
            {
                let mut why: Vec<String> = Vec::new();
                for index in members {
                    if let Some(reason) = reasons_map.get(index)
                        && !why.contains(reason)
                    {
                        why.push(reason.clone());
                    }
                }
                why.truncate(3);
                let first_node = &nodes[members[0]];
                trace_fn(&format!(
                    "帧格 [SP0{}, {} 字节] {} 写 {} 读 不提升：{}",
                    signed(first_node.start),
                    first_node.end - first_node.start,
                    members
                        .iter()
                        .filter(|index| nodes[**index].is_store)
                        .count(),
                    members
                        .iter()
                        .filter(|index| !nodes[**index].is_store)
                        .count(),
                    why.join("；")
                ));
            }
        }

        let mut assigned: IndexMap<usize, i32> = IndexMap::default();
        let mut next = first_register;
        let mut eligible: Vec<&Vec<usize>> = web_members
            .iter()
            .filter(|members| {
                !members.iter().any(|index| dirty[*index])
                    && !Self::saves_callee_saved(facts, &nodes, members)
            })
            .collect();
        eligible.sort_by_key(|members| {
            members
                .iter()
                .map(|index| sites[&nodes[*index].key])
                .min()
                .unwrap_or(0)
        });
        for members in eligible {
            let register = next;
            next += 1;
            for index in members.iter() {
                assigned.insert(*index, register);
            }
            if let Some(trace_fn) = trace {
                let first_node = &nodes[members[0]];
                trace_fn(&format!(
                    "帧格 [SP0{}, {} 字节] {} 写 {} 读 → {}{}",
                    signed(first_node.start),
                    first_node.end - first_node.start,
                    members
                        .iter()
                        .filter(|index| nodes[**index].is_store)
                        .count(),
                    members
                        .iter()
                        .filter(|index| !nodes[**index].is_store)
                        .count(),
                    if first_node.vector { 'v' } else { 'x' },
                    register
                ));
            }
        }

        if assigned.is_empty() {
            return empty;
        }

        let mut plan: IndexMap<u64, PromotedAccess> = IndexMap::default();
        for (key, (start, _operation)) in &first {
            let registers: Vec<i32> = (0..lanes_of[key])
                .map(|lane| assigned.get(&(start + lane)).copied().unwrap_or(-1))
                .collect();
            if registers.iter().any(|register| *register >= 0) {
                plan.insert(sites[key], PromotedAccess::new(registers));
            }
        }
        plan
    }

    fn supported(
        method: &SsaMethod,
        operation: &SsaOperation,
        lanes: &[(i64, i64)],
    ) -> (bool, bool) {
        let mut vector = false;
        let Some(mnemonic) = attribute(operation, "mnemonic") else {
            return (false, false);
        };
        let load = operation.opcode == MachineOpcode::Load;
        let pair = attribute(operation, "pair").as_deref() == Some("true")
            || mnemonic == "ldp"
            || mnemonic == "stp";
        if attribute(operation, "compound").as_deref() == Some("true") && !pair && lanes.len() > 1 {
            return (false, false);
        }
        let arm64 = !khymics_frontend::disasm::call_abi::is_arm32()
            && !khymics_frontend::disasm::call_abi::is_x64();
        let mut access = if arm64 {
            InstructionSubstitutions::promotable_access(&mnemonic)
        } else {
            None
        };
        if access.is_none() {
            if !matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store)
                || lanes.len() != if pair { 2 } else { 1 }
            {
                return (false, false);
            }
            let first_lane_size = lanes[0].1 - lanes[0].0;
            let narrow_attr = if load
                && !operation.outputs.is_empty()
                && method
                    .values
                    .get(&operation.outputs[0])
                    .is_some_and(|out| first_lane_size < i64::from(out.width) / 8)
            {
                Some(first_lane_size as i32)
            } else if !load && matches!(first_lane_size, 1 | 2) {
                Some(first_lane_size as i32)
            } else {
                None
            };
            access = Some((load, narrow_attr, false));
        }
        let Some((reads, narrow, _signed)) = access else {
            return (false, false);
        };
        if reads != load || lanes.len() != if pair { 2 } else { 1 } {
            return (false, false);
        }
        let values: &[khymics_core::ir::SsaValueId] = if load {
            operation.outputs.as_ref()
        } else {
            operation.inputs.as_ref()
        };
        if values.len() < lanes.len() {
            return (false, false);
        }
        let pointer_bits = if khymics_frontend::disasm::call_abi::is_arm32() {
            32
        } else {
            64
        };
        for (lane, (start, end)) in lanes.iter().enumerate() {
            let size = end - start;
            let Some(described) = method.values.get(&values[lane]) else {
                return (false, false);
            };
            let in_vector = Self::is_vector_register(&described.variable);
            if lane > 0 && in_vector != vector {
                return (false, false);
            }
            vector = in_vector;
            if in_vector {
                if narrow.is_some()
                    || !matches!(size, 4 | 8 | 16)
                    || (load && described.width as i64 != size * 8)
                {
                    return (false, false);
                }
                continue;
            }
            if size != narrow.map(|narrow| narrow as i64).unwrap_or(size)
                || !matches!(size, 1 | 2 | 4 | 8)
                || described.width > pointer_bits
            {
                return (false, false);
            }
            if narrow.is_none() && (size < 4 || (load && described.width as i64 != size * 8)) {
                return (false, false);
            }
        }
        (true, vector)
    }

    fn is_vector_register(variable: &str) -> bool {
        let lower = variable.to_ascii_lowercase();
        let bytes = lower.as_bytes();
        if bytes.len() < 2 {
            return false;
        }
        if matches!(bytes[0], b'v' | b's' | b'd' | b'q')
            && bytes[1..].iter().all(|byte| byte.is_ascii_digit())
        {
            return true;
        }
        lower.starts_with("xmm") || lower.starts_with("ymm")
    }

    /// 这组写存的全是入口时目标 ABI callee-saved 寄存器的值。
    fn saves_callee_saved(facts: &OriginFacts, nodes: &[Node], members: &[usize]) -> bool {
        let arm32 = khymics_frontend::disasm::call_abi::is_arm32();
        let mut stores = 0;
        for index in members {
            let node = &nodes[*index];
            if !node.is_store {
                continue;
            }
            stores += 1;
            if node.lane >= node.operation.inputs.len() {
                return false;
            }
            let Some((root, offset)) = facts
                .form_of(node.operation.inputs[node.lane])
                .try_single_root()
            else {
                return false;
            };
            if offset != 0 || root.kind != OriginRootKind::Entry {
                return false;
            }
            let Some(described) = facts.method().values.get(&root.value) else {
                return false;
            };
            let variable = described.variable.to_ascii_lowercase();
            if arm32 {
                if matches!(variable.as_str(), "sp" | "pc" | "cpsr" | "fpscr") {
                    return false;
                }
                if variable == "lr" {
                    continue;
                }
                if let Some(rest) = variable.strip_prefix('r')
                    && let Ok(register) = rest.parse::<i32>()
                {
                    if (4..=11).contains(&register) {
                        continue;
                    }
                    if (0..=3).contains(&register) || register == 12 {
                        return false;
                    }
                    return false;
                }
                if matches!(variable.as_bytes().first(), Some(b's' | b'd' | b'q')) {
                    return false;
                }
                return false;
            }
            if variable == "x30" || variable == "lr" {
                continue;
            }
            let bytes = variable.as_bytes();
            if bytes.len() < 2 || !bytes[1..].iter().all(|byte| byte.is_ascii_digit()) {
                return false;
            }
            let Ok(register) = variable[1..].parse::<i32>() else {
                return false;
            };
            let is_callee_saved_gpr =
                bytes[0] == b'x' && (19..=30).contains(&register);
            let is_callee_saved_simd = matches!(bytes[0], b'v' | b'd')
                && (8..=15).contains(&register)
                && (node.end - node.start) == 8;
            if !is_callee_saved_gpr && !is_callee_saved_simd {
                return false;
            }
        }
        stores > 0
    }
}
