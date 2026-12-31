//! Port of `Khymics.Decompiler/Structuring/ControlFlowAnalysis.cs` (546 lines):
//! 支配集 / 后支配集（Cooper–Harvey–Kennedy 迭代）、自然循环检测与
//! 可约性判定（Hecht–Ullman：去掉支配回边后剩余前向边成 DAG）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use super::control_flow_graph::{ControlFlowGraph, StructuredControlFlowEdge, StructuredEdgeKind};

/// C# `NaturalLoop` 记录。
#[derive(Clone, Debug)]
pub struct NaturalLoop {
    pub header: i32,
    pub nodes: IndexSet<i32>,
    pub latches: IndexSet<i32>,
    pub exits: Arc<[StructuredControlFlowEdge]>,
}

/// C# `ControlFlowAnalysis` 类（语义级图的支配/循环分析结果）。
#[derive(Clone, Debug)]
pub struct ControlFlowAnalysis {
    dominators: IndexMap<i32, IndexSet<i32>>,
    post_dominators: IndexMap<i32, IndexSet<i32>>,
    loops: IndexMap<i32, NaturalLoop>,
    is_irreducible: bool,
}

impl ControlFlowAnalysis {
    pub fn dominators(&self) -> &IndexMap<i32, IndexSet<i32>> {
        &self.dominators
    }

    pub fn post_dominators(&self) -> &IndexMap<i32, IndexSet<i32>> {
        &self.post_dominators
    }

    pub fn loops(&self) -> &IndexMap<i32, NaturalLoop> {
        &self.loops
    }

    pub fn is_irreducible(&self) -> bool {
        self.is_irreducible
    }

    /// C# `Analyze`。
    pub fn analyze(graph: &ControlFlowGraph) -> ControlFlowAnalysis {
        let dominators = Self::compute_dominators(graph);
        let post_dominators = Self::compute_post_dominators(graph, &dominators);
        let normal_dominators = Self::compute_normal_dominators(graph);
        let loops = Self::find_natural_loops(graph, &normal_dominators);
        let analysis = ControlFlowAnalysis {
            dominators,
            post_dominators,
            loops,
            // 可归约性只看普通边（见 ComputeNormalDominators 说明）。
            is_irreducible: Self::find_irreducible_component(graph, &normal_dominators),
        };
        if crate::cached_env!("IL2CPP_TRACE_LOOPS") == Some("1") {
            // 诊断：自然循环表（头 → 节点）与控制流块清单。
            let mut loop_parts: Vec<String> = Vec::new();
            let mut loop_keys: Vec<i32> = analysis.loops.keys().copied().collect();
            loop_keys.sort_unstable();
            for key in loop_keys {
                let natural = &analysis.loops[&key];
                let mut nodes: Vec<i32> = natural.nodes.iter().copied().collect();
                nodes.sort_unstable();
                let mut latches: Vec<i32> = natural.latches.iter().copied().collect();
                latches.sort_unstable();
                loop_parts.push(format!(
                    "B{}=>[{}](latch:[{}])",
                    key,
                    nodes
                        .iter()
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    latches
                        .iter()
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ));
            }
            eprintln!("[loops] {}", loop_parts.join("; "));
        }
        analysis
    }

    /// C# `NearestCommonPostDominator`。
    pub fn nearest_common_post_dominator(&self, left: i32, right: i32) -> Option<i32> {
        let left_set = self.post_dominators.get(&left)?;
        let right_set = self.post_dominators.get(&right)?;
        let mut common: Vec<i32> = left_set
            .iter()
            .copied()
            .filter(|item| right_set.contains(item))
            .collect();
        common.sort_by(|a, b| {
            let count_a = self.post_dominators.get(a).map_or(0, |set| set.len());
            let count_b = self.post_dominators.get(b).map_or(0, |set| set.len());
            count_b.cmp(&count_a).then(a.cmp(b))
        });
        common.into_iter().next()
    }

    /// C# `ComputeDominators`：支配关系算在含异常边可达集上。
    fn compute_dominators(graph: &ControlFlowGraph) -> IndexMap<i32, IndexSet<i32>> {
        Self::dominator_sets(
            graph.reachable_with_exceptions(),
            &[graph.entry_block()],
            &|id| {
                graph
                    .nodes()
                    .get(&id)
                    .map(|node| node.predecessors().iter().map(|edge| edge.source).collect())
                    .unwrap_or_default()
            },
        )
    }

    /// C# `ComputeNormalDominators`（internal）：只走普通边的支配集。
    pub(crate) fn compute_normal_dominators(
        graph: &ControlFlowGraph,
    ) -> IndexMap<i32, IndexSet<i32>> {
        Self::dominator_sets(graph.reachable(), &[graph.entry_block()], &|id| {
            graph
                .nodes()
                .get(&id)
                .map(|node| {
                    node.predecessors()
                        .iter()
                        .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
                        .map(|edge| edge.source)
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// C# `DominatorSets`（internal）：三种支配集共用的 Cooper–Harvey–Kennedy
    /// 直接支配者迭代 + 沿支配树拼集合；虚根到不了的块保持全集。
    pub(crate) fn dominator_sets(
        universe: &IndexSet<i32>,
        roots: &[i32],
        inputs: &dyn Fn(i32) -> Vec<i32>,
    ) -> IndexMap<i32, IndexSet<i32>> {
        let mut from: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut to: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for id in universe.iter().copied() {
            to.entry(id).or_default();
        }
        let mut sorted_universe: Vec<i32> = universe.iter().copied().collect();
        sorted_universe.sort_unstable();
        for id in &sorted_universe {
            let mut sources: Vec<i32> = Vec::new();
            for source in inputs(*id) {
                if universe.contains(&source) && !sources.contains(&source) {
                    sources.push(source);
                }
            }
            for source in &sources {
                to.get_mut(source)
                    .expect("source in universe has a to-entry")
                    .push(*id);
            }
            from.insert(*id, sources);
        }

        let mut starts_set: HashSet<i32> = HashSet::new();
        for root in roots {
            if universe.contains(root) {
                starts_set.insert(*root);
            }
        }
        for id in universe.iter().copied() {
            if from[&id].is_empty() {
                starts_set.insert(id);
            }
        }
        let mut starts: Vec<i32> = starts_set.iter().copied().collect();
        starts.sort_unstable();

        // 从虚根深度优先编后序号，虚根取最大号；非递归。
        let mut number: IndexMap<i32, i32> = IndexMap::new();
        let mut order: Vec<i32> = Vec::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = Vec::new();
        for start in &starts {
            if !visited.insert(*start) {
                continue;
            }
            pending.push((*start, 0));
            while let Some(top) = pending.last_mut() {
                let node = top.0;
                let next_index = top.1;
                let targets = &to[&node];
                if next_index < targets.len() {
                    top.1 += 1;
                    let target = targets[next_index];
                    if visited.insert(target) {
                        pending.push((target, 0));
                    }
                    continue;
                }
                pending.pop();
                number.insert(node, order.len() as i32);
                order.push(node);
            }
        }

        let virtual_root = order.len() as i32;
        let mut immediate: Vec<i32> = vec![-1; order.len() + 1];
        immediate[virtual_root as usize] = virtual_root;
        for start in &starts {
            if let Some(&num) = number.get(start) {
                immediate[num as usize] = virtual_root;
            }
        }

        fn intersect(immediate: &[i32], mut left: i32, mut right: i32) -> i32 {
            while left != right {
                while left < right {
                    left = immediate[left as usize];
                }
                while right < left {
                    right = immediate[right as usize];
                }
            }
            left
        }

        let mut changed = true;
        while changed {
            changed = false;
            for index in (0..order.len() as i32).rev() {
                if starts_set.contains(&order[index as usize]) {
                    continue;
                }
                let mut found: i32 = -1;
                for source in &from[&order[index as usize]] {
                    if let Some(&input) = number.get(source)
                        && immediate[input as usize] >= 0
                    {
                        found = if found < 0 {
                            input
                        } else {
                            intersect(&immediate, input, found)
                        };
                    }
                }
                if found != immediate[index as usize] {
                    immediate[index as usize] = found;
                    changed = true;
                }
            }
        }

        // 逆后序里直接支配者总在前面；子集合在父集合上加一个元素。
        let mut sets: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        for index in (0..order.len() as i32).rev() {
            let node = order[index as usize];
            let set = if immediate[index as usize] == virtual_root {
                IndexSet::from([node])
            } else {
                let parent = order[immediate[index as usize] as usize];
                let mut set = sets[&parent].clone();
                set.insert(node);
                set
            };
            sets.insert(node, set);
        }

        for id in universe.iter().copied() {
            sets.entry(id).or_insert_with(|| universe.clone());
        }

        sets
    }

    /// C# `ComputePostDominators`：后支配以汇聚点（无普通后继的块）为起点；
    /// 走不到出口的子图按汇点 SCC 的最外层 latch 补起点，补到每块都走得到起点。
    fn compute_post_dominators(
        graph: &ControlFlowGraph,
        dominators: &IndexMap<i32, IndexSet<i32>>,
    ) -> IndexMap<i32, IndexSet<i32>> {
        let universe = graph.reachable_with_exceptions().clone();
        let successors_of = |graph: &ControlFlowGraph, universe: &IndexSet<i32>, id: i32| {
            let mut out: Vec<i32> = Vec::new();
            if let Some(node) = graph.node(id) {
                for edge in node.normal_successors() {
                    if universe.contains(&edge.target) && !out.contains(&edge.target) {
                        out.push(edge.target);
                    }
                }
            }
            out
        };
        let mut exits: HashSet<i32> = universe
            .iter()
            .copied()
            .filter(|id| successors_of(graph, &universe, *id).is_empty())
            .collect();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        for id in universe.iter().copied() {
            predecessors.entry(id).or_default();
        }
        for id in universe.iter().copied() {
            for target in successors_of(graph, &universe, id) {
                predecessors
                    .get_mut(&target)
                    .expect("target in universe")
                    .push(id);
            }
        }

        for _round in 0..=universe.len() {
            let mut reaching: HashSet<i32> = exits.clone();
            let mut pending: Vec<i32> = exits.iter().copied().collect();
            while let Some(current) = pending.pop() {
                for source in &predecessors[&current] {
                    if reaching.insert(*source) {
                        pending.push(*source);
                    }
                }
            }

            let mut stuck: HashSet<i32> = universe
                .iter()
                .copied()
                .filter(|id| !reaching.contains(id))
                .collect();
            if stuck.is_empty() {
                break;
            }

            let mut stuck_sorted: Vec<i32> = stuck.iter().copied().collect();
            stuck_sorted.sort_unstable();
            let components = Self::strongly_connected_components(&stuck_sorted, &|id| {
                successors_of(graph, &universe, id)
                    .into_iter()
                    .filter(|target| stuck.contains(target))
                    .collect()
            });
            let mut owner: IndexMap<i32, usize> = IndexMap::new();
            for (index, component) in components.iter().enumerate() {
                for member in component {
                    owner.insert(*member, index);
                }
            }

            let mut added = false;
            for (index, component) in components.iter().enumerate() {
                if component.iter().any(|member| {
                    successors_of(graph, &universe, *member)
                        .iter()
                        .any(|target| stuck.contains(target) && owner[target] != index)
                }) {
                    continue;
                }

                // 分量的头支配分量里每一块（可约环）；指回头的边的源就是最外层循环的 latch。
                let mut component_sorted: Vec<i32> = component.iter().copied().collect();
                component_sorted.sort_unstable();
                let header = component_sorted.iter().copied().find(|candidate| {
                    component.iter().all(|member| {
                        dominators
                            .get(member)
                            .is_some_and(|dominating| dominating.contains(candidate))
                    })
                });
                let latches: Vec<i32> = if let Some(head) = header {
                    component
                        .iter()
                        .copied()
                        .filter(|member| successors_of(graph, &universe, *member).contains(&head))
                        .collect()
                } else {
                    component
                        .iter()
                        .copied()
                        .filter(|member| {
                            successors_of(graph, &universe, *member)
                                .iter()
                                .any(|target| {
                                    component.contains(target)
                                        && dominators
                                            .get(member)
                                            .is_some_and(|dominating| dominating.contains(target))
                                })
                        })
                        .collect()
                };
                let to_add: Vec<i32> = if latches.is_empty() {
                    component.iter().copied().collect()
                } else {
                    latches
                };
                for latch in to_add {
                    added |= exits.insert(latch);
                }
            }

            if !added {
                exits.extend(stuck.drain());
                break;
            }
        }

        Self::dominator_sets(
            &universe,
            &exits.iter().copied().collect::<Vec<i32>>(),
            &|id| {
                graph
                    .nodes()
                    .get(&id)
                    .map(|node| {
                        node.normal_successors()
                            .iter()
                            .map(|edge| edge.target)
                            .collect()
                    })
                    .unwrap_or_default()
            },
        )
    }

    fn find_natural_loops(
        graph: &ControlFlowGraph,
        dominators: &IndexMap<i32, IndexSet<i32>>,
    ) -> IndexMap<i32, NaturalLoop> {
        let mut by_header: IndexMap<i32, (IndexSet<i32>, IndexSet<i32>)> = IndexMap::new();
        for id in graph.reachable().iter().copied() {
            let Some(node) = graph.node(id) else {
                continue;
            };
            for edge in node.normal_successors().iter().cloned().collect::<Vec<_>>() {
                if !graph.reachable().contains(&edge.target) {
                    continue;
                }
                let dominated = dominators
                    .get(&edge.source)
                    .is_some_and(|doms| doms.contains(&edge.target));
                if !dominated {
                    continue;
                }
                let entry = by_header.entry(edge.target).or_default();
                entry.0.insert(edge.target);
                entry.1.insert(edge.source);
                let mut pending: Vec<i32> = vec![edge.source];
                while let Some(current) = pending.pop() {
                    // C# 在回边处理里先 Add(edge.Source) 再展开：首个 current 即 latch，
                    // 其 Nodes.Add 在 C# 中已于外层完成（loop.Nodes.Add(edge.Target) 后
                    // pending 从 edge.Source 开始，栈顶首次 Add(Source) 会插入）。
                    let already = by_header
                        .get(&edge.target)
                        .expect("loop exists")
                        .0
                        .contains(&current);
                    if already {
                        continue;
                    }
                    by_header
                        .get_mut(&edge.target)
                        .expect("loop exists")
                        .0
                        .insert(current);
                    if let Some(current_node) = graph.node(current) {
                        for predecessor in current_node.predecessors().iter() {
                            if predecessor.kind != StructuredEdgeKind::Exception
                                && graph.reachable().contains(&predecessor.source)
                                && predecessor.source != edge.target
                            {
                                pending.push(predecessor.source);
                            }
                        }
                    }
                }
            }
        }

        by_header
            .into_iter()
            .map(|(header, (nodes, latches))| {
                let nodes_set: IndexSet<i32> = nodes;
                let mut exits: Vec<StructuredControlFlowEdge> = Vec::new();
                for id in nodes_set.iter().copied() {
                    if let Some(node) = graph.node(id) {
                        for edge in node.normal_successors() {
                            if !nodes_set.contains(&edge.target) {
                                exits.push(edge.clone());
                            }
                        }
                    }
                }
                (
                    header,
                    NaturalLoop {
                        header,
                        nodes: nodes_set,
                        latches,
                        exits: Arc::from(exits),
                    },
                )
            })
            .collect()
    }

    /// Hecht–Ullman 精确可约性判定：去掉全部支配回边后剩余普通前向边成 DAG。
    fn find_irreducible_component(
        graph: &ControlFlowGraph,
        dominators: &IndexMap<i32, IndexSet<i32>>,
    ) -> bool {
        // 0 = 未访问，1 = 灰（在栈中），2 = 黑（已完成）。
        let mut color: IndexMap<i32, u8> = IndexMap::new();
        let forward_edges = |u: i32| -> Vec<i32> {
            let Some(dom) = dominators.get(&u) else {
                return Vec::new();
            };
            let mut out: Vec<i32> = Vec::new();
            if let Some(node) = graph.node(u) {
                for edge in node.normal_successors() {
                    if graph.reachable().contains(&edge.target)
                        && !dom.contains(&edge.target)
                        && !out.contains(&edge.target)
                    {
                        out.push(edge.target);
                    }
                }
            }
            out
        };

        for start in graph.reachable().iter().copied().collect::<Vec<_>>() {
            if color.get(&start).copied().unwrap_or(0) != 0 {
                continue;
            }
            color.insert(start, 1);
            let mut stack: Vec<(i32, Vec<i32>, usize)> = vec![(start, forward_edges(start), 0)];
            while let Some(top) = stack.last_mut() {
                let (u, succs, idx) = (&top.0, &top.1, &mut top.2);
                let u = *u;
                if *idx < succs.len() {
                    let v = succs[*idx];
                    *idx += 1;
                    let state = color.get(&v).copied().unwrap_or(0);
                    if state == 1 {
                        return true;
                    }
                    if state == 0 {
                        color.insert(v, 1);
                        let v_edges = forward_edges(v);
                        stack.push((v, v_edges, 0));
                    }
                } else {
                    color.insert(u, 2);
                    stack.pop();
                }
            }
        }
        false
    }

    /// C# `StronglyConnectedComponents(graph)` 私有重载（普通边可达子图）。
    #[allow(dead_code)]
    pub(crate) fn strongly_connected_components_of(graph: &ControlFlowGraph) -> Vec<HashSet<i32>> {
        let mut roots: Vec<i32> = graph.reachable().iter().copied().collect();
        roots.sort_unstable();
        Self::strongly_connected_components(&roots, &|id| {
            graph
                .nodes()
                .get(&id)
                .map(|node| {
                    node.normal_successors()
                        .iter()
                        .map(|edge| edge.target)
                        .filter(|target| graph.reachable().contains(target))
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// Tarjan 强连通分量（非递归写法，访问次序与递归版相同）。
    pub(crate) fn strongly_connected_components(
        roots: &[i32],
        successors: &dyn Fn(i32) -> Vec<i32>,
    ) -> Vec<HashSet<i32>> {
        let mut index_counter: i32 = 0;
        let mut indexes: IndexMap<i32, i32> = IndexMap::new();
        let mut low_links: IndexMap<i32, i32> = IndexMap::new();
        let mut stack: Vec<i32> = Vec::new();
        let mut on_stack: HashSet<i32> = HashSet::new();
        let mut result: Vec<HashSet<i32>> = Vec::new();
        let mut work: Vec<(i32, Vec<i32>, usize)> = Vec::new();

        fn enter(
            node: i32,
            successors: &dyn Fn(i32) -> Vec<i32>,
            index_counter: &mut i32,
            indexes: &mut IndexMap<i32, i32>,
            low_links: &mut IndexMap<i32, i32>,
            stack: &mut Vec<i32>,
            on_stack: &mut HashSet<i32>,
            work: &mut Vec<(i32, Vec<i32>, usize)>,
        ) {
            let index = *index_counter;
            *index_counter += 1;
            indexes.insert(node, index);
            low_links.insert(node, index);
            stack.push(node);
            on_stack.insert(node);
            work.push((node, successors(node), 0));
        }

        for root in roots {
            if indexes.contains_key(root) {
                continue;
            }
            enter(
                *root,
                successors,
                &mut index_counter,
                &mut indexes,
                &mut low_links,
                &mut stack,
                &mut on_stack,
                &mut work,
            );
            while let Some(top) = work.last_mut() {
                let node = top.0;
                if top.2 < top.1.len() {
                    let target = top.1[top.2];
                    top.2 += 1;
                    if !indexes.contains_key(&target) {
                        enter(
                            target,
                            successors,
                            &mut index_counter,
                            &mut indexes,
                            &mut low_links,
                            &mut stack,
                            &mut on_stack,
                            &mut work,
                        );
                    } else if on_stack.contains(&target) {
                        let low = low_links[&node].min(indexes[&target]);
                        low_links.insert(node, low);
                    }
                    continue;
                }
                work.pop();
                if let Some(parent) = work.last() {
                    let parent_node = parent.0;
                    let low = low_links[&parent_node].min(low_links[&node]);
                    low_links.insert(parent_node, low);
                }
                if low_links[&node] != indexes[&node] {
                    continue;
                }
                let mut component: HashSet<i32> = HashSet::new();
                loop {
                    let item = stack.pop().expect("tarjan stack non-empty");
                    on_stack.remove(&item);
                    component.insert(item);
                    if item == node {
                        break;
                    }
                }
                result.push(component);
            }
        }
        result
    }
}
