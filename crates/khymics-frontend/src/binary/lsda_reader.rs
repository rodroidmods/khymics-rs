//! Port of `Khymics.Decompiler/Binary/LsdaReader.cs`.

use std::collections::HashSet;

use super::eh_frame_encoding::{
    OMIT_ENCODING, encoded_width, read_byte, read_encoded_address, read_sleb128, read_uleb128,
};
use super::eh_frame_reader::EhFrameReader;
use super::elf_image::ElfImage;
use super::elf_models::ElfSection;
use super::error::BinaryImageError;

/// One record in the action table. A positive `Filter` is a catch whose value is the
/// 1-based index into the type table; `0` is cleanup (no catch, C++ destructors,
/// the managed `finally`); negative is an exception specification list, which C#
/// never emits and which is treated as undecodable.
///
/// il2cpp wraps managed exceptions in `Il2CppExceptionWrapper` before throwing, so
/// what we see here is that C++ type; the managed catch type is only visible from
/// the type tests at the landing pad.
///
/// Type information has three distinct states: an all-zero table entry really has
/// no type filter (`catch(...)`); a non-zero entry that dereferences successfully
/// has `TypeInfoAddress` as the type info address; a non-zero entry whose encoding
/// is indirect but whose slot is 0 in the static image (awaiting a dynamic
/// relocation) leaves `TypeInfoResolved` false and `TypeInfoAddress` as only the
/// slot address. Treating the third as the first would report "cannot read" as
/// "catches anything".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LsdaAction {
    pub filter: i64,
    pub type_info_address: u64,
    pub type_info_resolved: bool,
}

impl LsdaAction {
    pub fn new(filter: i64, type_info_address: u64, type_info_resolved: bool) -> Self {
        Self {
            filter,
            type_info_address,
            type_info_resolved,
        }
    }

    /// Cleanup only, no catch.
    pub fn is_cleanup(&self) -> bool {
        self.filter == 0
    }

    /// Confirmed to have no type filter: the table entry itself is empty.
    pub fn catches_anything(&self) -> bool {
        self.filter > 0 && self.type_info_resolved && self.type_info_address == 0
    }
}

/// A call-site record: if the interval starting at `Start` of length `Length`
/// throws, control transfers to `LandingPad`. A zero landing pad means the interval
/// does not catch and the exception propagates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LsdaCallSite {
    pub start: u64,
    pub length: u64,
    pub landing_pad: u64,
    pub action_offset: u64,
    pub actions: Vec<LsdaAction>,
}

impl LsdaCallSite {
    pub fn new(
        start: u64,
        length: u64,
        landing_pad: u64,
        action_offset: u64,
        actions: Vec<LsdaAction>,
    ) -> Self {
        Self {
            start,
            length,
            landing_pad,
            action_offset,
            actions,
        }
    }

    pub fn end(&self) -> Result<u64, BinaryImageError> {
        self.start
            .checked_add(self.length)
            .ok_or(BinaryImageError::Overflow)
    }

    pub fn covers(&self, address: u64) -> bool {
        address >= self.start && address - self.start < self.length
    }

    /// Has a landing pad but does not catch: a cleanup path (including
    /// `ActionOffset == 0` or an explicit cleanup chain whose actions are all
    /// `Filter == 0`), i.e. the managed `finally`.
    pub fn is_cleanup_only(&self) -> bool {
        self.landing_pad != 0
            && (self.action_offset == 0
                || (!self.actions.is_empty()
                    && self.actions.iter().all(|action| action.is_cleanup())))
    }

    /// Confirmed to catch anything (the type table entry is empty).
    pub fn catches_anything(&self) -> bool {
        self.actions.iter().any(|action| action.catches_anything())
    }

    /// Catches, but the type info sits in an indirect slot unreadable from the
    /// static image.
    pub fn has_unresolved_catch_type(&self) -> bool {
        self.actions
            .iter()
            .any(|action| action.filter > 0 && !action.type_info_resolved)
    }
}

/// An LSDA table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LsdaTable {
    pub address: u64,
    pub landing_pad_base: u64,
    pub call_sites: Vec<LsdaCallSite>,
    pub type_encoding: u8,
    pub type_table_base: u64,
}

impl LsdaTable {
    pub fn new(
        address: u64,
        landing_pad_base: u64,
        call_sites: Vec<LsdaCallSite>,
        type_encoding: u8,
        type_table_base: u64,
    ) -> Self {
        Self {
            address,
            landing_pad_base,
            call_sites,
            type_encoding,
            type_table_base,
        }
    }

    /// All distinct landing pad addresses in this function; exception edges target them.
    pub fn landing_pads(&self) -> Vec<u64> {
        let mut pads: Vec<u64> = self
            .call_sites
            .iter()
            .filter(|site| site.landing_pad != 0)
            .map(|site| site.landing_pad)
            .collect();
        pads.sort_unstable();
        pads.dedup();
        pads
    }
}

// LSDA fields share the DWARF pointer encodings with .eh_frame, so this hangs off the
// same partial class to reuse the primitives.
impl EhFrameReader {
    /// Parse one LSDA table in `.gcc_except_table`. `function_start` is the base for
    /// call-site offsets and landing-pad offsets when the table does not state
    /// `lpStart` explicitly (the DWARF default). The table must prove itself: call-site
    /// ranges must fall inside the function body, or decoding fails and returns `None`
    /// rather than guessing.
    pub fn try_read_lsda(
        image: &ElfImage,
        lsda_address: u64,
        function_start: u64,
        function_end: u64,
    ) -> Option<LsdaTable> {
        let except_sections: Vec<&ElfSection> = image
            .sections
            .iter()
            .filter(|section| {
                section.name == ".gcc_except_table"
                    || section.name.starts_with(".gcc_except_table.")
            })
            .collect();

        let available: i32;
        if !except_sections.is_empty() {
            let mut matched: Option<&ElfSection> = None;
            for section in &except_sections {
                let end = section.address.checked_add(section.size)?;
                if lsda_address >= section.address && lsda_address < end {
                    matched = Some(section);
                    break;
                }
            }

            let matched = matched?;
            available = i32::try_from(
                matched
                    .address
                    .checked_add(matched.size)?
                    .checked_sub(lsda_address)?,
            )
            .ok()?;
        } else {
            // Section-stripped, or the linker merged LSDA into .rodata: read from the
            // read-only PT_LOAD segment.
            let segment = image
                .load_segments
                .iter()
                .find(|segment| segment.contains_file_address(lsda_address))?;
            let remaining = segment.file_size - (lsda_address - segment.virtual_address);
            available = i32::try_from(std::cmp::min(remaining, 64 * 1024)).ok()?;
        }

        let data = image.read_bytes(lsda_address, available).ok()?;
        parse_lsda(data, image, lsda_address, function_start, function_end)
    }
}

fn parse_lsda(
    data: &[u8],
    image: &ElfImage,
    lsda_address: u64,
    function_start: u64,
    function_end: u64,
) -> Option<LsdaTable> {
    parse_lsda_inner(data, image, lsda_address, function_start, function_end)
        .ok()
        .flatten()
}

fn parse_lsda_inner(
    data: &[u8],
    image: &ElfImage,
    lsda_address: u64,
    function_start: u64,
    function_end: u64,
) -> Result<Option<LsdaTable>, BinaryImageError> {
    let mut cursor = 0usize;
    let end = data.len();

    let lp_start_encoding = read_byte(data, &mut cursor, end, "LSDA lpStart 编码")?;
    let mut landing_pad_base = function_start;
    if lp_start_encoding != OMIT_ENCODING {
        let lp_start_address = lsda_address
            .checked_add(cursor as u64)
            .ok_or(BinaryImageError::Overflow)?;
        landing_pad_base = read_encoded_address(
            data,
            &mut cursor,
            end,
            lp_start_encoding,
            image.pointer_size(),
            lp_start_address,
            image,
            Some(function_start),
            None,
        )?;
    }

    // The type table grows downward from ttypeBase and the action table upward from
    // the end of the call-site table; they grow toward each other. Recording ttypeBase
    // both locates catch types and gives the action table a reliable upper bound.
    let ttype_encoding = read_byte(data, &mut cursor, end, "LSDA ttype 编码")?;
    let mut type_table_base: Option<usize> = None;
    if ttype_encoding != OMIT_ENCODING {
        let ttype_offset = read_uleb128(data, &mut cursor, end, "LSDA ttype 偏移")?;
        if ttype_offset > (end - cursor) as u64 {
            return Ok(None);
        }

        type_table_base = Some(cursor + ttype_offset as usize);
    }

    let call_site_encoding = read_byte(data, &mut cursor, end, "LSDA 调用点编码")?;
    if call_site_encoding == OMIT_ENCODING {
        return Ok(None);
    }

    let table_length = read_uleb128(data, &mut cursor, end, "LSDA 调用点表长度")?;
    if table_length > (end - cursor) as u64 {
        return Ok(None);
    }

    // Call-site table entries are plain offsets relative to lpStart, not subject to
    // pcrel-style relocations, so take only the format bits of the encoding and mask
    // off the application bits.
    let offset_encoding = call_site_encoding & 0x0F;
    let table_end = cursor + table_length as usize;
    let action_table_end = type_table_base.unwrap_or(end);
    if action_table_end < table_end {
        return Ok(None);
    }

    let mut sites: Vec<LsdaCallSite> = Vec::new();
    while cursor < table_end {
        let start = read_encoded_address(
            data,
            &mut cursor,
            table_end,
            offset_encoding,
            image.pointer_size(),
            0,
            image,
            None,
            None,
        )?;
        let length = read_encoded_address(
            data,
            &mut cursor,
            table_end,
            offset_encoding,
            image.pointer_size(),
            0,
            image,
            None,
            None,
        )?;
        let landing_pad = read_encoded_address(
            data,
            &mut cursor,
            table_end,
            offset_encoding,
            image.pointer_size(),
            0,
            image,
            None,
            None,
        )?;
        let action = read_uleb128(data, &mut cursor, table_end, "LSDA 动作偏移")?;

        // Itanium C++ ABI (libcxxabi scan_eh_tab): the call-site start is always
        // relative to functionStart, while the landing pad is relative to
        // landingPadBase (functionStart when lpStart is omitted; the cold-segment base
        // when hot/cold splitting is used).
        let absolute_start = function_start
            .checked_add(start)
            .ok_or(BinaryImageError::Overflow)?;
        if absolute_start < function_start
            || absolute_start
                .checked_add(length)
                .ok_or(BinaryImageError::Overflow)?
                > function_end
        {
            return Ok(None);
        }

        let absolute_landing_pad = if landing_pad == 0 {
            0
        } else {
            landing_pad_base
                .checked_add(landing_pad)
                .ok_or(BinaryImageError::Overflow)?
        };
        if absolute_landing_pad != 0
            && (absolute_landing_pad < function_start || absolute_landing_pad >= function_end)
        {
            // Only when the LSDA declares an explicit separate lpStart (hot/cold
            // splitting) may a landing pad fall outside the function in an executable
            // cold segment; with the default omitted lpStart, an out-of-range landing
            // pad always means the table is corrupt.
            if lp_start_encoding == OMIT_ENCODING
                || !image.load_segments.iter().any(|segment| {
                    segment.is_executable() && segment.contains_file_address(absolute_landing_pad)
                })
            {
                return Ok(None);
            }
        }

        let Some(actions) = read_action_chain(
            data,
            image,
            lsda_address,
            table_end,
            action_table_end,
            ttype_encoding,
            type_table_base,
            action,
        ) else {
            return Ok(None);
        };

        sites.push(LsdaCallSite::new(
            absolute_start,
            length,
            absolute_landing_pad,
            action,
            actions,
        ));
    }

    if cursor == table_end {
        Ok(Some(LsdaTable::new(
            lsda_address,
            landing_pad_base,
            sites,
            ttype_encoding,
            match type_table_base {
                Some(base) => lsda_address
                    .checked_add(base as u64)
                    .ok_or(BinaryImageError::Overflow)?,
                None => 0,
            },
        )))
    } else {
        Ok(None)
    }
}

/// Read every action of one call site along the action chain. Each record on the
/// chain is two sleb128 values (filter, relative displacement to the next record);
/// the displacement is relative to its own field position, and 0 ends the chain.
///
/// Returning `None` means the decode cannot prove itself — out-of-range position, a
/// cycle, or a shape managed code cannot produce. The caller then discards the whole
/// table, preferring no exception facts over half-true intervals.
fn read_action_chain(
    data: &[u8],
    image: &ElfImage,
    lsda_address: u64,
    action_table_start: usize,
    action_table_end: usize,
    ttype_encoding: u8,
    type_table_base: Option<usize>,
    action_offset: u64,
) -> Option<Vec<LsdaAction>> {
    if action_offset == 0 {
        return Some(Vec::new());
    }

    if action_offset > (action_table_end - action_table_start) as u64 {
        return None;
    }

    let mut actions: Vec<LsdaAction> = Vec::new();
    let mut visited: HashSet<usize> = HashSet::new();
    let mut position = action_table_start + (action_offset - 1) as usize;
    loop {
        if position < action_table_start
            || position >= action_table_end
            || !visited.insert(position)
        {
            return None;
        }

        let mut cursor = position;
        let filter = read_sleb128(data, &mut cursor, action_table_end, "LSDA 动作过滤器").ok()?;
        let next_field = cursor;
        let next = read_sleb128(data, &mut cursor, action_table_end, "LSDA 动作链位移").ok()?;

        let (address, resolved) = read_type_info(
            data,
            image,
            lsda_address,
            ttype_encoding,
            type_table_base,
            filter,
        )?;

        actions.push(LsdaAction::new(filter, address, resolved));
        if next == 0 {
            return Some(actions);
        }

        let following = (next_field as i64).wrapping_add(next);
        if following < action_table_start as i64 || following >= action_table_end as i64 {
            return None;
        }

        position = following as usize;
    }
}

/// Fetch the type table entry the filter points at. The index is 1-based, counted
/// downward from ttypeBase.
///
/// An all-zero entry is legal and means "no type filter"; it must not be treated as
/// an address for pcrel and indirect dereference, or the type table entry's own
/// address would be mistaken for the type.
///
/// A non-zero entry with an indirect encoding is dereferenced after computing the
/// slot address. The slot being 0 in the static image is normal — it awaits a dynamic
/// relocation — and must be reported as "unresolved" with the slot address, never
/// opportunistically as `catch(...)`.
fn read_type_info(
    data: &[u8],
    image: &ElfImage,
    lsda_address: u64,
    ttype_encoding: u8,
    type_table_base: Option<usize>,
    filter: i64,
) -> Option<(u64, bool)> {
    // Cleanup records do not reference the type table.
    if filter == 0 {
        return Some((0, true));
    }

    // A negative filter is a C++ exception spec / noexcept list: keep it as a
    // non-catching action that cannot match a managed type; do not discard the whole
    // table's other normal catch/cleanup actions.
    if filter < 0 {
        return Some((0, true));
    }

    let base = type_table_base?;
    if ttype_encoding == OMIT_ENCODING {
        return None;
    }

    let width = encoded_width(ttype_encoding & 0x0F, image.pointer_size()).ok()?;

    let delta = filter.checked_mul(width as i64)?;
    let delta = i32::try_from(delta).ok()?;
    let offset = base as i64 - i64::from(delta);
    if offset < 0 || width > data.len() - offset as usize {
        return None;
    }

    let offset = offset as usize;
    if data[offset..offset + width].iter().all(|&byte| byte == 0) {
        return Some((0, true));
    }

    let entry_end = offset + width;
    let field_address = lsda_address.checked_add(offset as u64)?;

    // Read once without indirect to get the address from which the type info should be
    // fetched.
    let mut cursor = offset;
    let slot = read_encoded_address(
        data,
        &mut cursor,
        entry_end,
        ttype_encoding & 0x7F,
        image.pointer_size(),
        field_address,
        image,
        None,
        None,
    )
    .ok()?;
    if ttype_encoding & 0x80 == 0 {
        return Some((slot, true));
    }

    cursor = offset;
    match read_encoded_address(
        data,
        &mut cursor,
        entry_end,
        ttype_encoding,
        image.pointer_size(),
        field_address,
        image,
        None,
        None,
    ) {
        Err(_) => Some((slot, false)),
        Ok(0) => Some((slot, false)),
        Ok(resolved) => Some((resolved, true)),
    }
}
