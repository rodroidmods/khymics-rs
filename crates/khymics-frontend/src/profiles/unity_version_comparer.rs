//! Port of `UnityVersionComparer` from `Khymics.Decompiler/Profiles/UnitySourceCatalog.cs`.
//!
//! The C# regex is `^(major)\.(minor)\.(patch)(?:([abfp])(build))?$`; parsed by hand here.

use std::cmp::Ordering;

pub struct UnityVersionComparer;

fn parse_parts(version: &str) -> Option<Vec<i32>> {
    let (numeric, channel, build) = {
        let mut split_at: Option<usize> = None;
        for (index, ch) in version.char_indices() {
            if matches!(ch, 'a' | 'b' | 'f' | 'p') {
                split_at = Some(index);
                break;
            }
        }
        match split_at {
            Some(index) => {
                let (numeric, rest) = version.split_at(index);
                let channel = rest.chars().next().unwrap();
                let build_text = &rest[channel.len_utf8()..];
                let build = if build_text.is_empty() {
                    1
                } else if build_text.bytes().all(|byte| byte.is_ascii_digit()) {
                    build_text.parse::<i32>().ok()?
                } else {
                    return None;
                };
                (numeric.to_string(), Some(channel), build)
            }
            None => (version.to_string(), None, 1),
        }
    };

    let mut parts: Vec<&str> = numeric.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let mut values: Vec<i32> = Vec::new();
    for part in parts.drain(..) {
        if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        values.push(part.parse::<i32>().ok()?);
    }
    values.push(match channel {
        Some('a') => 0,
        Some('b') => 1,
        Some('f') => 2,
        Some('p') => 3,
        Some(_) => return None,
        None => 2,
    });
    values.push(build);
    Some(values)
}

impl UnityVersionComparer {
    pub fn is_version(name: &str) -> bool {
        parse_parts(name).is_some()
    }

    /// 正式版（f/p 或无后缀的三段版本号，如 2022.3.62）返回 true；alpha/beta 预览版返回 false。
    pub fn is_stable_release(unity_version: Option<&str>) -> bool {
        let Some(version) = unity_version.filter(|version| !version.trim().is_empty()) else {
            return false;
        };
        let Some(parts) = parse_parts(version) else {
            return false;
        };

        // Channel order: a=0, b=1, f=2 (default), p=3.
        parts[3] == 2 || parts[3] == 3
    }

    pub fn family(unity_version: Option<&str>) -> Option<String> {
        let parts = parse_parts(unity_version?)?;
        Some(format!("{}.{}", parts[0], parts[1]))
    }

    pub fn distance(left: Option<&str>, right: Option<&str>) -> i64 {
        let (Some(left_parts), Some(right_parts)) =
            (left.and_then(parse_parts), right.and_then(parse_parts))
        else {
            return i64::MAX / 4 + left.unwrap_or("").cmp(right.unwrap_or("")).as_i64();
        };

        let mut distance: i64 = 0;
        let mut weight: i64 = 1_000_000_000;
        for index in 0..left_parts.len() {
            distance += ((left_parts[index] as i64) - (right_parts[index] as i64)).abs() * weight;
            weight /= 1_000;
        }

        distance
    }

    pub fn compare(left: Option<&str>, right: Option<&str>) -> Ordering {
        match (left, right) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(left), Some(right)) if std::ptr::eq(left, right) => return Ordering::Equal,
            _ => {}
        }
        let left = left.unwrap();
        let right = right.unwrap();

        let (Some(left_parts), Some(right_parts)) = (parse_parts(left), parse_parts(right)) else {
            return left.cmp(right);
        };
        for index in 0..left_parts.len() {
            match left_parts[index].cmp(&right_parts[index]) {
                Ordering::Equal => {}
                ordering => return ordering,
            }
        }

        left.cmp(right)
    }
}

trait OrderingCast {
    fn as_i64(self) -> i64;
}

impl OrderingCast for Ordering {
    fn as_i64(self) -> i64 {
        match self {
            Ordering::Less => -1,
            Ordering::Equal => 0,
            Ordering::Greater => 1,
        }
    }
}
