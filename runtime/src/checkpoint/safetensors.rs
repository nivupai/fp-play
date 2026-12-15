//! The `.safetensors` container.
//!
//! Layout: an unsigned 64-bit little-endian header length `N`; `N` bytes of
//! UTF-8 JSON (it may be padded with spaces); then the data buffer. The
//! header is an object mapping each tensor name to
//! `{"dtype": …, "shape": […], "data_offsets": [begin, end]}` with offsets
//! relative to the start of the data buffer, plus an optional
//! `"__metadata__"` object of strings.
//!
//! The reader checks what the format requires before any tensor is
//! touched: the header fits in the file and is at most 100 MB; names are
//! unique; every dtype is known; `end − begin` equals the element count
//! times the element size (computed without overflow); and the tensors,
//! ordered by offset, tile the data buffer exactly, with no overlap and no
//! unindexed bytes.
//!
//! Values are read as binary32: F32 bit for bit, F16 and BF16 widened
//! exactly, F64 rounded to nearest even (reported by
//! [`Dtype::exact_in_f32`]). Integer and boolean tensors are listed but
//! not read.

use super::json_parse::{parse as parse_json, Value};
use crate::format::{to_f64, Format};

/// The largest header the format allows.
pub const MAX_HEADER: u64 = 100_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
}

impl Dtype {
    pub fn parse(name: &str) -> Option<Dtype> {
        Some(match name {
            "BOOL" => Dtype::Bool,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "I16" => Dtype::I16,
            "U16" => Dtype::U16,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "F32" => Dtype::F32,
            "F64" => Dtype::F64,
            "I64" => Dtype::I64,
            "U64" => Dtype::U64,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::I16 => "I16",
            Dtype::U16 => "U16",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::I32 => "I32",
            Dtype::U32 => "U32",
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::I64 => "I64",
            Dtype::U64 => "U64",
        }
    }

    /// Bytes per element.
    pub const fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Dtype::F16 | Dtype::BF16 | Dtype::F32 | Dtype::F64)
    }

    /// Whether every value of the dtype is a binary32 value.
    pub const fn exact_in_f32(self) -> bool {
        matches!(self, Dtype::F16 | Dtype::BF16 | Dtype::F32)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte range inside the data buffer.
    pub begin: usize,
    pub end: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed file: tensor descriptions in header order, borrowing the data.
#[derive(Clone, Debug)]
pub struct SafeTensors<'a> {
    pub metadata: Vec<(String, String)>,
    pub tensors: Vec<TensorInfo>,
    data: &'a [u8],
}

/// Options that the planted bugs flip (`planted-bugs` builds only).
#[derive(Clone, Copy, Default)]
struct Options {
    offsets_from_file_start: bool,
    bf16_as_f16: bool,
}

fn index(v: &Value, what: &str) -> Result<usize, String> {
    match v {
        Value::Int(n) if *n >= 0 => usize::try_from(*n).map_err(|_| format!("{what} is too large")),
        _ => Err(format!("{what} must be a non-negative integer")),
    }
}

impl<'a> SafeTensors<'a> {
    /// Parse and validate a whole file.
    pub fn parse(bytes: &'a [u8]) -> Result<SafeTensors<'a>, String> {
        Self::parse_with(bytes, Options::default())
    }

    fn parse_with(bytes: &'a [u8], o: Options) -> Result<SafeTensors<'a>, String> {
        let length: [u8; 8] = bytes
            .get(..8)
            .and_then(|b| b.try_into().ok())
            .ok_or("file shorter than the 8-byte header length")?;
        let n = u64::from_le_bytes(length);
        if n > MAX_HEADER {
            return Err(format!("header length {n} exceeds the format's 100 MB limit"));
        }
        let n = n as usize;
        let header = bytes
            .get(8..8 + n)
            .ok_or("header length runs past the end of the file")?;
        if header.first() != Some(&b'{') {
            return Err("the header must start with `{`".into());
        }
        let text = std::str::from_utf8(header).map_err(|_| "the header is not UTF-8")?;
        let Value::Obj(pairs) = parse_json(text)? else {
            return Err("the header must be a JSON object".into());
        };
        let data = if o.offsets_from_file_start {
            bytes
        } else {
            &bytes[8 + n..]
        };
        let mut metadata = Vec::new();
        let mut tensors = Vec::new();
        for (name, v) in pairs {
            if name == "__metadata__" {
                let Value::Obj(items) = v else {
                    return Err("__metadata__ must be an object".into());
                };
                for (k, item) in items {
                    let Value::Str(s) = item else {
                        return Err(format!("__metadata__.{k} must be a string"));
                    };
                    metadata.push((k, s));
                }
                continue;
            }
            let field = |key: &str| v.get(key).ok_or(format!("tensor `{name}`: missing `{key}`"));
            let Value::Str(dtype) = field("dtype")? else {
                return Err(format!("tensor `{name}`: dtype must be a string"));
            };
            let dtype = Dtype::parse(dtype).ok_or(format!("tensor `{name}`: unknown dtype `{dtype}`"))?;
            let Value::Arr(dims) = field("shape")? else {
                return Err(format!("tensor `{name}`: shape must be a list"));
            };
            let shape = dims
                .iter()
                .map(|d| index(d, &format!("tensor `{name}`: a dimension")))
                .collect::<Result<Vec<_>, _>>()?;
            let (begin, end) = match field("data_offsets")? {
                Value::Arr(pair) if pair.len() == 2 => (
                    index(&pair[0], &format!("tensor `{name}`: an offset"))?,
                    index(&pair[1], &format!("tensor `{name}`: an offset"))?,
                ),
                _ => return Err(format!("tensor `{name}`: data_offsets must be [begin, end]")),
            };
            let bytes_needed = shape
                .iter()
                .try_fold(dtype.size(), |acc, &d| acc.checked_mul(d))
                .ok_or(format!("tensor `{name}`: size overflows"))?;
            if begin > end || end > data.len() {
                return Err(format!(
                    "tensor `{name}`: offsets {begin}..{end} outside the data buffer"
                ));
            }
            if end - begin != bytes_needed {
                return Err(format!(
                    "tensor `{name}`: {} bytes for shape {shape:?} of {}, expected {bytes_needed}",
                    end - begin,
                    dtype.name()
                ));
            }
            tensors.push(TensorInfo {
                name,
                dtype,
                shape,
                begin,
                end,
            });
        }
        // The tensors must tile the buffer exactly.
        let mut order: Vec<&TensorInfo> = tensors.iter().collect();
        order.sort_by_key(|t| (t.begin, t.end));
        let mut at = 0;
        for t in order {
            if t.begin != at {
                return Err(format!(
                    "tensor `{}` starts at {} but the previous data ends at {at} (overlap or gap)",
                    t.name, t.begin
                ));
            }
            at = t.end;
        }
        if at != data.len() && !o.offsets_from_file_start {
            return Err(format!("{} bytes of the data buffer are not indexed", data.len() - at));
        }
        Ok(SafeTensors {
            metadata,
            tensors,
            data,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// A floating-point tensor's values as binary32, row-major.
    pub fn values(&self, t: &TensorInfo) -> Result<Vec<f32>, String> {
        self.values_with(t, Options::default())
    }

    fn values_with(&self, t: &TensorInfo, o: Options) -> Result<Vec<f32>, String> {
        let raw = &self.data[t.begin..t.end];
        let u16s = || raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
        Ok(match t.dtype {
            Dtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            // BF16 is the top half of a binary32.
            Dtype::BF16 if !o.bf16_as_f16 => u16s().map(|b| f32::from_bits(u32::from(b) << 16)).collect(),
            // Every FP16 value is a binary32; the cast from binary64 is exact.
            Dtype::F16 | Dtype::BF16 => u16s().map(|b| to_f64(Format::Fp16, u32::from(b)) as f32).collect(),
            // `as f32` rounds to nearest, ties to even, overflowing to ±∞.
            Dtype::F64 => raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")) as f32)
                .collect(),
            other => return Err(format!("tensor `{}` is {}, not floating point", t.name, other.name())),
        })
    }
}

fn quote(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Write binary32 tensors `(name, shape, values)` in the given order, with
/// string metadata. The header is padded with spaces to a multiple of 8
/// bytes, as the reference writer does.
pub fn write(tensors: &[(&str, &[usize], &[f32])], metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut header = String::from("{");
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            quote(&mut header, k);
            header.push(':');
            quote(&mut header, v);
        }
        header.push_str("},");
    }
    let mut at = 0usize;
    for (i, (name, shape, values)) in tensors.iter().enumerate() {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        if i > 0 {
            header.push(',');
        }
        quote(&mut header, name);
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            ":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{at},{}]}}",
            dims.join(","),
            at + 4 * values.len()
        ));
        at += 4 * values.len();
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for (_, _, values) in tensors {
        out.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    }
    out
}

/// Deliberate bugs for the planted-bug tests (`planted-bugs` builds only).
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetensorsMutation {
    /// Offsets are taken from the start of the file instead of the data buffer.
    OffsetsFromFileStart,
    /// BF16 tensors are decoded as FP16.
    Bf16AsF16,
}

#[cfg(feature = "planted-bugs")]
fn planted(m: SafetensorsMutation) -> Options {
    Options {
        offsets_from_file_start: m == SafetensorsMutation::OffsetsFromFileStart,
        bf16_as_f16: m == SafetensorsMutation::Bf16AsF16,
    }
}

/// Every float tensor of `bytes` read with a planted bug: `(name, values)`.
#[cfg(feature = "planted-bugs")]
#[doc(hidden)]
pub fn read_planted(bytes: &[u8], m: SafetensorsMutation) -> Result<Vec<(String, Vec<f32>)>, String> {
    let o = planted(m);
    let st = SafeTensors::parse_with(bytes, o)?;
    st.tensors
        .iter()
        .filter(|t| t.dtype.is_float())
        .map(|t| st.values_with(t, o).map(|v| (t.name.clone(), v)))
        .collect()
}

/// Every float tensor of `bytes`: `(name, values)`.
pub fn read_floats(bytes: &[u8]) -> Result<Vec<(String, Vec<f32>)>, String> {
    let st = SafeTensors::parse(bytes)?;
    st.tensors
        .iter()
        .filter(|t| t.dtype.is_float())
        .map(|t| st.values(t).map(|v| (t.name.clone(), v)))
        .collect()
}

fn unhex(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

/// Compare with the independent Python files
/// (`tests/vectors/safetensors.txt`, written by
/// `scripts/gen_safetensors_vectors.py` with `struct` and `json`):
///
/// * `ok <file> <hex>`: a valid file;
/// * `t <file> <tensor> <dtype> <dims> <f32 hex>…`: a float tensor of that
///   file with its values as binary32 patterns (`dims` joined by `x`, `-`
///   for a scalar);
/// * `skip <file> <tensor> <dtype>`: a non-float tensor of that file;
/// * `bad <reason> <hex>`: a file the reader must reject.
///
/// `read` is [`read_floats`] (or a planted variant). Returns (valid files,
/// float tensors, rejected files).
pub fn vector_check(
    text: &str,
    read: impl Fn(&[u8]) -> Result<Vec<(String, Vec<f32>)>, String>,
) -> Result<(usize, usize, usize), String> {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut counts = (0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "ok" => {
                files.push((f[1].to_string(), unhex(f[2])?));
                counts.0 += 1;
            }
            "t" | "skip" => {
                let bytes = &files.iter().find(|(n, _)| n == f[1]).ok_or("unknown file")?.1;
                let st = SafeTensors::parse(bytes).map_err(|e| format!("{}: {e}", f[1]))?;
                let info = st.tensor(f[2]).ok_or(format!("{}: no tensor `{}`", f[1], f[2]))?;
                if info.dtype.name() != f[3] {
                    return Err(format!("{} {}: dtype {}", f[1], f[2], info.dtype.name()));
                }
                if f[0] == "skip" {
                    if info.dtype.is_float() || st.values(info).is_ok() {
                        return Err(format!("{} {}: read a non-float tensor", f[1], f[2]));
                    }
                    continue;
                }
                let dims: Vec<usize> = if f[4] == "-" {
                    Vec::new()
                } else {
                    f[4].split('x')
                        .map(|d| d.parse().map_err(|_| "bad dims"))
                        .collect::<Result<_, _>>()?
                };
                if info.shape != dims {
                    return Err(format!("{} {}: shape {:?}", f[1], f[2], info.shape));
                }
                let want: Vec<u32> = f[5..]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| u32::from_str_radix(s, 16).map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
                let all = read(bytes).map_err(|e| format!("{}: {e}", f[1]))?;
                let got = &all.iter().find(|(n, _)| n == f[2]).ok_or("tensor not read")?.1;
                let nan = |b: u32| f32::from_bits(b).is_nan();
                let same = got.len() == want.len()
                    && got
                        .iter()
                        .zip(&want)
                        .all(|(g, &w)| g.to_bits() == w || (g.is_nan() && nan(w) && info.dtype != Dtype::F32));
                if !same {
                    return Err(format!("{} {}: values differ", f[1], f[2]));
                }
                counts.1 += 1;
            }
            "bad" => {
                if read(&unhex(f[2])?).is_ok() {
                    return Err(format!("accepted a bad file: {}", f[1]));
                }
                counts.2 += 1;
            }
            _ => {}
        }
    }
    Ok(counts)
}
