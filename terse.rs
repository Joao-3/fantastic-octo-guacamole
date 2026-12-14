// TERSE v29 — single-file Rust implementation.
//
// Dependencies (Cargo.toml):
//   serde_json = { version = "1", features = ["preserve_order", "arbitrary_precision"] }
//   flate2 = "1"
//   bzip2 = "0.4"
//   xz2 = "0.1"
//   brotli = "9"
//   zstd = "0.13"
//   sha2 = "0.10"
//
// The source implements the TERSE text grammar and transport wrappers, TRB1–3
// binary values, TRC1–8 corpus archives, TRM1–4 shared models, TRD1 model-bound
// documents, synchronous corpus streaming, tests, and a command-line driver.
// It is a Rust reimplementation rather than a byte-for-byte port of CPython's
// multiprocessing/libzstd plumbing. See the accompanying notes for limits.
//
// Library API: encode / decode, encode_bytes / decode_bytes, encode_corpus /
// decode_corpus, encode_corpus_stream / iter_decode_corpus, train_corpus_model,
// encode_with_model / decode_with_model.
//
// CLI: terse test | encode | decode | encode-bin | decode-bin | encode-corpus |
// decode-corpus | train-corpus | encode-model | decode-model | encode-stream.

use serde_json::{Map, Number, Value};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::collections::{HashMap, HashSet, VecDeque};
use std::thread;
use std::env;
use std::fs;
use std::io::{Read, Write, Cursor};
use sha2::{Digest, Sha256};
use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use bzip2::{read::BzDecoder, write::BzEncoder, Compression as BzCompression};
use xz2::{read::XzDecoder, write::XzEncoder};
use brotli::{CompressorWriter, Decompressor};
use std::process;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::cell::RefCell;
thread_local! {
    // Per-thread feature overrides are used by the benchmark ablation path.
    // Thread-local state keeps concurrent callers independent.
    static DISABLED_FEATURES: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}
fn feature_enabled(name: &str) -> bool {
    DISABLED_FEATURES.with(|set| !set.borrow().contains(name))
}
fn with_feature_disabled<T>(name: &str, f: impl FnOnce() -> T) -> T {
    DISABLED_FEATURES.with(|set| { set.borrow_mut().insert(name.to_string()); });
    struct Reset<'a>(&'a str);
    impl Drop for Reset<'_> {
        fn drop(&mut self) { DISABLED_FEATURES.with(|set| { set.borrow_mut().remove(self.0); }); }
    }
    let reset = Reset(name);
    let result = f();
    drop(reset);
    result
}

const B62: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
const B64: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_";
const MIN_ROWS: usize = 8;
const MAX_DECODED_CELLS: usize = 100_000_000;

const INT: char = '~';
const FLT: char = '#';
const STR: char = '^';
const BOOL: char = '`';
const MIXED: char = '*';
const DICT: char = '@';
const SEQ: char = '+';
const DELTA: char = '/';
const RANGED: char = '.';
const SCALED: char = '$';
const PBOOL: char = '=';
const INT_PACK: char = ')';
const DELTA2: char = '}';
const XORFLT: char = '\\';
const GORILLA: char = '|';
const SHARED_DICT: char = 'Q';
const BLOCK_INT: char = 'B';
const ADAPT_BLOCK: char = 'C';
const AFFIX: char = '(';
const NEST: char = '<';
const ARRAY: char = '[';

#[derive(Clone, Debug)]
enum Cell {
    Value(Value),
    Absent,
}

#[derive(Clone, Debug)]
struct Column {
    key: String,
    ty: char,
    cells: Vec<Cell>,
}

fn err<S: Into<String>>(s: S) -> String { s.into() }

fn number_from_i128(n: i128) -> Result<Number, String> {
    n.to_string().parse::<Number>().map_err(|e| format!("integer is not representable by serde_json: {e}"))
}

fn is_integer_number(n: &Number) -> bool {
    let text=n.to_string();
    !text.contains('.') && !text.contains('e') && !text.contains('E')
}
// Canonicalize integer tokens through BigInt. In particular, serde_json may
// preserve the lexical spelling of arbitrary-precision values, while Python's
// json.loads normalizes an integer token such as -0 to the integer 0.
fn canonical_integer_text(n: &Number) -> Result<String, String> {
    let text = n.to_string();
    let value = BigInt::parse_bytes(text.as_bytes(), 10)
        .ok_or_else(|| format!("invalid integer JSON number {text:?}"))?;
    Ok(value.to_string())
}
fn value_i128(v: &Value) -> Option<i128> {
    match v {
        Value::Number(n) if is_integer_number(n) => n.to_string().parse::<i128>().ok(),
        _ => None,
    }
}

fn value_f64(v: &Value) -> Option<f64> {
    match v { Value::Number(n) => n.as_f64(), _ => None }
}
fn parse_float_token(s: &str) -> Result<f64, String> {
    // Python's float parser accepts .5 and -.5; normalize for Rust parsers.
    let normalized = if let Some(rest) = s.strip_prefix("-.") {
        format!("-0.{rest}")
    } else if let Some(rest) = s.strip_prefix('.') {
        format!("0.{rest}")
    } else { s.to_string() };
    normalized.parse::<f64>().map_err(|_| format!("invalid float token {s:?}"))
}

fn scalar_kind(v: &Value) -> Option<char> {
    match v {
        Value::Null => None,
        Value::Bool(_) => Some(BOOL),
        Value::Number(n) if is_integer_number(n) => Some(INT),
        Value::Number(_) => Some(FLT),
        Value::String(_) => Some(STR),
        _ => Some(MIXED),
    }
}

fn b62_digit(n: u128) -> char { B62[(n % 62) as usize] as char }
fn b62(mut n: u128, width: usize) -> String {
    let mut chars = vec!['0'; width];
    for i in (0..width).rev() { chars[i] = b62_digit(n); n /= 62; }
    chars.into_iter().collect()
}
fn unb62(s: &str) -> Result<u128, String> {
    let mut n = 0u128;
    for c in s.chars() {
        let d = B62.iter().position(|x| *x as char == c).ok_or_else(|| format!("invalid base-62 digit {c:?}"))? as u128;
        n = n.checked_mul(62).and_then(|x| x.checked_add(d)).ok_or("base-62 integer overflow")?;
    }
    Ok(n)
}
fn packed_index_bits(symbol_count: usize) -> usize {
    let highest = symbol_count.saturating_sub(1);
    (usize::BITS - highest.leading_zeros()).max(1) as usize
}
fn digits(mut span: u128) -> usize {
    let mut w = 1;
    while span >= 62 { span /= 62; w += 1; }
    w
}
fn dict_width(d: usize) -> usize {
    if d <= 62 { 1 } else if d <= 3844 { 2 } else if d <= 238328 { 3 } else { 0 }
}
fn b64_index(c: char) -> Result<u8, String> {
    B64.iter().position(|x| *x as char == c).map(|x| x as u8).ok_or_else(|| format!("invalid base-64 digit {c:?}"))
}
fn b64_var(mut n: u64, width: usize) -> String {
    let mut chars = vec!['0'; width];
    for i in (0..width).rev() { chars[i] = B64[(n & 63) as usize] as char; n >>= 6; }
    chars.into_iter().collect()
}
fn unb64_wide(s: &str) -> Result<u128, String> {
    let mut n = 0u128;
    for c in s.chars() {
        let digit=b64_index(c)? as u128;
        n=n.checked_mul(64).and_then(|value|value.checked_add(digit)).ok_or("base-64 integer overflow")?;
    }
    Ok(n)
}
fn unb64(s: &str) -> Result<u64, String> {
    u64::try_from(unb64_wide(s)?).map_err(|_| "base-64 integer exceeds 64 bits".into())
}
fn pack(values: &[u64], bits: usize) -> String {
    if bits == 0 { return String::new(); }
    let mut out = String::new();
    let mut acc: u128 = 0;
    let mut nb = 0usize;
    for &v in values {
        acc = (acc << bits) | (v as u128);
        nb += bits;
        while nb >= 6 {
            nb -= 6;
            out.push(B64[((acc >> nb) & 63) as usize] as char);
            acc &= (1u128 << nb) - 1;
        }
    }
    if nb > 0 { out.push(B64[((acc << (6 - nb)) & 63) as usize] as char); }
    out
}
fn pack_offsets(values: &[i128], min: i128, bits: usize) -> Result<String, String> {
    let mut offsets = Vec::with_capacity(values.len());
    for &v in values {
        let d = v.checked_sub(min).ok_or("integer offset overflow")?;
        let u = u64::try_from(d).map_err(|_| "integer offset does not fit 64 bits")?;
        offsets.push(u);
    }
    Ok(pack(&offsets, bits))
}
fn unpack(chars: &[char], pos: &mut usize, n: usize, bits: usize) -> Result<Vec<u64>, String> {
    if bits == 0 || bits > 64 { return Err("invalid packed integer bit width".into()); }
    let count = n.checked_mul(bits).ok_or("packed length overflow")?;
    let char_count = count / 6 + usize::from(count % 6 != 0);
    let end = pos.checked_add(char_count).ok_or("packed length overflow")?;
    if end > chars.len() { return Err("truncated packed data".into()); }
    let mut acc: u128 = 0;
    let mut nb = 0usize;
    let mask: u128 = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
    let mut out = Vec::with_capacity(n);
    for _ in 0..char_count {
        acc = (acc << 6) | b64_index(chars[*pos])? as u128;
        *pos += 1;
        nb += 6;
        while nb >= bits && out.len() < n {
            nb -= bits;
            out.push(((acc >> nb) & mask) as u64);
        }
        if nb == 0 { acc = 0; } else { acc &= (1u128 << nb) - 1; }
    }
    if acc!=0{return Err("nonzero padding bits in packed data".into());}
    Ok(out)
}

/// Return a Python-repr-compatible shortest round-tripping decimal for an f64.
/// Rust's Debug formatter (Ryu) supplies the significant digits; this routine
/// applies Python's exponent thresholds and exponent spelling (e.g. 1e-05,
/// 1e+16), which matter to TERSE's text-size planning and scaled-decimal search.
fn tie_even_shortest_digits(f:f64,digits:&[char],decimal_pos:i32)->Option<(Vec<char>,i32)>{
    let text:String=digits.iter().collect();
    let mut significand=BigInt::parse_bytes(text.as_bytes(),10)?;
    if significand.is_even(){return None;}
    let scale=decimal_pos-digits.len() as i32;
    let bits=f.to_bits()&0x7fff_ffff_ffff_ffff;
    let exponent_bits=((bits>>52)&0x7ff) as i32;
    let fraction=bits&((1u64<<52)-1);
    let (mantissa,exponent)=if exponent_bits==0{(fraction,-1074)}else{((1u64<<52)|fraction,exponent_bits-1023-52)};
    let effective_exponent=exponent+mantissa.trailing_zeros() as i32;
    // Exact decimal ties are rare. This check cheaply rules out values whose
    // binary denominator cannot place them halfway between adjacent shortest
    // decimal candidates, avoiding big-rational work for ordinary floats.
    if scale<0 {
        if effective_exponent+(-scale)!=-1{return None;}
    }else if scale>0 {
        if effective_exponent<0{return None;}
    }else{return None;}

    let exact=if exponent>=0 {
        BigRational::from_integer(BigInt::from(mantissa)<<exponent as usize)
    }else{
        BigRational::new(BigInt::from(mantissa),BigInt::one()<<(-exponent) as usize)
    };
    let ten=BigInt::from(10u8);
    let (candidate,unit)=if scale>=0 {
        let factor=ten.pow(scale as u32);
        (BigRational::from_integer(&significand*&factor),BigRational::from_integer(factor))
    }else{
        let factor=ten.pow((-scale) as u32);
        (BigRational::new(significand.clone(),factor.clone()),BigRational::new(BigInt::one(),factor))
    };
    let difference=exact-candidate;
    if difference.abs()*BigRational::from_integer(BigInt::from(2u8))!=unit{return None;}
    if difference>BigRational::zero(){significand+=1;}else{significand-=1;}
    if !significand.is_even()||significand<=BigInt::zero(){return None;}
    let mut corrected_scale=scale;
    while (&significand%10u8).is_zero(){significand/=10u8;corrected_scale+=1;}
    let corrected:String=significand.to_string();
    let corrected_pos=corrected.len() as i32+corrected_scale;
    Some((corrected.chars().collect(),corrected_pos))
}
fn python_float_repr_raw(f: f64) -> Result<String, String> {
    if !f.is_finite() { return Err("NaN/Infinity are not representable in JSON".into()); }
    if f == 0.0 { return Ok(if f.is_sign_negative() { "-0.0" } else { "0.0" }.into()); }

    let raw = format!("{:?}", f).to_ascii_lowercase();
    let (mantissa, explicit_exp) = match raw.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().map_err(|_| "invalid float exponent")?),
        None => (raw.as_str(), 0),
    };
    let negative = mantissa.starts_with('-');
    let unsigned = mantissa.strip_prefix('-').unwrap_or(mantissa);
    let dot = unsigned.find('.').unwrap_or(unsigned.len()) as i32;
    let mut digits: Vec<char> = unsigned.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() { return Err("invalid shortest float representation".into()); }
    let mut decimal_pos = dot + explicit_exp;
    while digits.len() > 1 && digits[0] == '0' {
        digits.remove(0);
        decimal_pos -= 1;
    }
    while digits.len() > 1 && *digits.last().unwrap() == '0' { digits.pop(); }
    if let Some((corrected,position))=tie_even_shortest_digits(f,&digits,decimal_pos){
        digits=corrected;
        decimal_pos=position;
    }
    let exponent = decimal_pos - 1;
    let sign = if negative { "-" } else { "" };

    if exponent < -4 || exponent >= 16 {
        let mut coefficient = String::new();
        coefficient.push(digits[0]);
        if digits.len() > 1 {
            coefficient.push('.');
            coefficient.extend(digits[1..].iter().copied());
        }
        let exp_sign = if exponent >= 0 { '+' } else { '-' };
        let exp_digits = format!("{:02}", exponent.unsigned_abs());
        Ok(format!("{sign}{coefficient}e{exp_sign}{exp_digits}"))
    } else {
        let pos = decimal_pos;
        let body = if pos <= 0 {
            format!("0.{}{}", "0".repeat((-pos) as usize), digits.iter().collect::<String>())
        } else if pos as usize >= digits.len() {
            format!("{}{}.0", digits.iter().collect::<String>(), "0".repeat(pos as usize - digits.len()))
        } else {
            let text: String = digits.iter().collect();
            format!("{}.{}", &text[..pos as usize], &text[pos as usize..])
        };
        Ok(format!("{sign}{body}"))
    }
}
fn _float_repr(f: f64) -> Result<String, String> {
    let mut text = python_float_repr_raw(f)?;
    if feature_enabled("flt") {
        if text.ends_with(".0") { text.truncate(text.len() - 2); }
        if let Some(rest) = text.strip_prefix("0.") { text = format!(".{rest}"); }
        else if let Some(rest) = text.strip_prefix("-0.") { text = format!("-.{rest}"); }
    }
    Ok(text)
}
/// Compact JSON compatible with Python's json.dumps(..., ensure_ascii=False,
/// separators=(",", ":"), allow_nan=False). Using the same float spelling
/// matters because v3/TRC6-TRC8 compress the JSON bytes, not just the values.
fn append_json_string(text:&str,out:&mut String){
    const HEX:&[u8;16]=b"0123456789abcdef";
    let bytes=text.as_bytes();
    let mut start=0usize;
    out.push('"');
    for (index,&byte) in bytes.iter().enumerate(){
        let escape=match byte {
            b'"'=>Some("\\\""),
            b'\\'=>Some("\\\\"),
            0x08=>Some("\\b"),
            0x09=>Some("\\t"),
            0x0a=>Some("\\n"),
            0x0c=>Some("\\f"),
            0x0d=>Some("\\r"),
            0x00..=0x1f=>Some(""),
            _=>None,
        };
        if let Some(escape)=escape {
            out.push_str(&text[start..index]);
            if byte<=0x1f && escape.is_empty(){
                out.push_str("\\u00");
                out.push(HEX[(byte>>4) as usize] as char);
                out.push(HEX[(byte&0x0f) as usize] as char);
            }else{out.push_str(escape);}
            start=index+1;
        }
    }
    out.push_str(&text[start..]);
    out.push('"');
}
fn compact_json(value: &Value) -> Result<Vec<u8>, String> {
    fn write_value(value: &Value, out: &mut String) -> Result<(), String> {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(false) => out.push_str("false"),
            Value::Bool(true) => out.push_str("true"),
            Value::Number(n) if is_integer_number(n) => out.push_str(&canonical_integer_text(n)?),
            Value::Number(n) => {
                let f = n.as_f64().ok_or("JSON float cannot be represented as f64")?;
                out.push_str(&python_float_repr_raw(f)?);
            }
            Value::String(text) => append_json_string(text,out),
            Value::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index != 0 { out.push(','); }
                    write_value(item, out)?;
                }
                out.push(']');
            }
            Value::Object(object) => {
                out.push('{');
                for (index, (key, item)) in object.iter().enumerate() {
                    if index != 0 { out.push(','); }
                    append_json_string(key,out);
                    out.push(':');
                    write_value(item, out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
    let mut text = String::new();
    write_value(value, &mut text)?;
    Ok(text.into_bytes())
}
fn float_bits(f: f64) -> u64 { f.to_bits() }
fn bits_float(bits: u64) -> f64 { f64::from_bits(bits) }
fn float_xor_body(items: &[f64]) -> String {
    let mut out = String::new();
    let mut prev = float_bits(items[0]);
    out.push_str(&b64_var(prev, 11));
    for &f in &items[1..] {
        let x = prev ^ float_bits(f);
        if x == 0 { out.push('0'); }
        else {
            let w = ((64 - x.leading_zeros() as usize) + 5) / 6;
            out.push(B64[w] as char);
            out.push_str(&b64_var(x, w));
        }
        prev = float_bits(f);
    }
    out
}

fn is_marker(c: char) -> bool {
    "~#^`*@+/.$=)}\\|QBC(<[".contains(c)
}
fn text_len(s: &str) -> usize { s.chars().count() }
fn text_escape(s: &str, bad: &str, lead: &str, term: Option<char>) -> String {
    let mut escaped = s.chars().next().map(|c| lead.contains(c)).unwrap_or(false);
    if !escaped { escaped = s.chars().any(|c| bad.contains(c)); }
    let mut out = String::new();
    if escaped {
        out.push('%');
        out.push_str(&s.chars().count().to_string());
        out.push(':');
        out.push_str(s);
    } else { out.push_str(s); }
    if let Some(t) = term { out.push(t); }
    out
}
fn typed_string(s: &str) -> String { text_escape(s, "^", "!?%{[<", Some('^')) }
fn mixed_string(s: &str) -> String { text_escape(s, "~#^`", "!?%{[<]", Some('^')) }
fn key_string(s: &str, ty: char) -> String {
    text_escape(s, "~#^`*@+/.$=)}\\|QBC(<[", "%&:", Some(ty))
}

fn cell_int(c: &Cell) -> Option<i128> {
    match c { Cell::Value(v) => value_i128(v), Cell::Absent => None }
}
fn cell_bigint(c: &Cell) -> Option<BigInt> {
    match c {
        Cell::Value(v) if value_i128(v).is_some() || matches!(v, Value::Number(n) if is_integer_number(n)) => big_integer_value(v).ok(),
        _ => None,
    }
}
fn bigint_digit_count(mut value: BigUint) -> usize {
    let base = BigUint::from(62u8);
    let mut width = 1usize;
    while value >= base { value /= &base; width += 1; }
    width
}
fn b62_big(value: &BigUint, width: usize) -> String {
    let base = BigUint::from(62u8);
    let mut n = value.clone();
    let mut chars = vec!['0'; width];
    for i in (0..width).rev() {
        let rem = (&n % &base).to_usize().unwrap_or(0);
        chars[i] = B62[rem] as char;
        n /= &base;
    }
    chars.into_iter().collect()
}
fn unb62_big(text: &str) -> Result<BigUint, String> {
    let mut n = BigUint::zero();
    let base = BigUint::from(62u8);
    for c in text.chars() {
        let d = B62.iter().position(|x| *x as char == c)
            .ok_or_else(|| format!("invalid base-62 digit {c:?}"))?;
        n = n * &base + BigUint::from(d);
    }
    Ok(n)
}
fn ranged_body_big(cells: &[Cell], min: &BigInt, max: &BigInt) -> Result<String, String> {
    let span = (max - min).to_biguint().ok_or("negative arbitrary-precision range")?;
    let width = bigint_digit_count(span);
    let mut out = format!("{min}~{width};");
    for cell in cells {
        if let Some(mark) = cell_special(cell) { out.push(mark); }
        else if let Some(value) = cell_bigint(cell) {
            let offset = (value - min).to_biguint().ok_or("negative arbitrary-precision range offset")?;
            out.push_str(&b62_big(&offset, width));
        } else { return Err("non-integer in ranged column".into()); }
    }
    Ok(out)
}
fn ranged_raw_bigints(values: &[BigInt]) -> Result<String, String> {
    if values.is_empty() { return Ok(String::new()); }
    let min = values.iter().min().unwrap();
    let max = values.iter().max().unwrap();
    let cells: Vec<Cell> = values.iter().map(|v| Cell::Value(Value::Number(big_number(v).unwrap()))).collect();
    ranged_body_big(&cells, min, max)
}
fn pack_offsets_big(values: &[BigInt], min: &BigInt, bits: usize) -> Result<String, String> {
    let mut offsets = Vec::with_capacity(values.len());
    for value in values {
        let delta = (value - min).to_u64().ok_or("packed integer offset exceeds 64 bits")?;
        offsets.push(delta);
    }
    Ok(pack(&offsets, bits))
}
fn cell_float(c: &Cell) -> Option<f64> {
    match c { Cell::Value(v) => value_f64(v), Cell::Absent => None }
}
fn cell_string(c: &Cell) -> Option<&str> {
    match c { Cell::Value(Value::String(s)) => Some(s), _ => None }
}
fn cell_special(c: &Cell) -> Option<char> {
    match c { Cell::Absent => Some('?'), Cell::Value(Value::Null) => Some('!'), _ => None }
}
fn int_raw(cells: &[Cell]) -> String {
    let mut s = String::new();
    for c in cells {
        if let Some(mark) = cell_special(c) { s.push(mark); }
        else if let Some(v) = cell_bigint(c) { s.push_str(&v.to_string()); s.push('~'); }
    }
    s
}
fn ranged_body(cells: &[Cell], min: i128, max: i128) -> Result<String, String> {
    let span = u128::try_from(max.checked_sub(min).ok_or("range overflow")?).map_err(|_| "negative range")?;
    let w = digits(span);
    let mut s = format!("{min}~{w};");
    for c in cells {
        if let Some(mark) = cell_special(c) { s.push(mark); }
        else if let Some(v) = cell_int(c) {
            let off = u128::try_from(v.checked_sub(min).ok_or("range offset overflow")?).map_err(|_| "negative range offset")?;
            s.push_str(&b62(off, w));
        } else { return Err("non-integer in ranged column".into()); }
    }
    Ok(s)
}
fn cell_float_vec(cells: &[Cell]) -> Vec<f64> {
    cells.iter().filter_map(cell_float).collect()
}
fn ranged_raw_ints(values: &[i128]) -> Result<String, String> {
    if values.is_empty() { return Ok(String::new()); }
    let min=*values.iter().min().unwrap(); let max=*values.iter().max().unwrap();
    let cells:Vec<Cell>=values.iter().map(|v|Cell::Value(Value::Number(number_from_i128(*v).unwrap()))).collect();
    ranged_body(&cells,min,max)
}
fn xor_float_body(items: &[f64]) -> String {
    if items.is_empty() { return String::new(); }
    let mut out=b64_var(items[0].to_bits(),11);
    let mut prev=items[0].to_bits();
    for value in &items[1..] {
        let x=prev ^ value.to_bits();
        if x==0 { out.push('0'); }
        else {
            let w=((64-x.leading_zeros() as usize)+5)/6;
            out.push(B64[w] as char); out.push_str(&b64_var(x,w));
        }
        prev=value.to_bits();
    }
    out
}
fn gorilla_float_body(items: &[f64]) -> String {
    if items.is_empty() { return String::new(); }
    let mut prev=items[0].to_bits();
    let mut out=b64_var(prev,11);
    let mut window:Option<(usize,usize)>=None;
    for value in &items[1..] {
        let cur=value.to_bits(); let xor=prev^cur;
        if xor==0 { out.push('0'); }
        else {
            let leading=xor.leading_zeros() as usize;
            let trailing=xor.trailing_zeros() as usize;
            let width=64-leading-trailing;
            if let Some((old_leading,old_width))=window {
                let old_trailing=64-old_leading-old_width;
                if leading>=old_leading && trailing>=old_trailing {
                    let payload=xor>>old_trailing;
                    out.push('1');
                    out.push_str(&b64_var(payload,(old_width+5)/6));
                    prev=cur; continue;
                }
            }
            let payload=xor>>trailing;
            out.push('2'); out.push(B64[leading] as char); out.push(B64[width-1] as char);
            out.push_str(&b64_var(payload,(width+5)/6));
            window=Some((leading,width));
        }
        prev=cur;
    }
    out
}
fn round_ties_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 { floor }
    else if fraction > 0.5 { floor + 1.0 }
    else if floor % 2.0 == 0.0 { floor }
    else { floor + 1.0 }
}
fn scaled_values(cells: &[Cell]) -> Option<(usize, Vec<Cell>)> {
    // Do not silently drop a JSON number when serde_json cannot convert its
    // decimal token to f64. The planner later maps scaled values back to the
    // original cells, so filtering that number out used to panic on tables
    // mixing ordinary floats with an extreme exponent such as 1e4000.
    let mut floats=Vec::new();
    for cell in cells {
        match cell {
            Cell::Absent|Cell::Value(Value::Null)=>{},
            Cell::Value(Value::Number(number))=>{
                let value=number.as_f64()?;
                if !value.is_finite(){return None;}
                floats.push(value);
            }
            _=>return None,
        }
    }
    if floats.is_empty() { return None; }
    let mut k = 0usize;
    for value in &floats {
        if !value.is_finite() || (*value == 0.0 && value.is_sign_negative()) { return None; }
        let repr = python_float_repr_raw(*value).ok()?.to_ascii_lowercase();
        let (mantissa, exponent) = match repr.split_once('e') {
            Some((m, e)) => (m, e.parse::<i32>().ok()?),
            None => (repr.as_str(), 0),
        };
        let decimal_places = mantissa.split_once('.')
            .map(|(_, tail)| tail.trim_end_matches('0').len() as i32)
            .unwrap_or(0);
        let required = (decimal_places - exponent).max(0) as usize;
        if required > 6 { return None; }
        k = k.max(required);
    }

    let verify = |scale: usize| -> Option<Vec<BigInt>> {
        let power = 10f64.powi(scale as i32);
        let mut scaled = Vec::with_capacity(floats.len());
        for value in &floats {
            let product = value * power;
            if !product.is_finite() { return None; }
            let integer = round_ties_even(product);
            if integer.abs() >= 9_007_199_254_740_992.0 || integer / power != *value { return None; }
            scaled.push(BigInt::from(integer as i64));
        }
        Some(scaled)
    };

    let (selected_k, scaled) = match verify(k) {
        Some(values) => (k, values),
        None => (0..=6).find_map(|candidate_k| verify(candidate_k).map(|values| (candidate_k, values)))?,
    };
    let mut it = scaled.into_iter();
    let mut values=Vec::with_capacity(cells.len());
    for cell in cells {
        values.push(match cell {
            Cell::Absent=>Cell::Absent,
            Cell::Value(Value::Null)=>Cell::Value(Value::Null),
            Cell::Value(Value::Number(_))=>{
                let value=it.next()?;
                Cell::Value(Value::Number(big_number(&value).ok()?))
            }
            _=>return None,
        });
    }
    if it.next().is_some(){return None;}
    Some((selected_k, values))
}

type AdaptiveIntBlock = (usize, usize, BigInt, usize);

// Find the minimum-length adaptive block representation over the wire
// format's allowed block sizes. Keep the planner shared by type selection and
// emission so their costs and chosen boundaries cannot drift apart.
fn adaptive_integer_plan(values:&[BigInt])->Option<(usize,Vec<AdaptiveIntBlock>)>{
    let n=values.len();
    if n==0{return Some((0,Vec::new()));}
    let sizes=[8usize,16,24,32,48,64,96,128];
    let mut costs=vec![usize::MAX;n+1];
    let mut choices=vec![None::<(usize,BigInt,usize)>;n];
    costs[n]=0;
    for start in (0..n).rev(){
        let remaining=n-start;
        let mut block_min=&values[start];
        let mut block_max=&values[start];
        for count in 1..=remaining.min(128){
            let value=&values[start+count-1];
            if value<block_min{block_min=value;}
            if value>block_max{block_max=value;}
            let end=start+count;
            // Sizes beyond the remaining tail all clamp to this same end.
            if end!=n&&!sizes.contains(&count){continue;}
            if costs[end]==usize::MAX{continue;}
            let Some(span)=(block_max-block_min).to_u64() else {continue;};
            let bits=(64-span.leading_zeros() as usize).max(1);
            let packed_len=(count*bits+5)/6;
            let block_len=count.to_string().len()+1+block_min.to_string().len()+1+bits.to_string().len()+1+packed_len;
            let Some(candidate_cost)=block_len.checked_add(costs[end]) else {continue;};
            if candidate_cost<costs[start]{
                costs[start]=candidate_cost;
                choices[start]=Some((end,block_min.clone(),bits));
            }
        }
    }
    if costs[0]==usize::MAX{return None;}
    let mut blocks=Vec::new();
    let mut start=0;
    while start<n{
        let (end,min,bits)=choices[start].take()?;
        blocks.push((start,end,min,bits));
        start=end;
    }
    Some((costs[0],blocks))
}

fn choose_int_type(cells: &[Cell], profile: &str) -> char {
    let n = cells.len();
    let values: Vec<BigInt> = cells.iter().filter_map(cell_bigint).collect();
    let mut best_ty = INT;
    let mut best_len = int_raw(cells).len();
    let present_count = cells.iter().filter(|c| matches!(c, Cell::Value(v) if !v.is_null())).count();
    if values.len() != present_count { return MIXED; }
    if n < MIN_ROWS || values.is_empty() { return best_ty; }

    let min = values.iter().min().unwrap().clone();
    let max = values.iter().max().unwrap().clone();
    if feature_enabled("ranged") {
        if let Ok(candidate) = ranged_body_big(cells, &min, &max) {
            if candidate.len() < best_len { best_len = candidate.len(); best_ty = RANGED; }
        }
    }

    if values.len() == n {
        if n >= 2 {
            let step = &values[1] - &values[0];
            if feature_enabled("seq") && values.windows(2).all(|w| &w[1] - &w[0] == step) {
                // v29 deliberately selects arithmetic sequences immediately.
                return SEQ;
            }

            let diffs: Vec<BigInt> = values.windows(2).map(|w| &w[1] - &w[0]).collect();
            if feature_enabled("delta") {
                if let Ok(body) = ranged_raw_bigints(&diffs) {
                    let candidate = format!("{}~{}", values[0], body);
                    if candidate.len() < best_len { best_len = candidate.len(); best_ty = DELTA; }
                }
            }

            if feature_enabled("pack") {
                let span = (&max - &min).to_u64();
                if let Some(span) = span {
                    let bits = (64 - span.leading_zeros() as usize).max(1);
                    if let Ok(packed) = pack_offsets_big(&values, &min, bits) {
                        let candidate = format!("{}~{};{}", min, bits, packed);
                        if candidate.len() < best_len { best_len = candidate.len(); best_ty = INT_PACK; }
                    }
                }
            }

            if profile == "best" && n >= 32 {
                if feature_enabled("block") {
                for block_size in [16usize, 32, 64, 128] {
                    let mut body = format!("{block_size};");
                    let mut valid = true;
                    for chunk in values.chunks(block_size) {
                        let block_min = chunk.iter().min().unwrap().clone();
                        let block_max = chunk.iter().max().unwrap().clone();
                        let Some(span) = (&block_max - &block_min).to_u64() else { valid = false; break; };
                        let bits = (64 - span.leading_zeros() as usize).max(1);
                        match pack_offsets_big(chunk, &block_min, bits) {
                            Ok(packed) => body.push_str(&format!("{block_min}~{bits};{packed}")),
                            Err(_) => { valid = false; break; }
                        }
                    }
                    if valid && body.len() < best_len { best_len = body.len(); best_ty = BLOCK_INT; }
                }
                }

                if feature_enabled("adapt_block") && n >= 128 {
                    if let Some((candidate_len,_))=adaptive_integer_plan(&values) {
                        if candidate_len<best_len {best_len=candidate_len;best_ty=ADAPT_BLOCK;}
                    }
                }
            }

            if profile == "best" && feature_enabled("sdelta") && n >= 3 {
                let second_diffs: Vec<BigInt> = diffs.windows(2).map(|w| &w[1] - &w[0]).collect();
                if let Ok(body) = ranged_raw_bigints(&second_diffs) {
                    let candidate = format!("{}~{}~{}", values[0], diffs[0], body);
                    if candidate.len() < best_len { best_len = candidate.len(); best_ty = DELTA2; }
                }
            }
        }
    }
    best_ty
}
fn common_affix(cells: &[Cell]) -> Option<(String,String)> {
    let vals:Vec<Vec<char>>=cells.iter().filter_map(|c|cell_string(c).map(|s|s.chars().collect())).collect();
    if vals.is_empty() {return None;}
    let mut pre=0usize;
    while vals.iter().all(|v|v.len()>pre) && vals.iter().all(|v|v[pre]==vals[0][pre]) {pre+=1;}
    let trimmed:Vec<&[char]>=vals.iter().map(|v|&v[pre..]).collect();
    let mut suf=0usize;
    while trimmed.iter().all(|v|v.len()>suf) && trimmed.iter().all(|v|v[v.len()-1-suf]==trimmed[0][trimmed[0].len()-1-suf]) {suf+=1;}
    let prefix: String=vals[0][..pre].iter().collect();
    let suffix: String=if suf>0 {trimmed[0][trimmed[0].len()-suf..].iter().collect()} else {String::new()};
    Some((prefix,suffix))
}
fn choose_string_type(cells: &[Cell], profile: &str) -> char {
    let n=cells.len();
    let raw_len:usize=cells.iter().map(|c|match c{Cell::Absent|Cell::Value(Value::Null)=>1,Cell::Value(Value::String(s))=>text_len(&typed_string(s)),_=>0}).sum();
    if n<MIN_ROWS {return STR;}
    let strings:Vec<&str>=cells.iter().filter_map(cell_string).collect();
    if strings.is_empty() {return STR;}
    let mut best_ty=STR;let mut best_len=raw_len;
    if profile=="best" && feature_enabled("affix") { if let Some((pre,suf))=common_affix(cells) { if !pre.is_empty() || !suf.is_empty() {
        let mut cand=text_escape(&pre,"^","%",Some('^'))+&text_escape(&suf,"^","%",Some('^'));
        let cut=suf.chars().count();
        for c in cells {match c {Cell::Absent=>cand.push('?'),Cell::Value(Value::Null)=>cand.push('!'),Cell::Value(Value::String(s))=>{let chars:Vec<char>=s.chars().collect();let a=pre.chars().count();let end=chars.len().saturating_sub(cut);let middle:String=if end>=a {chars[a..end].iter().collect()}else{String::new()};cand.push_str(&typed_string(&middle));},_=>{}}}
        if text_len(&cand)<best_len {best_len=text_len(&cand);best_ty=AFFIX;}
    }}}
    if !feature_enabled("dict") { return best_ty; }
    let mut entries=Vec::<String>::new();let mut ids=HashMap::<String,usize>::new();let mut hn=false;let mut ha=false;
    for c in cells {match c{Cell::Absent=>ha=true,Cell::Value(Value::Null)=>hn=true,Cell::Value(Value::String(s))=>if !ids.contains_key(s){let id=entries.len();entries.push(s.clone());ids.insert(s.clone(),id);},_=>return best_ty}}
    let d=entries.len();let w=dict_width(d);
    if w>0 && d>0 {
        let head_len=d.to_string().len()+1+entries.iter().map(|e|text_len(&text_escape(e,"^","%",Some('^')))).sum::<usize>();
        let special_count=cells.iter().filter(|c|matches!(c,Cell::Absent|Cell::Value(Value::Null))).count();
        let plain=1+(cells.len()-special_count)*w+special_count;
        let bits=packed_index_bits(d+hn as usize+ha as usize);
        let packed=if feature_enabled("pack"){1+(cells.len()*bits+5)/6}else{usize::MAX};
        let mut rle=0usize;let mut i=0;
        if profile=="best" && feature_enabled("rle") { while i<cells.len(){let mut j=i+1;while j<cells.len() && match (&cells[i],&cells[j]){(Cell::Absent,Cell::Absent)=>true,(Cell::Value(a),Cell::Value(b))=>a==b,_=>false}{j+=1;}let _code=match &cells[i]{Cell::Absent|Cell::Value(Value::Null)=>1,Cell::Value(Value::String(s))=>w*ids[s],_=>0};rle+=if matches!(&cells[i],Cell::Absent|Cell::Value(Value::Null)){1}else{w};rle+=digits((j-i) as u128)+1;i=j;} }
        let idx_len=if profile=="best" && feature_enabled("rle"){plain.min(packed).min(rle+1)}else{plain.min(packed)};
        if head_len+idx_len<best_len {best_len=head_len+idx_len;best_ty=DICT;}
    }
    best_ty
}
fn choose_float_type(cells: &[Cell], profile: &str) -> char {
    let n = cells.len();
    let valid = cells.iter().all(|c| matches!(c,
        Cell::Absent | Cell::Value(Value::Null) | Cell::Value(Value::Number(_))
    ));
    let vals: Vec<f64> = cell_float_vec(cells);
    if n < MIN_ROWS || !valid || vals.is_empty() { return FLT; }
    let mut best_ty = FLT;
    let mut best_len = cells.iter().map(|c| match c {
        Cell::Absent | Cell::Value(Value::Null) => 1,
        Cell::Value(v) => cell_float(&Cell::Value(v.clone())).and_then(|x| _float_repr(x).ok()).map(|s|s.len()+1).unwrap_or(0),
    }).sum::<usize>();

    if feature_enabled("scale") {
        if let Some((k, ints)) = scaled_values(cells) {
            let vals_i: Vec<BigInt> = ints.iter().filter_map(cell_bigint).collect();
            if !vals_i.is_empty() {
                if let Some(min) = vals_i.iter().min() {
                    if let Some(max) = vals_i.iter().max() {
                        if let Ok(rb) = ranged_body_big(&ints, min, max) {
                            let candidate = format!("{k};0{rb}");
                            if candidate.len() < best_len { best_len = candidate.len(); best_ty = SCALED; }
                        }
                    }
                }
            }
            // v29 only considers scaled delta coding when every row is present.
            if feature_enabled("sdelta") && vals_i.len() == n {
                let diffs: Vec<BigInt> = vals_i.windows(2).map(|w| &w[1]-&w[0]).collect();
                let delta = if diffs.is_empty() { format!("{k};1{}~", vals_i[0]) }
                    else { format!("{k};1{}~{}", vals_i[0], ranged_raw_bigints(&diffs).unwrap_or_default()) };
                if delta.len() < best_len { best_len = delta.len(); best_ty = SCALED; }
            }
        }
    }
    if profile == "best" && vals.len() == n {
        if feature_enabled("xorflt") {
            let candidate = xor_float_body(&vals);
            if candidate.len() < best_len { best_len = candidate.len(); best_ty = XORFLT; }
        }
        if feature_enabled("gorilla") {
            let candidate = gorilla_float_body(&vals);
            if candidate.len() < best_len { best_len = candidate.len(); best_ty = GORILLA; }
        }
    }
    best_ty
}
fn choose_column_type(cells: &[Cell], profile: &str) -> char {
    let present:Vec<&Value>=cells.iter().filter_map(|c|match c{Cell::Value(v) if !v.is_null()=>Some(v),_=>None}).collect();
    if present.is_empty(){return MIXED;}
    let first=scalar_kind(present[0]).unwrap_or(MIXED);
    if first==MIXED {
        if feature_enabled("nest") && present.iter().all(|v|v.is_object()) && present.len()==cells.len() {let rows:Vec<Value>=present.iter().map(|v|(*v).clone()).collect();if rows_to_columns(&rows,profile).is_some(){return NEST;}}
        if feature_enabled("nest") && present.iter().all(|v|v.is_array()) {
            let mut flat=Vec::<Cell>::new();
            let mut lengths=Vec::<Cell>::with_capacity(cells.len());
            for cell in cells {
                match cell {
                    Cell::Absent=>lengths.push(Cell::Absent),
                    Cell::Value(Value::Null)=>lengths.push(Cell::Value(Value::Null)),
                    Cell::Value(Value::Array(items))=>{
                        lengths.push(Cell::Value(Value::Number(Number::from(items.len() as u64))));
                        flat.extend(items.iter().cloned().map(Cell::Value));
                    }
                    _=>return MIXED,
                }
            }
            let length_type=choose_column_type(&lengths,profile);
            let value_type=choose_column_type(&flat,profile);
            let mut scratch=Encoder::new(profile);
            // Python v29 represents ARRAY parts as [length_type] + length_body
            // + [value_type] + value_body. The two type-marker characters are
            // part of the planner cost, while '[' and ']' delimiters are not.
            let array_cost=if scratch.column_body(&lengths,length_type).is_ok()
                && scratch.column_body(&flat,value_type).is_ok() {
                text_len(&scratch.out) + 2
            } else { usize::MAX };
            let scalar_flat=flat.iter().all(|cell|match cell {
                Cell::Absent|Cell::Value(Value::Null)=>true,
                Cell::Value(v)=>!v.is_array()&&!v.is_object(),
            });
            if scalar_flat {
                let mut generic_cost=0usize;
                for cell in cells {
                    match cell {
                        Cell::Absent|Cell::Value(Value::Null)=>generic_cost+=1,
                        Cell::Value(Value::Array(items))=>{
                            generic_cost+=2;
                            for item in items {
                                let mut scalar=Encoder::new(profile);
                                if scalar.val(item).is_err(){return MIXED;}
                                generic_cost+=text_len(&scalar.out);
                            }
                        }
                        _=>return MIXED,
                    }
                }
                if array_cost>=generic_cost { return MIXED; }
            }
            return ARRAY;
        }
        return MIXED;
    }
    if !present.iter().all(|v|scalar_kind(v)==Some(first)){return MIXED;}
    match first {INT=>choose_int_type(cells,profile),STR=>choose_string_type(cells,profile),BOOL=>if feature_enabled("pack")&&cells.len()>=MIN_ROWS&&cells.iter().all(|c|matches!(c,Cell::Value(Value::Bool(_)))){PBOOL}else{BOOL},FLT=>choose_float_type(cells,profile),_=>MIXED}
}

fn rows_to_columns(rows: &[Value], profile: &str) -> Option<Vec<Column>> {
    if rows.len() < 2 || !rows.iter().all(|x| x.is_object()) { return None; }
    let mut keys: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    let mut total_items = 0usize;
    for row in rows {
        let obj = row.as_object()?;
        total_items = total_items.checked_add(obj.len())?;
        for k in obj.keys() { if seen.insert(k.clone()) { keys.push(k.clone()); } }
    }
    if keys.is_empty() || (total_items as u128)*2 < (rows.len() as u128)*(keys.len() as u128) { return None; }
    let mut cols = Vec::with_capacity(keys.len());
    for key in keys {
        let cells: Vec<Cell> = rows.iter().map(|row| match row.as_object().unwrap().get(&key) {
            Some(v) => Cell::Value(v.clone()), None => Cell::Absent,
        }).collect();
        let ty = choose_column_type(&cells,profile);
        cols.push(Column { key, ty, cells });
    }
    Some(cols)
}

struct Encoder {
    out: String,
    schemas: Vec<Vec<(String, char)>>,
    schema_ids: HashMap<Vec<(String, char)>, usize>,
    shared_dict: Option<Vec<String>>,
    shared_mode: usize,
    profile: String,
}
impl Encoder {
    fn new(profile: &str) -> Self { Self { out: String::new(), schemas: Vec::new(), schema_ids: HashMap::new(), shared_dict: None, shared_mode: 1, profile: profile.to_string() } }
    fn header(&mut self, cols: &[(String, char)]) {
        if feature_enabled("refs") { if let Some(id) = self.schema_ids.get(cols) {
            let reference = format!("&{id};");
            let schema_len: usize = cols.iter().map(|(k,t)| text_len(&key_string(k,*t))).sum::<usize>() + 1;
            if reference.len() < schema_len { self.out.push_str(&reference); return; }
        }}
        for (key, ty) in cols { self.out.push_str(&key_string(key, *ty)); }
        self.out.push(':');
        // Every inline header is a decoder definition, even when it repeats
        // an earlier schema whose `&id;` reference is not shorter. Python's
        // definition counter advances in that case too, while the lookup map
        // continues to point at the first definition for that schema.
        let id = self.schemas.len();
        self.schemas.push(cols.to_vec());
        self.schema_ids.entry(cols.to_vec()).or_insert(id);
    }
    fn val(&mut self, v: &Value) -> Result<(), String> {
        match v {
            Value::Null => self.out.push('!'),
            Value::Bool(b) => self.out.push_str(if *b { "1`" } else { "0`" }),
            Value::Number(n) if is_integer_number(n) => { self.out.push_str(&canonical_integer_text(n)?); self.out.push('~'); }
            Value::Number(n) => { self.out.push_str(&_float_repr(n.as_f64().ok_or("invalid JSON number")?)?); self.out.push('#'); }
            Value::String(s) => self.out.push_str(&mixed_string(s)),
            Value::Object(obj) => {
                self.out.push('{');
                let mut cols: Vec<(String, char)> = Vec::new();
                for (k, value) in obj {
                    let ty = match scalar_kind(value) {
                        Some(t) => t,
                        None => MIXED,
                    };
                    cols.push((k.clone(), ty));
                }
                self.header(&cols);
                for ((_, ty), value) in cols.iter().zip(obj.values()) { self.cell(&Cell::Value(value.clone()), *ty)?; }
                self.out.push('}');
            }
            Value::Array(items) => {
                if let Some(cols) = rows_to_columns(items,&self.profile) {
                    self.out.push('<'); self.out.push_str(&items.len().to_string()); self.out.push(';');
                    self.table_columns(&cols)?;
                    self.out.push('>');
                } else {
                    self.out.push('[');
                    for item in items { self.val(item)?; }
                    self.out.push(']');
                }
            }
        }
        Ok(())
    }
    fn cell(&mut self, c: &Cell, ty: char) -> Result<(), String> {
        match c {
            Cell::Absent => self.out.push('?'),
            Cell::Value(Value::Null) => self.out.push('!'),
            Cell::Value(v) => match ty {
                MIXED => self.val(v)?,
                INT => { let n = big_integer_value(v)?; self.out.push_str(&n.to_string()); self.out.push('~'); }
                FLT => { let f = value_f64(v).ok_or("JSON float cannot be represented as f64")?; self.out.push_str(&_float_repr(f)?); self.out.push('#'); }
                BOOL => self.out.push(if v.as_bool().ok_or("expected boolean cell")? { '1' } else { '0' }),
                STR => self.out.push_str(&typed_string(v.as_str().ok_or("expected string cell")?)),
                _ => return Err(format!("unsupported scalar cell type {ty:?}")),
            }
        }
        Ok(())
    }
    fn table_columns(&mut self, source_cols: &[Column]) -> Result<(), String> {
        let mut cols=source_cols.to_vec();
        // Table-scoped shared vocabulary: promote at least two string columns
        // only when a single shared dictionary plus packed codes is cheaper.
        let mut dictionary=Vec::<String>::new();
        let mut ids=HashMap::<String,usize>::new();
        let mut candidates=Vec::<usize>::new();
        let mut old_cost=0usize;
        let mut has_null=false;
        let mut has_absent=false;
        for (i,col) in cols.iter().enumerate() {
            if col.ty!=STR && col.ty!=DICT { continue; }
            let mut any=false;
            let mut valid=true;
            let mut col_null=false;
            let mut col_absent=false;
            let mut local_new=Vec::<String>::new();
            for cell in &col.cells {
                match cell {
                    Cell::Absent => col_absent=true,
                    Cell::Value(Value::Null) => col_null=true,
                    Cell::Value(Value::String(value)) => {
                        any=true;
                        if !ids.contains_key(value) && !local_new.contains(value) { local_new.push(value.clone()); }
                    }
                    _ => { valid=false; break; }
                }
            }
            if valid && any {
                candidates.push(i);
                has_null |= col_null;
                has_absent |= col_absent;
                // Count the complete old representation, including a local
                // dictionary preamble when the source column was already @.
                let mut scratch=Encoder::new(&self.profile);
                scratch.column_body(&col.cells,col.ty)?;
                old_cost += text_len(&scratch.out);
                for value in local_new {
                    let id=dictionary.len();
                    dictionary.push(value.clone());
                    ids.insert(value,id);
                }
            }
        }
        let mut shared=None;
        // v29's table-scoped Q dictionary is independent of the per-column
        // `dict` and generic `pack` feature switches: _share_string_dictionary
        // always evaluates its packed shared codes. Keep it enabled even when
        // the benchmark ablates those two separate planner features.
        if candidates.len()>=2 && !dictionary.is_empty() && dictionary.len()<=3844 {
            let flags=1+has_null as usize+2*has_absent as usize;
            let bits=packed_index_bits(dictionary.len()+has_null as usize+has_absent as usize);
            let packed_cost=candidates.iter().map(|i|1+(cols[*i].cells.len()*bits+5)/6).sum::<usize>();
            let prefix_cost=dictionary.len().to_string().len()+1+dictionary.iter().map(|v|text_len(&text_escape(v,"^","%",Some('^')))).sum::<usize>();
            if prefix_cost+packed_cost<old_cost {
                for i in &candidates {cols[*i].ty=SHARED_DICT;}
                shared=Some((dictionary.clone(),ids,flags,bits));
            }
        }
        let schema:Vec<(String,char)>=cols.iter().map(|c|(c.key.clone(),c.ty)).collect();
        self.header(&schema);
        let previous=self.shared_dict.clone();
        let previous_mode=self.shared_mode;
        if let Some((dict,_,mode,_))=&shared {
            self.out.push_str(&format!("{};",dict.len()));
            for item in dict {self.out.push_str(&text_escape(item,"^","%",Some('^')));}
            self.shared_dict=Some(dict.clone());
            self.shared_mode=*mode;
        }
        for col in &cols {self.column_body(&col.cells,col.ty)?;}
        self.shared_dict=previous;
        self.shared_mode=previous_mode;
        Ok(())
    }
    fn column_body(&mut self, cells: &[Cell], ty: char) -> Result<(), String> {
        match ty {
            INT | FLT | BOOL | STR | MIXED => {
                for c in cells { self.cell(c, ty)?; }
            }
            RANGED => {
                let vals: Vec<BigInt> = cells.iter().filter_map(cell_bigint).collect();
                let min = vals.iter().min().ok_or("empty ranged column")?;
                let max = vals.iter().max().unwrap();
                self.out.push_str(&ranged_body_big(cells, min, max)?);
            }
            SEQ => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer sequence value")).collect::<Result<_,_>>()?;
                if vals.is_empty() { return Ok(()); }
                let step = if vals.len() > 1 { &vals[1] - &vals[0] } else { BigInt::zero() };
                self.out.push_str(&format!("{}~{}~", vals[0], step));
            }
            DELTA => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer delta value")).collect::<Result<_,_>>()?;
                if vals.is_empty() { return Ok(()); }
                self.out.push_str(&format!("{}~", vals[0]));
                let diffs: Vec<BigInt> = vals.windows(2).map(|w| &w[1] - &w[0]).collect();
                if !diffs.is_empty() { self.out.push_str(&ranged_raw_bigints(&diffs)?); }
            }
            INT_PACK => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer packed value")).collect::<Result<_,_>>()?;
                if vals.is_empty() { return Ok(()); }
                let min = vals.iter().min().unwrap();
                let max = vals.iter().max().unwrap();
                let span = (max - min).to_u64().ok_or("packed integer span exceeds 64 bits")?;
                let bits = (64-span.leading_zeros() as usize).max(1);
                self.out.push_str(&format!("{min}~{bits};"));
                self.out.push_str(&pack_offsets_big(&vals, min, bits)?);
            }
            DELTA2 => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer delta-of-delta value")).collect::<Result<_,_>>()?;
                if vals.len() < 2 { return Err("delta-of-delta needs at least two values".into()); }
                let diffs: Vec<BigInt> = vals.windows(2).map(|w| &w[1] - &w[0]).collect();
                let second: Vec<BigInt> = diffs.windows(2).map(|w| &w[1] - &w[0]).collect();
                self.out.push_str(&format!("{}~{}~", vals[0], diffs[0]));
                if !second.is_empty() { self.out.push_str(&ranged_raw_bigints(&second)?); }
            }
            BLOCK_INT => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer block value")).collect::<Result<_,_>>()?;
                let mut chosen = 16usize;
                let mut best_cost = usize::MAX;
                for size in [16usize, 32, 64, 128] {
                    let mut candidate = format!("{size};");
                    let mut valid = true;
                    for chunk in vals.chunks(size) {
                        let min = chunk.iter().min().unwrap();
                        let max = chunk.iter().max().unwrap();
                        let Some(span) = (max-min).to_u64() else { valid = false; break; };
                        let bits = (64-span.leading_zeros() as usize).max(1);
                        match pack_offsets_big(chunk, min, bits) {
                            Ok(packed) => candidate.push_str(&format!("{min}~{bits};{packed}")),
                            Err(_) => { valid = false; break; }
                        }
                    }
                    if valid && candidate.len() < best_cost { best_cost = candidate.len(); chosen = size; }
                }
                self.out.push_str(&format!("{chosen};"));
                for chunk in vals.chunks(chosen) {
                    let min = chunk.iter().min().unwrap();
                    let max = chunk.iter().max().unwrap();
                    let span = (max-min).to_u64().ok_or("block span exceeds 64 bits")?;
                    let bits = (64-span.leading_zeros() as usize).max(1);
                    self.out.push_str(&format!("{min}~{bits};{}", pack_offsets_big(chunk, min, bits)?));
                }
            }
            ADAPT_BLOCK => {
                let vals: Vec<BigInt> = cells.iter().map(|c| cell_bigint(c).ok_or("non-integer adaptive block value")).collect::<Result<_,_>>()?;
                let (_,blocks)=adaptive_integer_plan(&vals).ok_or("adaptive block planner failed")?;
                for (start,end,min,bits) in blocks {
                    self.out.push_str(&format!("{};{}~{};{}",end-start,min,bits,pack_offsets_big(&vals[start..end],&min,bits)?));
                }
            }
            XORFLT => {
                let vals:Vec<f64>=cells.iter().map(|c|cell_float(c).ok_or("non-float XOR value")).collect::<Result<_,_>>()?;
                self.out.push_str(&xor_float_body(&vals));
            }
            GORILLA => {
                let vals:Vec<f64>=cells.iter().map(|c|cell_float(c).ok_or("non-float Gorilla value")).collect::<Result<_,_>>()?;
                self.out.push_str(&gorilla_float_body(&vals));
            }
            SCALED => {
                let (k, ints) = scaled_values(cells).ok_or("float column cannot be represented as scaled decimals")?;
                let vals: Vec<BigInt> = ints.iter().filter_map(cell_bigint).collect();
                if vals.is_empty() { return Err("scaled decimal column has no numeric values".into()); }
                let min=vals.iter().min().unwrap(); let max=vals.iter().max().unwrap();
                let range = ranged_body_big(&ints, min, max)?;
                // The delta representation cannot carry null/absent markers.
                let delta_record = if vals.len()==cells.len() {
                    let diffs: Vec<BigInt> = vals.windows(2).map(|w| &w[1]-&w[0]).collect();
                    let body = if diffs.is_empty() { String::new() } else { ranged_raw_bigints(&diffs)? };
                    Some(format!("{k};1{}~{body}", vals[0]))
                } else { None };
                let range_record = format!("{k};0{range}");
                if let Some(delta) = delta_record {
                    self.out.push_str(if delta.len() < range_record.len() { &delta } else { &range_record });
                } else { self.out.push_str(&range_record); }
            }
            AFFIX => {
                let (pre,suf)=common_affix(cells).ok_or("string column has no common affix")?;
                self.out.push_str(&text_escape(&pre,"^","%",Some('^')));
                self.out.push_str(&text_escape(&suf,"^","%",Some('^')));
                let cut=suf.chars().count();
                for c in cells {match c{Cell::Absent=>self.out.push('?'),Cell::Value(Value::Null)=>self.out.push('!'),Cell::Value(Value::String(s))=>{let ch:Vec<char>=s.chars().collect();let a=pre.chars().count();let end=ch.len().saturating_sub(cut);let middle:String=if end>=a{ch[a..end].iter().collect()}else{String::new()};self.out.push_str(&typed_string(&middle));},_=>return Err("non-string affix cell".into())}}
            }
            SHARED_DICT => {
                let dict=self.shared_dict.as_ref().ok_or("shared dictionary column has no table dictionary")?;
                let mut ids=HashMap::new();for (i,v) in dict.iter().enumerate(){ids.insert(v.as_str(),i);}
                let mode=self.shared_mode.max(1);let raw_flags=mode-1;let hn=(raw_flags&1) as usize;let ha=((raw_flags>>1)&1) as usize;
                let bits=packed_index_bits(dict.len()+hn+ha);
                self.out.push(char::from_digit(mode as u32,10).ok_or("invalid shared dictionary flags")?);
                let codes:Vec<u64>=cells.iter().map(|c|match c{Cell::Value(Value::String(v))=>ids.get(v.as_str()).copied().map(|x|x as u64).ok_or("shared dictionary string missing"),Cell::Value(Value::Null)=>Ok(dict.len() as u64),Cell::Absent=>Ok((dict.len()+hn as usize) as u64),_=>Err("invalid shared dictionary cell")}).collect::<Result<_,_>>()?;
                self.out.push_str(&pack(&codes,bits));
            }
            PBOOL => {
                let vals: Vec<u64> = cells.iter().map(|c| match c { Cell::Value(Value::Bool(b)) => Ok(if *b {1} else {0}), _ => Err("invalid packed bool cell") }).collect::<Result<_,_>>()?;
                self.out.push_str(&pack(&vals,1));
            }
            DICT => {
                let mut entries:Vec<String>=Vec::new();let mut ids=HashMap::<String,usize>::new();
                for c in cells {if let Some(v)=cell_string(c){if !ids.contains_key(v){let id=entries.len();entries.push(v.to_string());ids.insert(v.to_string(),id);}}}
                self.out.push_str(&format!("{};",entries.len()));for e in &entries{self.out.push_str(&text_escape(e,"^","%",Some('^')));}
                let w=dict_width(entries.len());let hn=cells.iter().any(|c|matches!(c,Cell::Value(Value::Null)));let ha=cells.iter().any(|c|matches!(c,Cell::Absent));
                let plain_len=1+cells.iter().map(|c|match c{Cell::Absent|Cell::Value(Value::Null)=>1,_=>w}).sum::<usize>();
                let bits=packed_index_bits(entries.len()+hn as usize+ha as usize);
                let packed_len=if feature_enabled("pack"){1+(cells.len()*bits+5)/6}else{usize::MAX};
                let mut runs=Vec::<(Cell,usize)>::new();for c in cells{if let Some((last,count))=runs.last_mut(){let same=match (&*last,c){(Cell::Absent,Cell::Absent)=>true,(Cell::Value(a),Cell::Value(b))=>a==b,_=>false};if same{*count+=1;continue;}}runs.push((c.clone(),1));}
                let rle_len=if self.profile=="best" && feature_enabled("rle"){1+runs.iter().map(|(c,n)|(match c{Cell::Absent|Cell::Value(Value::Null)=>1,_=>w})+digits(*n as u128)+1).sum::<usize>()}else{usize::MAX};
                if rle_len<plain_len && rle_len<packed_len {
                    self.out.push('r');for (c,count) in runs{match c{Cell::Absent=>self.out.push('?'),Cell::Value(Value::Null)=>self.out.push('!'),Cell::Value(Value::String(v))=>self.out.push_str(&b62(*ids.get(&v).ok_or("dictionary lookup failed")? as u128,w)),_=>return Err("non-string dictionary cell".into())}self.out.push_str(&b62(count as u128,digits(count as u128)));self.out.push(';');}
                } else if packed_len<plain_len {
                    self.out.push(char::from_digit((1+hn as usize+2*ha as usize) as u32,10).ok_or("invalid dictionary flags")?);
                    let codes:Vec<u64>=cells.iter().map(|c|match c{Cell::Value(Value::String(v))=>Ok(*ids.get(v).ok_or("dictionary lookup failed")? as u64),Cell::Value(Value::Null)=>Ok(entries.len() as u64),Cell::Absent=>Ok((entries.len()+hn as usize) as u64),_=>Err("non-string dictionary cell")}).collect::<Result<_,_>>()?;
                    self.out.push_str(&pack(&codes,bits));
                } else {
                    self.out.push('0');for c in cells{match c{Cell::Absent=>self.out.push('?'),Cell::Value(Value::Null)=>self.out.push('!'),Cell::Value(Value::String(v))=>self.out.push_str(&b62(*ids.get(v).ok_or("dictionary lookup failed")? as u128,w)),_=>return Err("non-string dictionary cell".into())}}
                }
            }
            NEST => {
                let rows: Vec<Value> = cells.iter().map(|c| match c { Cell::Value(v) => Ok::<Value,String>(v.clone()), _ => Err("null/absent nested object".into()) }).collect::<Result<_,String>>()?;
                let cols = rows_to_columns(&rows,&self.profile).ok_or("nested object column has no tabular schema")?;
                self.table_columns(&cols)?;
            }
            ARRAY => {
                let mut lens: Vec<Cell> = Vec::with_capacity(cells.len());
                let mut flat: Vec<Cell> = Vec::new();
                for c in cells {
                    match c {
                        Cell::Absent => lens.push(Cell::Absent),
                        Cell::Value(Value::Null) => lens.push(Cell::Value(Value::Null)),
                        Cell::Value(Value::Array(a)) => {
                            lens.push(Cell::Value(Value::Number(Number::from(a.len() as u64))));
                            flat.extend(a.iter().cloned().map(Cell::Value));
                        }
                        _ => return Err("non-array in array column".into()),
                    }
                }
                let lt = choose_column_type(&lens,&self.profile);
                let vt = choose_column_type(&flat,&self.profile);
                self.out.push(lt); self.column_body(&lens,lt)?;
                self.out.push(vt); self.column_body(&flat,vt)?;
            }
            _ => return Err(format!("encoder does not emit column type {ty:?}")),
        }
        Ok(())
    }
}

const B85: &[u8; 85] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~";
fn base85_encode(data: &[u8]) -> String {
    let mut out = String::new();
    for chunk in data.chunks(4) {
        let mut block = [0u8; 4];
        block[..chunk.len()].copy_from_slice(chunk);
        let mut n = u32::from_be_bytes(block) as u64;
        let mut digits = [0u8; 5];
        for i in (0..5).rev() { digits[i] = B85[(n % 85) as usize]; n /= 85; }
        for b in &digits[..chunk.len()+1] { out.push(*b as char); }
    }
    out
}
fn base85_decode(text: &str) -> Result<Vec<u8>,String> {
    let bytes=text.as_bytes();
    if bytes.iter().any(|b| !B85.contains(b)) { return Err("invalid base-85 character".into()); }
    let mut out=Vec::new();
    let mut p=0usize;
    while p<bytes.len() {
        let len=(bytes.len()-p).min(5);
        if len==1 { return Err("invalid final base-85 group".into()); }
        let pad=5-len;
        let mut n=0u64;
        for i in 0..5 {
            let b=if i<len {bytes[p+i]} else {B85[84]};
            let d=B85.iter().position(|x|*x==b).ok_or("invalid base-85 digit")? as u64;
            n=n*85+d;
        }
        if n>u32::MAX as u64 { return Err("base-85 group overflows 32 bits".into()); }
        let block=(n as u32).to_be_bytes();
        out.extend_from_slice(&block[..4-pad]);
        p+=len;
    }
    Ok(out)
}
fn zlib_compress(data:&[u8], level:u32)->Result<Vec<u8>,String>{
    let mut encoder=ZlibEncoder::new(Vec::new(),Compression::new(level));
    encoder.write_all(data).map_err(|e|e.to_string())?;
    encoder.finish().map_err(|e|e.to_string())
}
fn zlib_decompress(data:&[u8])->Result<Vec<u8>,String>{
    let mut decoder=ZlibDecoder::new(data);
    let mut out=Vec::new();
    decoder.read_to_end(&mut out).map_err(|e|format!("invalid zlib stream: {e}"))?;
    Ok(out)
}

/// Encode a JSON value into TERSE text, using the fast profile by default.
pub fn encode(value: &Value) -> Result<String, String> { encode_with_profile(value, "fast") }

/// Encode TERSE text with ultra, fast, adaptive, or best compression effort.
pub fn encode_with_profile(value: &Value, profile: &str) -> Result<String,String> {
    validate_profile(profile)?;
    let mut e=Encoder::new(profile);e.val(value)?;let raw=e.out;
    if raw.len()<160{return Ok(raw);}
    let candidates=if profile=="best" {text_compression_candidates(raw.as_bytes())?} else if profile=="fast" {
        vec![(0,raw.as_bytes().to_vec()),(1,zlib_compress(raw.as_bytes(),6)?)]
    } else if profile=="ultra" {
        let (codec,packed)=ultra_compress(raw.as_bytes())?;
        if codec==0{vec![(0,raw.as_bytes().to_vec())]}else{vec![(0,raw.as_bytes().to_vec()),(codec,packed)]}
    } else {
        let mut packed=zlib_compress(raw.as_bytes(),1)?;
        if raw.len()>=262144 && packed.len().saturating_mul(20)<=raw.len() {
            let stronger=zlib_compress(raw.as_bytes(),6)?;
            // Match v29's exact acceptance inequality. Although its comment
            // describes a 2% saving, the wire implementation accepts a
            // stronger stream up to roughly 2% larger.
            if stronger.len().saturating_mul(98)<=packed.len().saturating_mul(100) { packed=stronger; }
        }
        vec![(0,raw.as_bytes().to_vec()),(1,packed)]
    };
    let mut best=raw.clone();
    let mut best_len=text_len(&best);
    for (codec,packed) in candidates {
        if codec==0{continue;}
        let prefix=match codec{1=>"~z1",2=>"~b1",3=>"~l1",4=>"~r1",5=>"~s1",9=>"~x1",_=>continue};
        let wrapped=format!("{prefix}{}",base85_encode(&packed));
        if wrapped.len()<best_len{best_len=wrapped.len();best=wrapped;}
    }
    Ok(best)
}
fn validate_profile(profile:&str)->Result<(),String>{if ["ultra","fast","adaptive","best"].contains(&profile){Ok(())}else{Err("profile must be 'ultra', 'fast', 'adaptive', or 'best'".into())}}

struct Decoder {
    chars: Vec<char>,
    pos: usize,
    schemas: Vec<Vec<(String,char)>>,
    shared_dict: Option<Vec<String>>,
}
impl Decoder {
    fn new(s: &str) -> Self { Self { chars: s.chars().collect(), pos: 0, schemas: Vec::new(), shared_dict: None } }
    fn at(&self) -> char { self.chars.get(self.pos).copied().unwrap_or('\0') }
    fn fail<T>(&self, message: &str) -> Result<T,String> { Err(format!("{message} at offset {}", self.pos)) }
    fn take(&mut self, n: usize) -> Result<String,String> {
        let end=self.pos.checked_add(n).filter(|end|*end<=self.chars.len())
            .ok_or_else(||format!("truncated data at offset {}",self.pos))?;
        let s: String = self.chars[self.pos..end].iter().collect(); self.pos = end; Ok(s)
    }
    fn until(&mut self, term: char) -> Result<String,String> {
        let start=self.pos;
        while self.pos < self.chars.len() && self.chars[self.pos] != term { self.pos+=1; }
        if self.pos >= self.chars.len() { return self.fail(&format!("missing {term:?}")); }
        let s: String=self.chars[start..self.pos].iter().collect(); self.pos+=1; Ok(s)
    }
    fn escaped(&mut self) -> Result<String,String> {
        if self.at() != '%' { return self.fail("bad escape marker"); }
        self.pos+=1;
        let len_text=self.until(':')?;
        let n=len_text.parse::<usize>().map_err(|_| format!("bad escape length at offset {}",self.pos))?;
        self.take(n)
    }
    fn caret_str(&mut self) -> Result<String,String> {
        if self.at()=='%' { let s=self.escaped()?; if self.at()!='^' { return self.fail("escaped string not closed"); } self.pos+=1; Ok(s) }
        else { self.until('^') }
    }
    fn header(&mut self) -> Result<Vec<(String,char)>,String> {
        if self.at()=='&' {
            self.pos+=1; let id=self.until(';')?.parse::<usize>().map_err(|_| format!("bad schema reference at offset {}",self.pos))?;
            return self.schemas.get(id).cloned().ok_or_else(|| format!("unknown schema reference {id} at offset {}",self.pos));
        }
        let mut cols=Vec::new();
        while self.pos < self.chars.len() && self.at() != ':' {
            let key=if self.at()=='%' { self.escaped()? } else {
                let start=self.pos;
                while self.pos<self.chars.len() && !is_marker(self.at()) { self.pos+=1; }
                self.chars[start..self.pos].iter().collect::<String>()
            };
            if self.pos>=self.chars.len() { return self.fail("truncated schema"); }
            let ty=self.at(); self.pos+=1; cols.push((key,ty));
        }
        if self.at()!=':' { return self.fail("missing schema colon"); }
        self.pos+=1; self.schemas.push(cols.clone()); Ok(cols)
    }
    fn parse_i128(&mut self, term: char) -> Result<i128,String> {
        let s=self.until(term)?; s.parse::<i128>().map_err(|_| format!("invalid integer {s:?} at offset {}",self.pos))
    }
    fn parse_bigint(&mut self, term: char) -> Result<BigInt,String> {
        let s=self.until(term)?;
        BigInt::parse_bytes(s.as_bytes(),10).ok_or_else(||format!("invalid arbitrary-precision integer {s:?} at offset {}",self.pos))
    }
    fn parse_usize(&mut self, term: char) -> Result<usize,String> {
        let s=self.until(term)?; s.parse::<usize>().map_err(|_| format!("invalid unsigned integer {s:?} at offset {}",self.pos))
    }
    fn json_int(n: i128) -> Result<Value,String> { Ok(Value::Number(number_from_i128(n)?)) }
    fn cell(&mut self, ty: char) -> Result<Cell,String> {
        let c=self.at();
        if c=='!' { self.pos+=1; return Ok(Cell::Value(Value::Null)); }
        if c=='?' { self.pos+=1; return Ok(Cell::Absent); }
        match ty {
            MIXED => Ok(Cell::Value(self.val()?)),
            BOOL => { if c!='0' && c!='1' { return self.fail("bad bool"); } self.pos+=1; Ok(Cell::Value(Value::Bool(c=='1'))) }
            STR => Ok(Cell::Value(Value::String(self.caret_str()?))),
            INT => { let n=self.parse_bigint('~')?; Ok(Cell::Value(Value::Number(big_number(&n)?))) }
            FLT => { let s=self.until('#')?; let f=parse_float_token(&s).map_err(|_| format!("invalid float {s:?} at offset {}",self.pos))?; if !f.is_finite() { return self.fail("non-finite float"); } Ok(Cell::Value(Value::Number(Number::from_f64(f).ok_or("invalid float")?))) }
            _ => self.fail(&format!("bad cell type {ty:?}")),
        }
    }
    fn ranged(&mut self,n:usize)->Result<Vec<Cell>,String>{
        let min=self.parse_bigint('~')?;
        let w=self.parse_usize(';')?;
        if w==0 { return self.fail("invalid ranged width"); }
        let mut out=Vec::with_capacity(n);
        for _ in 0..n {
            match self.at() {
                '!' => {self.pos+=1;out.push(Cell::Value(Value::Null));}
                '?' => {self.pos+=1;out.push(Cell::Absent);}
                _ => {
                    let offset=unb62_big(&self.take(w)?)?;
                    let value=min.clone()+BigInt::from(offset);
                    out.push(Cell::Value(Value::Number(big_number(&value)?)));
                }
            }
        }
        Ok(out)
    }
    fn read_shared_dictionary(&mut self)->Result<Vec<String>,String>{let n=self.parse_usize(';')?;let mut d=Vec::with_capacity(n);for _ in 0..n{d.push(self.caret_str()?);}Ok(d)}
    fn rows_from_columns(&self, cols:&[(String,char)], data:Vec<Vec<Cell>>, n:usize)->Result<Vec<Value>,String>{
        let mut rows: Vec<Map<String,Value>> = (0..n).map(|_|Map::new()).collect();
        for ((key,_),values) in cols.iter().zip(data) {
            if values.len()!=n { return self.fail("column length mismatch"); }
            for (row,c) in rows.iter_mut().zip(values) { if let Cell::Value(v)=c { row.insert(key.clone(),v); } }
        }
        Ok(rows.into_iter().map(Value::Object).collect())
    }
    fn unpack_values(&mut self,n:usize,bits:usize)->Result<Vec<u64>,String>{unpack(&self.chars,&mut self.pos,n,bits)}
    fn column(&mut self,ty:char,n:usize)->Result<Vec<Cell>,String>{
        match ty {
            SEQ => {
                let a=self.parse_bigint('~')?;let step=self.parse_bigint('~')?;
                let mut out=Vec::with_capacity(n);
                for i in 0..n { let v=&a+(&step*BigInt::from(i));out.push(Cell::Value(Value::Number(big_number(&v)?))); }
                Ok(out)
            }
            RANGED => self.ranged(n),
            DELTA => {
                if n==0 { return Ok(Vec::new()); }
                let mut prev=self.parse_bigint('~')?;
                let mut out=vec![Cell::Value(Value::Number(big_number(&prev)?))];
                for delta in self.ranged(n-1)? {
                    let d=match delta {Cell::Value(Value::Number(v))=>BigInt::parse_bytes(v.to_string().as_bytes(),10).ok_or("invalid delta")?,_=>return self.fail("null in delta column")};
                    prev+=d;out.push(Cell::Value(Value::Number(big_number(&prev)?)));
                }
                Ok(out)
            }
            INT_PACK => {
                let min=self.parse_bigint('~')?;let bits=self.parse_usize(';')?;
                let xs=self.unpack_values(n,bits)?;
                xs.into_iter().map(|x|{let v=&min+BigInt::from(x);Ok(Cell::Value(Value::Number(big_number(&v)?)))}).collect()
            }
            BLOCK_INT => {
                let block=self.parse_usize(';')?;if block==0||block>4096{return self.fail("invalid integer block size");}
                let mut out=Vec::with_capacity(n);let mut rem=n;
                while rem>0 {let cnt=block.min(rem);let min=self.parse_bigint('~')?;let bits=self.parse_usize(';')?;for x in self.unpack_values(cnt,bits)?{let v=&min+BigInt::from(x);out.push(Cell::Value(Value::Number(big_number(&v)?)));}rem-=cnt;}
                Ok(out)
            }
            ADAPT_BLOCK => {
                let mut out=Vec::with_capacity(n);
                while out.len()<n {let cnt=self.parse_usize(';')?;if cnt==0||cnt>4096.min(n-out.len()){return self.fail("invalid adaptive integer block count");}let min=self.parse_bigint('~')?;let bits=self.parse_usize(';')?;for x in self.unpack_values(cnt,bits)?{let v=&min+BigInt::from(x);out.push(Cell::Value(Value::Number(big_number(&v)?)));}}
                Ok(out)
            }
            DELTA2 => {
                if n==0 { return Ok(Vec::new()); }
                let mut prev=self.parse_bigint('~')?;let mut delta=self.parse_bigint('~')?;
                let mut out=vec![Cell::Value(Value::Number(big_number(&prev)?))];
                if n>1 {prev+=&delta;out.push(Cell::Value(Value::Number(big_number(&prev)?)));}
                if n>2 {for dd in self.ranged(n-2)?{let d=match dd{Cell::Value(Value::Number(x))=>BigInt::parse_bytes(x.to_string().as_bytes(),10).ok_or("invalid delta2")?,_=>return self.fail("null in delta-of-delta column")};delta+=d;prev+=&delta;out.push(Cell::Value(Value::Number(big_number(&prev)?)));}}
                Ok(out)
            }
            SHARED_DICT => {
                let d=self.shared_dict.clone().ok_or("shared dictionary column without table dictionary")?;let flags=self.take(1)?.parse::<u8>().map_err(|_|"invalid shared dictionary flags")?.checked_sub(1).ok_or("invalid shared dictionary flags")?;let hn=(flags&1) as usize;let ha=(flags>>1) as usize;let bits=packed_index_bits(d.len()+hn+ha);let codes=self.unpack_values(n,bits)?;let mut out=Vec::with_capacity(n);for code in codes{if code<(d.len() as u64){out.push(Cell::Value(Value::String(d[code as usize].clone())));}else if hn>0&&code==d.len() as u64{out.push(Cell::Value(Value::Null));}else if ha>0&&code==(d.len()+hn) as u64{out.push(Cell::Absent);}else{return self.fail("bad shared dictionary code");}}Ok(out)
            }
            GORILLA => {
                let first=u64::try_from(unb64_wide(&self.take(11)?)?).map_err(|_| "invalid 64-bit float word")?;let mut prev=first;let mut window: Option<(usize,usize)> = None;let mut out=vec![Cell::Value(Value::Number(Number::from_f64(bits_float(first)).ok_or("invalid Gorilla float")?))];
                for _ in 0..n.saturating_sub(1){let tag=self.take(1)?;let cur=if tag=="0"{prev}else if tag=="1"{let (leading,width)=window.ok_or("Gorilla window reuse before definition")?;let trailing=64-leading-width;let payload=unb64(&self.take((width+5)/6)?)?;if width<64&&payload>=(1u64<<width){return self.fail("invalid Gorilla payload");}let xor=payload.checked_shl(trailing as u32).ok_or("Gorilla payload overflow")?;if xor==0||(64 - xor.leading_zeros() as usize) > (64-leading)||(xor.trailing_zeros() as usize) < trailing{return self.fail("invalid reused Gorilla window");}prev^xor}else if tag=="2"{let leading=b64_index(self.take(1)?.chars().next().unwrap())? as usize;let width=b64_index(self.take(1)?.chars().next().unwrap())? as usize+1;if leading+width>64{return self.fail("invalid Gorilla bit window");}let trailing=64-leading-width;let payload=unb64(&self.take((width+5)/6)?)?;if width<64&&payload>=(1u64<<width){return self.fail("invalid Gorilla payload");}let xor=payload.checked_shl(trailing as u32).ok_or("Gorilla payload overflow")?;if xor==0||(64 - xor.leading_zeros() as usize) != (64-leading)||(xor.trailing_zeros() as usize) != trailing{return self.fail("non-canonical Gorilla payload");}window=Some((leading,width));prev^xor}else{return self.fail("invalid Gorilla token");};let f=bits_float(cur);if !f.is_finite(){return self.fail("non-finite Gorilla float");}out.push(Cell::Value(Value::Number(Number::from_f64(f).ok_or("invalid Gorilla float")?)));prev=cur;}Ok(out)
            }
            XORFLT => {
                let first=u64::try_from(unb64_wide(&self.take(11)?)?).map_err(|_| "invalid 64-bit float word")?;let mut prev=first;let mut out=vec![Cell::Value(Value::Number(Number::from_f64(bits_float(first)).ok_or("invalid XOR float")?))];
                for _ in 0..n.saturating_sub(1){let wc=self.take(1)?.chars().next().unwrap();let cur=if wc=='0'{prev}else{let w=b64_index(wc)? as usize;if w==0||w>11{return self.fail("invalid XOR width");}prev^unb64(&self.take(w)?)?};let f=bits_float(cur);if !f.is_finite(){return self.fail("non-finite XOR float");}out.push(Cell::Value(Value::Number(Number::from_f64(f).ok_or("invalid XOR float")?)));prev=cur;}Ok(out)
            }
            SCALED => {
                let k=self.parse_usize(';')?;
                if k>308{return self.fail("decimal scale is too large");}
                let power=10f64.powi(k as i32);
                let mode=self.take(1)?;
                let ints=if mode=="0" { self.ranged(n)? } else {
                    let mut out=Vec::with_capacity(n);
                    if n>0 {
                        let mut prev=self.parse_bigint('~')?;
                        out.push(Cell::Value(Value::Number(big_number(&prev)?)));
                        for d in self.ranged(n-1)? {
                            let dv=match d{Cell::Value(Value::Number(x))=>BigInt::parse_bytes(x.to_string().as_bytes(),10).ok_or("invalid scaled delta")?,_=>return self.fail("null in scaled delta")};
                            prev+=dv;out.push(Cell::Value(Value::Number(big_number(&prev)?)));
                        }
                    }
                    out
                };
                let mut vals=Vec::with_capacity(ints.len());
                for cell in ints {match cell {
                    Cell::Absent=>vals.push(Cell::Absent),
                    Cell::Value(Value::Null)=>vals.push(Cell::Value(Value::Null)),
                    Cell::Value(Value::Number(x))=>{
                        let integer=BigInt::parse_bytes(x.to_string().as_bytes(),10).ok_or("invalid scaled integer")?;
                        let f=integer.to_f64().ok_or("scaled integer cannot be represented as float")?/power;
                        if !f.is_finite(){return self.fail("invalid scaled float");}
                        vals.push(Cell::Value(Value::Number(Number::from_f64(f).ok_or("invalid scaled float")?)));
                    }
                    _=>return self.fail("invalid scaled float cell"),
                }}
                Ok(vals)
            }
            AFFIX => {let pre=self.caret_str()?;let suf=self.caret_str()?;let vals=(0..n).map(|_|self.cell(STR)).collect::<Result<Vec<_>,_>>()?;Ok(vals.into_iter().map(|c|match c{Cell::Absent=>Cell::Absent,Cell::Value(Value::Null)=>Cell::Value(Value::Null),Cell::Value(Value::String(s))=>Cell::Value(Value::String(format!("{pre}{s}{suf}"))),x=>x}).collect())}
            NEST => {let cols=self.header()?;let old=self.shared_dict.clone();if cols.iter().any(|(_,t)|*t==SHARED_DICT){self.shared_dict=Some(self.read_shared_dictionary()?);}let data=cols.iter().map(|(_,t)|self.column(*t,n)).collect::<Result<Vec<_>,_>>()?;self.shared_dict=old;let rows=self.rows_from_columns(&cols,data,n)?;Ok(rows.into_iter().map(Cell::Value).collect())}
            ARRAY => {
                let lt=self.take(1)?.chars().next().ok_or("missing array length type")?;
                let lens=self.column(lt,n)?;
                let mut total=0usize;
                for cell in &lens {
                    match cell {
                        Cell::Absent|Cell::Value(Value::Null)=>(),
                        Cell::Value(value)=>{
                            let len=value_i128(value)
                                .and_then(|x|usize::try_from(x).ok())
                                .ok_or_else(||format!("invalid array length at offset {}",self.pos))?;
                            total=total.checked_add(len).ok_or("array flattened length overflow")?;
                        }
                    }
                }
                let vt=self.take(1)?.chars().next().ok_or("missing array value type")?;
                // Packed and predictive columns can encode many values in a
                // few characters, so bound decoded expansion by the same
                // implementation limit used for table rows instead of input
                // length (which would reject valid compressed arrays).
                if total>MAX_DECODED_CELLS {
                    return self.fail("array flattened length is unreasonable");
                }
                let flat=self.column(vt,total)?;
                let mut out=Vec::with_capacity(n);
                let mut p=0usize;
                for cell in lens {
                    match cell {
                        Cell::Value(Value::Number(value))=>{
                            let len=usize::try_from(value.to_string().parse::<i128>().map_err(|_|"invalid array length")?)
                                .map_err(|_|"negative array length")?;
                            let end=p.checked_add(len).filter(|end|*end<=flat.len())
                                .ok_or("array value count mismatch")?;
                            let mut array=Vec::with_capacity(len);
                            for item in &flat[p..end] {
                                match item { Cell::Value(value)=>array.push(value.clone()), Cell::Absent=>array.push(Value::Null) }
                            }
                            p=end;
                            out.push(Cell::Value(Value::Array(array)));
                        }
                        Cell::Absent=>out.push(Cell::Absent),
                        Cell::Value(Value::Null)=>out.push(Cell::Value(Value::Null)),
                        _=>return self.fail("invalid array length cell"),
                    }
                }
                if p!=flat.len(){return self.fail("unused array values");}
                Ok(out)
            }
            PBOOL => {let xs=self.unpack_values(n,1)?;Ok(xs.into_iter().map(|x|Cell::Value(Value::Bool(x==1))).collect())}
            DICT => {
                let d=self.parse_usize(';')?;let mut entries=Vec::with_capacity(d);for _ in 0..d{entries.push(self.caret_str()?);}let mode=self.take(1)?;let mut out=Vec::with_capacity(n);
                if mode=="r"{let w=dict_width(d);while out.len()<n{let c=self.at();let val=if c=='!'{self.pos+=1;Cell::Value(Value::Null)}else if c=='?'{self.pos+=1;Cell::Absent}else{let id=usize::try_from(unb62(&self.take(w)?)?).map_err(|_|"dictionary index overflow")?;Cell::Value(Value::String(entries.get(id).ok_or("dictionary index out of range")?.clone()))};let run_text=self.until(';')?;let run=usize::try_from(unb62(&run_text)?).map_err(|_|"dictionary run length overflow")?;if run==0||out.len()+run>n{return self.fail("bad run length");}for _ in 0..run{out.push(val.clone());}}return Ok(out);}
                if mode=="0"{let w=dict_width(d);for _ in 0..n{let c=self.at();if c=='!'{self.pos+=1;out.push(Cell::Value(Value::Null));}else if c=='?'{self.pos+=1;out.push(Cell::Absent);}else{let id=usize::try_from(unb62(&self.take(w)?)?).map_err(|_|"dictionary index overflow")?;out.push(Cell::Value(Value::String(entries.get(id).ok_or("dictionary index out of range")?.clone())));}}return Ok(out);}
                let m=mode.parse::<u8>().map_err(|_|"bad dictionary mode")?;let flags=m.checked_sub(1).ok_or("bad dictionary mode")?;let hn=(flags&1) as usize;let ha=(flags>>1) as usize;let bits=packed_index_bits(d+hn+ha);for code in self.unpack_values(n,bits)?{if code<d as u64{out.push(Cell::Value(Value::String(entries[code as usize].clone())));}else if hn>0&&code==d as u64{out.push(Cell::Value(Value::Null));}else if ha>0&&code==(d+hn) as u64{out.push(Cell::Absent);}else{return self.fail("bad dictionary code");}}Ok(out)
            }
            _ => (0..n).map(|_|self.cell(ty)).collect(),
        }
    }
    fn val(&mut self)->Result<Value,String>{
        if self.pos>=self.chars.len(){return self.fail("unexpected end");}
        match self.at(){
            '!' => {self.pos+=1;Ok(Value::Null)}
            '%' => Ok(Value::String(self.caret_str()?)),
            '{' => {self.pos+=1;let cols=self.header()?;let mut row=Map::new();for (k,t) in cols{if ![INT,FLT,STR,BOOL,MIXED].contains(&t){return self.fail("column type not allowed in object");}if let Cell::Value(v)=self.cell(t)?{row.insert(k,v);}}if self.at()!='}'{return self.fail("object not closed");}self.pos+=1;Ok(Value::Object(row))}
            '[' => {self.pos+=1;let mut a=Vec::new();while self.pos<self.chars.len()&&self.at()!=']'{a.push(self.val()?);}if self.at()!=']'{return self.fail("array not closed");}self.pos+=1;Ok(Value::Array(a))}
            '<' => self.table(),
            _ => {
                let start=self.pos;while self.pos<self.chars.len()&&!"~#^`".contains(self.at()){self.pos+=1;}
                if self.pos==self.chars.len(){return self.fail("unterminated value");}
                let tok:String=self.chars[start..self.pos].iter().collect();let term=self.at();self.pos+=1;
                match term{
                    INT=>{
                        let n=BigInt::parse_bytes(tok.as_bytes(),10).ok_or_else(||format!("invalid integer near offset {}",self.pos))?;
                        Ok(Value::Number(big_number(&n)?))
                    }
                    FLT=>{let f=parse_float_token(&tok).map_err(|_|format!("invalid float near offset {}",self.pos))?;if !f.is_finite(){return self.fail("non-finite float");}Ok(Value::Number(Number::from_f64(f).ok_or("invalid float")?))}
                    STR=>Ok(Value::String(tok)),
                    BOOL=>{if tok!="0"&&tok!="1"{return self.fail("bad bool");}Ok(Value::Bool(tok=="1"))}
                    _=>self.fail("unknown scalar terminator"),
                }
            }
        }
    }
    fn table(&mut self)->Result<Value,String>{
        self.pos+=1;let n=self.parse_usize(';')?;if n>MAX_DECODED_CELLS{return self.fail("table row count is unreasonable");}
        let cols=self.header()?;let old=self.shared_dict.clone();if cols.iter().any(|(_,t)|*t==SHARED_DICT){self.shared_dict=Some(self.read_shared_dictionary()?);}let mut data=Vec::with_capacity(cols.len());for (_,t) in &cols{data.push(self.column(*t,n)?);}self.shared_dict=old;
        if self.at()!='>'{return self.fail("table not closed");}self.pos+=1;Ok(Value::Array(self.rows_from_columns(&cols,data,n)?))
    }
}

/// Decode TERSE text into a JSON value, including all text transport wrappers.
pub fn decode(text:&str)->Result<Value,String>{
    let (source_buf,source)=if text.starts_with("~z1")||text.starts_with("~b1")||text.starts_with("~l1")||text.starts_with("~r1")||text.starts_with("~s1")||text.starts_with("~x1") {
        let codec=&text[1..2];let packed=base85_decode(&text[3..])?;
        let raw=decompress_payload(match codec{"z"=>1,"b"=>2,"l"=>3,"r"=>4,"s"=>5,"x"=>9,_=>return Err("unknown TERSE wrapper".into())},&packed)?;
        let decoded=String::from_utf8(raw).map_err(|e|format!("decompressed TERSE is not UTF-8: {e}"))?;
        (Some(decoded.clone()),decoded)
    }else{(None,text.to_string())};
    let mut d=Decoder::new(&source);let value=d.val()?;
    if d.pos!=d.chars.len(){return Err(format!("trailing data at offset {}",d.pos));}
    let _=source_buf;
    Ok(value)
}

// ---------------------------------------------------------------------------
// Binary transports (TRB v1-v3), native trees, corpus/model and stream APIs.
// The wire tags and magic values below mirror TERSE v29.

const BINARY_V1: &[u8;4]=b"TRB\x01";
const BINARY_V2: &[u8;4]=b"TRB\x02";
const BINARY_V3: &[u8;4]=b"TRB\x03";
const CORPUS_V1: &[u8;4]=b"TRC1";
const CORPUS_V2: &[u8;4]=b"TRC2";
const CORPUS_V3: &[u8;4]=b"TRC3";
const CORPUS_V4: &[u8;4]=b"TRC4";
const CORPUS_V5: &[u8;4]=b"TRC5";
const CORPUS_V6: &[u8;4]=b"TRC6";
const CORPUS_V7: &[u8;4]=b"TRC7";
const CORPUS_V8: &[u8;4]=b"TRC8";
const MODEL_V1: &[u8;4]=b"TRM1";
const MODEL_V2: &[u8;4]=b"TRM2";
const MODEL_V3: &[u8;4]=b"TRM3";
const MODEL_V4: &[u8;4]=b"TRM4";
const MODEL_DOC: &[u8;4]=b"TRD1";

fn put_uvarint(mut n:u128,out:&mut Vec<u8>){
    while n>=0x80 {out.push(((n as u8)&0x7f)|0x80);n>>=7;}out.push(n as u8);
}
fn get_uvarint(data:&[u8],pos:&mut usize)->Result<u128,String>{
    let mut value=0u128;let mut shift=0u32;
    loop {if *pos>=data.len(){return Err("truncated unsigned varint".into());}let b=data[*pos];*pos+=1;
        let part=(b&0x7f) as u128;
        if shift>=128 || part>(u128::MAX>>shift){return Err("unsigned varint overflow".into());}
        value|=part<<shift;
        if b&0x80==0{return Ok(value);}
        shift+=7;if shift>126{return Err("unsigned varint is too large".into());}
    }
}
fn zigzag(n:i128)->u128{if n>=0{(n as u128)<<1}else{((n.unsigned_abs()-1)<<1)|1}}
fn unzigzag(n:u128)->Result<i128,String>{
    if n&1==0 {i128::try_from(n/2).map_err(|_|"decoded integer exceeds i128".into())}
    else {let m=i128::try_from(n/2).map_err(|_|"decoded integer exceeds i128".to_string())?;Ok(-m-1)}
}
fn big_integer_value(v:&Value)->Result<BigInt,String>{
    let text=match v{Value::Number(n) if is_integer_number(n)=>n.to_string(),_=>return Err("expected integer JSON number".into())};
    BigInt::parse_bytes(text.as_bytes(),10).ok_or_else(||"invalid arbitrary-precision integer".into())
}
fn big_number(n:&BigInt)->Result<Number,String>{n.to_string().parse::<Number>().map_err(|e|format!("invalid arbitrary-precision JSON integer: {e}"))}
fn big_zigzag(n:&BigInt)->BigUint{
    let (sign,bytes)=n.to_bytes_be();let mag=BigUint::from_bytes_be(&bytes);
    if sign==Sign::Minus{(mag<<1usize)-BigUint::one()}else{mag<<1usize}
}
fn big_unzigzag(n:BigUint)->BigInt{
    let half=&n>>1usize;
    if (&n & BigUint::one())==BigUint::one(){-(BigInt::from(half)+BigInt::one())}else{BigInt::from(half)}
}
fn put_big_uvarint(mut n:BigUint,out:&mut Vec<u8>){
    let mask=BigUint::from(0x7fu8);
    while n>=BigUint::from(0x80u8){let b=(&n & &mask).to_u8().unwrap_or(0);out.push(b|0x80);n>>=7usize;}
    out.push(n.to_u8().unwrap_or(0));
}
fn get_big_uvarint(data:&[u8],pos:&mut usize)->Result<BigUint,String>{
    let mut value=BigUint::zero();let mut shift=0usize;
    loop{if *pos>=data.len(){return Err("truncated arbitrary-precision varint".into());}let b=data[*pos];*pos+=1;
        value|=BigUint::from((b&0x7f) as u32)<<shift;
        if b&0x80==0{return Ok(value);}
        shift=shift.checked_add(7).ok_or("arbitrary-precision varint overflow")?;
        if shift>1_000_000{return Err("arbitrary-precision varint is unreasonably large".into());}
    }
}
fn read_blob<'a>(data:&'a [u8],pos:&mut usize)->Result<&'a [u8],String>{let n=usize::try_from(get_uvarint(data,pos)?).map_err(|_|"blob length too large")?;if n>data.len().saturating_sub(*pos){return Err("truncated length-prefixed blob".into());}let out=&data[*pos..*pos+n];*pos+=n;Ok(out)}
fn write_blob(data:&[u8],out:&mut Vec<u8>){put_uvarint(data.len() as u128,out);out.extend_from_slice(data);}

fn count_strings(value:&Value,counts:&mut Vec<(String,usize)>,index:&mut HashMap<String,usize>)->Result<(),String>{
    fn bump(s:&str,counts:&mut Vec<(String,usize)>,index:&mut HashMap<String,usize>){if let Some(i)=index.get(s){counts[*i].1+=1;}else{let i=counts.len();counts.push((s.to_string(),1));index.insert(s.to_string(),i);}}
    match value {
        Value::String(s)=>bump(s,counts,index),
        Value::Array(a)=>for v in a{count_strings(v,counts,index)?;},
        Value::Object(m)=>for (k,v) in m{bump(k,counts,index);count_strings(v,counts,index)?;},
        Value::Null|Value::Bool(_)|Value::Number(_)=>{},
    }Ok(())
}
fn train_string_dictionary(values:&[Value])->Vec<String>{
    let mut counts=Vec::new();let mut index=HashMap::new();for v in values{let _=count_strings(v,&mut counts,&mut index);}
    let mut candidates:Vec<(i128,String,usize,usize,usize)>=counts.into_iter().filter_map(|(s,c)|{
        if c<2{return None;}let size=s.as_bytes().len();let length_cost=uvarint_len(size as u128)+size;let inline=1+length_cost;let score=(c as i128)*(inline as i128-2)-length_cost as i128;
        if score>0{Some((score,s,c,length_cost,inline))}else{None}
    }).collect();
    // Python sorts (score, count, entry-cost) in reverse order; stable sorting
    // preserves first-seen Counter order when all three fields tie.
    candidates.sort_by(|a,b|b.0.cmp(&a.0).then(b.2.cmp(&a.2)).then(b.3.cmp(&a.3)));
    let mut out=Vec::new();for (_score,s,c,length_cost,inline) in candidates{let ref_cost=1+uvarint_len(out.len() as u128);if inline>ref_cost && c*(inline-ref_cost)>length_cost{out.push(s);}}out
}
fn uvarint_len(mut n:u128)->usize{let mut size=1;while n>=128{n>>=7;size+=1;}size}
fn encode_dictionary(dict:&[String])->Vec<u8>{let mut out=Vec::new();put_uvarint(dict.len() as u128,&mut out);for s in dict{write_blob(s.as_bytes(),&mut out);}out}
fn decode_dictionary(data:&[u8],pos:&mut usize)->Result<Vec<String>,String>{
    let n=usize::try_from(get_uvarint(data,pos)?).map_err(|_|"dictionary count too large")?;if n>data.len(){return Err("impossible corpus dictionary size".into());}
    let mut out=Vec::with_capacity(n);let mut seen=HashSet::new();for _ in 0..n{let b=read_blob(data,pos)?;let s=String::from_utf8(b.to_vec()).map_err(|e|e.to_string())?;if !seen.insert(s.clone()){return Err("duplicate string in corpus dictionary".into());}out.push(s);}Ok(out)
}
fn string_ids(dict:&[String])->HashMap<String,usize>{dict.iter().enumerate().map(|(i,s)|(s.clone(),i)).collect()}

/// Encode the native typed-tree representation used by TRB2 and TRC1.
/// The dictionary order is first-seen traversal order, matching Python's
/// insertion-ordered Counter; only strings referenced more than once are kept.
fn native_encode(value:&Value)->Result<Vec<u8>,String>{
    let mut counts=Vec::<(String,usize)>::new();
    let mut index=HashMap::<String,usize>::new();
    count_strings(value,&mut counts,&mut index)?;
    let dictionary:Vec<String>=counts.into_iter().filter_map(|(text,count)|
        (count>1).then_some(text)
    ).collect();
    let ids=string_ids(&dictionary);

    let mut out=Vec::new();
    put_uvarint(dictionary.len() as u128,&mut out);
    for text in &dictionary { write_blob(text.as_bytes(),&mut out); }

    fn put(value:&Value,ids:&HashMap<String,usize>,out:&mut Vec<u8>)->Result<(),String>{
        match value {
            Value::Null=>out.push(0),
            Value::Bool(false)=>out.push(1),
            Value::Bool(true)=>out.push(2),
            Value::Number(n) if is_integer_number(n)=>{
                out.push(3);
                put_big_uvarint(big_zigzag(&big_integer_value(value)?),out);
            }
            Value::Number(n)=>{
                let f=n.as_f64().ok_or("JSON float cannot be represented as f64")?;
                if !f.is_finite(){return Err("NaN/Infinity are not representable in JSON".into());}
                out.push(4);out.extend_from_slice(&f.to_bits().to_be_bytes());
            }
            Value::String(text)=>{
                if let Some(id)=ids.get(text){out.push(5);put_uvarint(*id as u128,out);}
                else{out.push(8);write_blob(text.as_bytes(),out);}
            }
            Value::Array(items)=>{
                out.push(6);put_uvarint(items.len() as u128,out);
                for item in items{put(item,ids,out)?;}
            }
            Value::Object(object)=>{
                out.push(7);put_uvarint(object.len() as u128,out);
                for (key,item) in object {
                    if let Some(id)=ids.get(key){out.push(5);put_uvarint(*id as u128,out);}
                    else{out.push(8);write_blob(key.as_bytes(),out);}
                    put(item,ids,out)?;
                }
            }
        }
        Ok(())
    }
    put(value,&ids,&mut out)?;
    Ok(out)
}

fn tree_encode(value:&Value,ids:&HashMap<String,usize>,out:&mut Vec<u8>)->Result<(),String>{
    match value {
        Value::Null=>out.push(0),Value::Bool(false)=>out.push(1),Value::Bool(true)=>out.push(2),
        Value::Number(n) if is_integer_number(n)=>{out.push(3);put_big_uvarint(big_zigzag(&big_integer_value(value)?),out);},
        Value::Number(n)=>{let f=n.as_f64().ok_or("invalid JSON float")?;if !f.is_finite(){return Err("NaN/Infinity are not representable in JSON".into());}out.push(4);out.extend_from_slice(&f.to_bits().to_be_bytes());},
        Value::String(s)=>if let Some(id)=ids.get(s){out.push(5);put_uvarint(*id as u128,out);}else{out.push(8);write_blob(s.as_bytes(),out);},
        Value::Array(a)=>{out.push(6);put_uvarint(a.len() as u128,out);for v in a{tree_encode(v,ids,out)?;}},
        Value::Object(m)=>{out.push(7);put_uvarint(m.len() as u128,out);for (k,v) in m{tree_encode(&Value::String(k.clone()),ids,out)?;tree_encode(v,ids,out)?;}},
    }Ok(())
}
fn tree_decode_with_limit(data:&[u8],dict:&[String],max_depth:usize)->Result<Value,String>{
    enum Frame {
        Array { remaining: usize, values: Vec<Value> },
        Object { remaining: usize, values: Map<String,Value>, key: Option<String> },
    }
    let mut p=0usize;
    let mut stack=Vec::<Frame>::new();
    let mut completed:Option<Value>=None;
    loop {
        if let Some(value)=completed.take() {
            if let Some(frame)=stack.last_mut() {
                let frame_done=match frame {
                    Frame::Array{remaining,values}=>{
                        values.push(value);
                        *remaining-=1;
                        *remaining==0
                    }
                    Frame::Object{remaining,values,key}=>if let Some(name)=key.take(){
                        if values.contains_key(&name){return Err("duplicate corpus object key".into());}
                        values.insert(name,value);
                        *remaining-=1;
                        *remaining==0
                    }else{
                        let name=value.as_str().ok_or("corpus object key is not a string")?.to_string();
                        *key=Some(name);
                        false
                    },
                };
                if frame_done {
                    let frame=stack.pop().ok_or("invalid corpus decoder frame")?;
                    completed=Some(match frame {
                        Frame::Array{values,..}=>Value::Array(values),
                        Frame::Object{values,..}=>Value::Object(values),
                    });
                }
                continue;
            }
            if p!=data.len(){return Err("trailing bytes after corpus document".into());}
            return Ok(value);
        }

        if stack.len()>max_depth{return Err("corpus binary nesting is too deep".into());}
        if p>=data.len(){return Err("truncated corpus document".into());}
        let tag=data[p];p+=1;
        match tag {
            0=>completed=Some(Value::Null),
            1=>completed=Some(Value::Bool(false)),
            2=>completed=Some(Value::Bool(true)),
            3=>{let n=big_unzigzag(get_big_uvarint(data,&mut p)?);completed=Some(Value::Number(big_number(&n)?));},
            4=>{if data.len().saturating_sub(p)<8{return Err("truncated corpus float".into());}let mut b=[0u8;8];b.copy_from_slice(&data[p..p+8]);p+=8;let f=f64::from_bits(u64::from_be_bytes(b));if !f.is_finite(){return Err("non-finite corpus float".into());}completed=Some(Value::Number(Number::from_f64(f).ok_or("invalid float")?));},
            5=>{let id=usize::try_from(get_uvarint(data,&mut p)?).map_err(|_|"string dictionary id too large")?;completed=Some(Value::String(dict.get(id).ok_or("invalid corpus dictionary reference")?.clone()));},
            8=>completed=Some(Value::String(String::from_utf8(read_blob(data,&mut p)?.to_vec()).map_err(|e|e.to_string())?)),
            6=>{let n=usize::try_from(get_uvarint(data,&mut p)?).map_err(|_|"array count too large")?;if n>data.len().saturating_sub(p){return Err("impossible corpus array length".into());}if n==0{completed=Some(Value::Array(Vec::new()));}else{stack.push(Frame::Array{remaining:n,values:Vec::with_capacity(n)});}},
            7=>{let n=usize::try_from(get_uvarint(data,&mut p)?).map_err(|_|"object count too large")?;if n>data.len().saturating_sub(p)/2{return Err("impossible corpus object length".into());}if n==0{completed=Some(Value::Object(Map::new()));}else{stack.push(Frame::Object{remaining:n,values:Map::new(),key:None});}},
            _=>return Err(format!("unknown corpus binary tag: {tag}")),
        }
    }
}
// Python v29's shared corpus-tree decoder has a 1,000-level limit.
fn tree_decode(data:&[u8],dict:&[String])->Result<Value,String>{tree_decode_with_limit(data,dict,1000)}
fn native_decode(data:&[u8])->Result<Value,String>{
    let mut p=0;let dict=decode_dictionary(data,&mut p)?;
    // TRB native trees and TRC local-dictionary documents use _native_decode,
    // whose reference implementation permits 10,000 nested levels.
    tree_decode_with_limit(&data[p..],&dict,10000)
}

// Codec 9 stores an LZ4-compatible block preceded by the original byte length
// as a little-endian u64. The ultra selector probes this low-latency backend
// against Zstandard level 1 before choosing one codec for the complete input.
fn lz4_block_compress(raw:&[u8])->Vec<u8>{
    if raw.is_empty(){return Vec::new();}
    let target=(raw.len()/4).clamp(256,1<<16);
    let table_size=target.next_power_of_two().min(1<<16);
    let mask=table_size-1;
    let mut table=vec![usize::MAX;table_size];
    let mut out=Vec::with_capacity(raw.len());
    let(mut pos,mut anchor)=(0usize,0usize);
    while raw.len()-pos>=12 {
        let word=u32::from_le_bytes(raw[pos..pos+4].try_into().unwrap());
        let slot=(word.wrapping_mul(2_654_435_761)>>16) as usize&mask;
        let previous=table[slot];table[slot]=pos;
        if previous==usize::MAX||pos-previous>u16::MAX as usize
            ||raw[previous..previous+4]!=raw[pos..pos+4]{pos+=1;continue;}

        let mut match_len=4usize;
        let match_limit=raw.len()-5;
        while match_limit-(pos+match_len)>=8{
            let old=u64::from_le_bytes(raw[previous+match_len..previous+match_len+8].try_into().unwrap());
            let new=u64::from_le_bytes(raw[pos+match_len..pos+match_len+8].try_into().unwrap());
            let different=old^new;
            if different!=0{match_len+=(different.trailing_zeros()/8) as usize;break;}
            match_len+=8;
        }
        while pos+match_len<match_limit&&raw[previous+match_len]==raw[pos+match_len]{match_len+=1;}
        let literals=pos-anchor;
        let match_code=match_len-4;
        out.push(((literals.min(15) as u8)<<4)|match_code.min(15) as u8);
        if literals>=15{lz4_write_length(literals-15,&mut out);}
        out.extend_from_slice(&raw[anchor..pos]);
        out.extend_from_slice(&((pos-previous) as u16).to_le_bytes());
        if match_code>=15{lz4_write_length(match_code-15,&mut out);}
        pos+=match_len;anchor=pos;
    }
    let literals=raw.len()-anchor;
    out.push((literals.min(15) as u8)<<4);
    if literals>=15{lz4_write_length(literals-15,&mut out);}
    out.extend_from_slice(&raw[anchor..]);
    out
}
fn lz4_write_length(mut length:usize,out:&mut Vec<u8>){
    while length>=255{out.push(255);length-=255;}
    out.push(length as u8);
}
fn lz4_read_length(data:&[u8],pos:&mut usize,base:usize)->Result<usize,String>{
    let mut length=base;
    if base==15{
        loop{
            let byte=*data.get(*pos).ok_or("truncated LZ4 length")? as usize;*pos+=1;
            length=length.checked_add(byte).ok_or("LZ4 length overflow")?;
            if byte!=255{break;}
        }
    }
    Ok(length)
}
fn lz4_block_decompress(data:&[u8],expected_len:usize)->Result<Vec<u8>,String>{
    let mut out=Vec::new();
    out.try_reserve_exact(expected_len).map_err(|e|format!("invalid LZ4 output size: {e}"))?;
    let mut pos=0usize;
    while pos<data.len(){
        let token=data[pos];pos+=1;
        let literal_len=lz4_read_length(data,&mut pos,(token>>4) as usize)?;
        let literal_end=pos.checked_add(literal_len).ok_or("LZ4 literal length overflow")?;
        if literal_end>data.len()||literal_len>expected_len.saturating_sub(out.len()){
            return Err("invalid LZ4 literal run".into());
        }
        out.extend_from_slice(&data[pos..literal_end]);pos=literal_end;
        if pos==data.len(){break;}
        if data.len()-pos<2{return Err("truncated LZ4 match offset".into());}
        let offset=u16::from_le_bytes([data[pos],data[pos+1]]) as usize;pos+=2;
        if offset==0||offset>out.len(){return Err("invalid LZ4 match offset".into());}
        let match_base=lz4_read_length(data,&mut pos,(token&15) as usize)?;
        let match_len=match_base.checked_add(4).ok_or("LZ4 match length overflow")?;
        if match_len>expected_len.saturating_sub(out.len()){
            return Err("LZ4 output exceeds declared length".into());
        }
        for _ in 0..match_len{let byte=out[out.len()-offset];out.push(byte);}
    }
    if pos!=data.len()||out.len()!=expected_len{return Err("LZ4 output length mismatch".into());}
    Ok(out)
}
fn lz4_compress(raw:&[u8])->Result<Vec<u8>,String>{
    let length=u64::try_from(raw.len()).map_err(|_|"LZ4 input exceeds 64-bit length")?;
    let block=lz4_block_compress(raw);
    let mut out=Vec::with_capacity(8+block.len());out.extend_from_slice(&length.to_le_bytes());out.extend(block);Ok(out)
}
fn lz4_decompress(payload:&[u8])->Result<Vec<u8>,String>{
    if payload.len()<8{return Err("truncated LZ4 length header".into());}
    let expected=u64::from_le_bytes(payload[..8].try_into().unwrap());
    let expected=usize::try_from(expected).map_err(|_|"LZ4 output length exceeds address space")?;
    lz4_block_decompress(&payload[8..],expected)
}
fn ultra_compress(raw:&[u8])->Result<(u8,Vec<u8>),String>{
    if raw.len()<128{return Ok((0,raw.to_vec()));}
    let sample_len=raw.len().min(16*1024);
    let sample=&raw[..sample_len];
    let lz4_probe=compress_one(9,sample,0)?;
    let zstd_probe=compress_one(5,sample,1)?;
    let(codec,probe)=if zstd_probe.len()<lz4_probe.len(){(5,zstd_probe)}else{(9,lz4_probe)};
    if probe.len()>=sample_len{return Ok((0,raw.to_vec()));}
    if sample_len==raw.len(){return Ok((codec,probe));}
    let packed=compress_one(codec,raw,1)?;
    if packed.len()<raw.len(){Ok((codec,packed))}else{Ok((0,raw.to_vec()))}
}

fn compress_one(codec:u8,raw:&[u8],level:i32)->Result<Vec<u8>,String>{match codec{
    0=>Ok(raw.to_vec()),
    1=>zlib_compress(raw,level.clamp(0,9) as u32),
    2=>{let mut e=BzEncoder::new(Vec::new(),BzCompression::best());e.write_all(raw).map_err(|e|e.to_string())?;e.finish().map_err(|e|e.to_string())},
    3=>{let mut e=XzEncoder::new(Vec::new(),9 | (1u32 << 31));e.write_all(raw).map_err(|e|e.to_string())?;e.finish().map_err(|e|e.to_string())},
    4=>{let mut e=CompressorWriter::new(Vec::new(),4096,11,24);e.write_all(raw).map_err(|e|e.to_string())?;Ok(e.into_inner())},
    5=>zstd::stream::encode_all(Cursor::new(raw),level).map_err(|e|e.to_string()),
    6=>{let br=compress_one(4,raw,0)?;zstd::stream::encode_all(Cursor::new(br),22).map_err(|e|e.to_string())},
    9=>lz4_compress(raw),
    _=>Err(format!("unsupported binary codec {codec}")),
}}
fn zstd_decompress_single<R: Read>(reader: R) -> Result<Vec<u8>, String> {
    let mut decoder = zstd::stream::read::Decoder::new(reader)
        .map_err(|e| format!("invalid Zstandard stream: {e}"))?
        .single_frame();
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| format!("invalid Zstandard stream: {e}"))?;
    let mut trailing = decoder.finish();
    let mut extra = [0u8; 1];
    if trailing.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing bytes after Zstandard frame".into());
    }
    Ok(out)
}
fn zstd_dict_decompress_single(payload: &[u8], dictionary: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = zstd::stream::Decoder::with_dictionary(Cursor::new(payload), dictionary)
        .map_err(|e| format!("cannot initialize Zstandard dictionary decoder: {e}"))?
        .single_frame();
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| format!("invalid Zstandard dictionary stream: {e}"))?;
    let mut trailing = decoder.finish();
    let mut extra = [0u8; 1];
    if trailing.read(&mut extra).map_err(|e| e.to_string())? != 0 {
        return Err("trailing bytes after Zstandard dictionary frame".into());
    }
    Ok(out)
}
fn decompress_payload(codec:u8,payload:&[u8])->Result<Vec<u8>,String>{match codec{
    0=>Ok(payload.to_vec()),1=>zlib_decompress(payload),
    2=>{let mut d=BzDecoder::new(payload);let mut o=Vec::new();d.read_to_end(&mut o).map_err(|e|format!("invalid bzip2 stream: {e}"))?;Ok(o)},
    3=>{let mut d=XzDecoder::new(payload);let mut o=Vec::new();d.read_to_end(&mut o).map_err(|e|format!("invalid LZMA stream: {e}"))?;Ok(o)},
    4=>{let mut d=Decompressor::new(Cursor::new(payload),4096);let mut o=Vec::new();d.read_to_end(&mut o).map_err(|e|format!("invalid Brotli stream: {e}"))?;Ok(o)},
    5=>zstd_decompress_single(Cursor::new(payload)),
    6=>{let z=zstd_decompress_single(Cursor::new(payload))?;decompress_payload(4,&z)},
    9=>lz4_decompress(payload),
    _=>Err(format!("unknown binary codec: {codec}")),
}}
fn zstd_dict_compress(raw:&[u8],dictionary:&[u8],level:i32)->Result<Vec<u8>,String>{
    let mut encoder=zstd::stream::Encoder::with_dictionary(Vec::new(),level,dictionary).map_err(|e|format!("cannot initialize Zstandard dictionary encoder: {e}"))?;
    encoder.write_all(raw).map_err(|e|e.to_string())?;
    encoder.finish().map_err(|e|e.to_string())
}
fn zstd_dict_decompress(payload:&[u8],dictionary:&[u8])->Result<Vec<u8>,String>{
    zstd_dict_decompress_single(payload,dictionary)
}

fn text_compression_candidates(raw:&[u8])->Result<Vec<(u8,Vec<u8>)>,String>{
    // Text wrappers only define codecs 1–4. The shared best-profile binary
    // tournament also probes Zstandard codecs 5–6, but those payloads are
    // discarded by encode_with_profile; avoid doing that work here.
    let mut out=vec![(0,raw.to_vec())];
    for codec in 1..=4 {if let Ok(packed)=compress_one(codec,raw,9){out.push((codec,packed));}}
    Ok(out)
}
fn compression_candidates(raw:&[u8],profile:&str)->Result<Vec<(u8,Vec<u8>)>,String>{
    validate_profile(profile)?;
    let mut out=vec![(0,raw.to_vec())];
    // v29 skips compression for short fast/adaptive payloads, but `best`
    // deliberately runs the full codec tournament even for small inputs.
    if profile!="best" && raw.len()<128{return Ok(out);}
    if profile=="ultra"{
        let(codec,packed)=ultra_compress(raw)?;
        if codec!=0{out.push((codec,packed));}
    }
    else if profile=="fast"{
        if let Ok(z1)=compress_one(5,raw,1){out.push((5,z1));if let Ok(z3)=compress_one(5,raw,3){out.push((5,z3));}}
        out.push((1,compress_one(1,raw,1)?));
    }
    else if profile=="adaptive"{
        // Keep the codec associated with the first successful backend pass.
        // Re-probing Zstandard after a failed compression attempt can select
        // the wrong codec byte if the failure was input/stream-specific.
        let (codec,first)=match compress_one(5,raw,1){Ok(bytes)=>(5,bytes),Err(_)=>(1,compress_one(1,raw,1)?)};
        let mut best=first;
        if codec==5 && raw.len()>=262144 && best.len()*20<=raw.len(){
            let stronger=compress_one(5,raw,5)?;
            if stronger.len()*98<=best.len()*100{best=stronger;}
        }
        if best.len()<raw.len(){out.push((codec,best));}
    }
    else{
        // Codec 6 wraps a level-11 Brotli stream in level-22 Zstandard. The
        // extra pass is expensive, while on representative JSON it is larger
        // than the Brotli payload alone. Keep the best-profile tournament to
        // the five standalone codecs to favor throughput; decoders still
        // accept existing codec-6 streams.
        let results:Vec<(u8,Result<Vec<u8>,String>)>=if raw.len()>=64*1024 {
            // Best mode's codec probes are independent. Run them concurrently
            // for large payloads, keeping the result vector in codec order so
            // equal-size candidates retain the same stable tie-break.
            thread::scope(|scope|{
                let handles:Vec<_>=(1u8..=5).map(|codec|scope.spawn(move ||{
                    (codec,compress_one(codec,raw,if codec==5{22}else{9}))
                })).collect();
                handles.into_iter().map(|handle|handle.join().unwrap_or_else(|_|{
                    (0,Err("compression worker panicked".into()))
                })).collect()
            })
        }else{
            (1u8..=5).map(|codec|(codec,compress_one(codec,raw,if codec==5{22}else{9}))).collect()
        };
        for (codec,result) in results {if let Ok(packed)=result{out.push((codec,packed));}}
    }
    Ok(out)
}
fn best_compressed(raw:&[u8],profile:&str)->Result<(u8,Vec<u8>),String>{let mut c=compression_candidates(raw,profile)?;c.sort_by_key(|(_,p)|p.len());Ok(c.remove(0))}

fn dense_rows(value:&Value)->bool{
    let a=match value.as_array(){Some(x) if x.len()>=64=>x,_=>return false};let mut keys=HashSet::new();let mut n=0usize;
    for row in a{let m=match row.as_object(){Some(x)=>x,None=>return false};n+=m.len();for k in m.keys(){keys.insert(k);}}
    !keys.is_empty()&&n*2>=a.len()*keys.len()
}
pub fn encode_bytes(value:&Value,profile:&str)->Result<Vec<u8>,String>{
    validate_profile(profile)?;
    if profile=="ultra"{
        // The ultra path avoids TERSE table planning and the multi-codec
        // tournament: serialize once, probe 16 KiB, then make one full pass
        // with the better low-latency backend (LZ4 or Zstandard level 1).
        let raw=compact_json(value)?;
        let(codec,payload)=ultra_compress(&raw)?;
        let mut out=BINARY_V3.to_vec();out.push(codec);out.extend(payload);return Ok(out);
    }
    if profile!="best" && !dense_rows(value){
        let raw=compact_json(value)?;
        let (codec,packed)=if profile=="fast"{
            // Preserve the codec associated with the successful backend. Do
            // not probe Zstandard a second time after a fallback: that could
            // label a zlib payload as a Zstandard frame.
            let (candidate_codec,candidate)=match compress_one(5,&raw,1){
                Ok(p)=>(5,p), Err(_)=>(1,compress_one(1,&raw,1)?),
            };
            if candidate.len()<raw.len(){(candidate_codec,candidate)}else{(0,raw.clone())}
        }else{let (c,p)=best_compressed(&raw,"adaptive")?;(c,p)};
        let mut out=BINARY_V3.to_vec();out.push(codec);out.extend_from_slice(&packed);return Ok(out);
    }
    if profile!="best" && dense_rows(value){
        // v29's fast/adaptive dense-row path compares only TERSE columnar
        // payloads (TRB2 mode 0, plus the compact TRB1 envelope where legal).
        // Native-tree mode is reserved for the exhaustive `best` search.
        let mut encoder=Encoder::new(profile);
        encoder.val(value)?;
        let text=encoder.out.into_bytes();
        let mut candidates=Vec::<(Vec<u8>,usize)>::new();
        for (codec,packed) in compression_candidates(&text,profile)? {
            let mut v2=BINARY_V2.to_vec();v2.push(0);v2.push(codec);v2.extend_from_slice(&packed);
            candidates.push((v2.clone(),v2.len()));
            if codec<=4 {
                let mut v1=BINARY_V1.to_vec();v1.push(codec);v1.extend_from_slice(&packed);
                candidates.push((v1.clone(),v1.len()));
            }
        }
        candidates.sort_by_key(|candidate|candidate.1);
        return Ok(candidates.remove(0).0);
    }
    let mut e=Encoder::new(profile);e.val(value)?;let text=e.out.into_bytes();let native=native_encode(value)?;
    let mut candidates=Vec::<(Vec<u8>,usize)>::new();
    for (mode,raw) in [(0u8,text),(1u8,native)] {for (codec,packed) in compression_candidates(&raw,profile)?{
        let mut b=BINARY_V2.to_vec();b.push(mode);b.push(codec);b.extend_from_slice(&packed);candidates.push((b.clone(),b.len()));
        if mode==0&&codec<=4{let mut v=BINARY_V1.to_vec();v.push(codec);v.extend_from_slice(&packed);candidates.push((v.clone(),v.len()));}
    }}
    candidates.sort_by_key(|x|x.1);Ok(candidates.remove(0).0)
}
pub fn decode_bytes(data:&[u8])->Result<Value,String>{
    if data.starts_with(BINARY_V3){if data.len()<5{return Err("truncated TERSE binary v3 stream".into());}let raw=decompress_payload(data[4],&data[5..])?;return serde_json::from_slice(&raw).map_err(|e|format!("invalid TERSE binary v3 JSON payload: {e}"));}
    if data.starts_with(BINARY_V1){if data.len()<5{return Err("truncated TERSE binary v1 stream".into());}let raw=decompress_payload(data[4],&data[5..])?;let text=String::from_utf8(raw).map_err(|e|e.to_string())?;return decode(&text);}
    if data.starts_with(BINARY_V2){if data.len()<6{return Err("truncated TERSE binary v2 stream".into());}let mode=data[4];let raw=decompress_payload(data[5],&data[6..])?;return match mode{0=>decode(&String::from_utf8(raw).map_err(|e|e.to_string())?),1=>native_decode(&raw),_=>Err(format!("unknown binary representation mode: {mode}"))};}
    Err("not a TERSE binary stream".into())
}

// Schema-trained tree codec used by TRC4/TRC5 and TRM4.
fn collect_shapes(v:&Value,counts:&mut Vec<(Vec<String>,usize)>,index:&mut HashMap<Vec<String>,usize>){
    match v{Value::Object(m)=>{let keys:Vec<String>=m.keys().cloned().collect();if let Some(i)=index.get(&keys){counts[*i].1+=1;}else{let i=counts.len();counts.push((keys.clone(),1));index.insert(keys,i);}for x in m.values(){collect_shapes(x,counts,index);}},Value::Array(a)=>for x in a{collect_shapes(x,counts,index);},_=>{}}
}
fn train_schemas(docs:&[Value],dict_ids:&HashMap<String,usize>)->Vec<Vec<String>>{
    let mut counts=Vec::new();let mut idx=HashMap::new();for d in docs{collect_shapes(d,&mut counts,&mut idx);}
    let mut ranked=Vec::new();for (keys,count) in counts{if count<2||keys.len()<2{continue;}let mut keycost=0usize;let mut tablecost=uvarint_len(keys.len() as u128);for k in &keys{if let Some(id)=dict_ids.get(k){keycost+=1+uvarint_len(*id as u128);}else{keycost+=1+uvarint_len(k.len() as u128)+k.len();}tablecost+=uvarint_len(k.len() as u128)+k.len();}let saving=1+uvarint_len(keys.len() as u128)+keycost-2;let score=count.saturating_mul(saving).saturating_sub(tablecost);if score>0{ranked.push((score,count,keys.len(),keys));}}
    // Python v29 sorts the complete tuple (score, count, width, keys)
    // in reverse order. The ordered key vector is a real final tie-breaker;
    // insertion order is not used once the first three fields tie.
    ranked.sort_by(|a,b|b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)).then(b.3.cmp(&a.3)));ranked.into_iter().take(384).map(|x|x.3).collect()
}
fn encode_schema_table(schemas:&[Vec<String>],out:&mut Vec<u8>){put_uvarint(schemas.len() as u128,out);for keys in schemas{put_uvarint(keys.len() as u128,out);for k in keys{write_blob(k.as_bytes(),out);}}}
fn decode_schema_table(data:&[u8],pos:&mut usize)->Result<Vec<Vec<String>>,String>{
    let n=usize::try_from(get_uvarint(data,pos)?).map_err(|_|"schema count too large")?;if n>data.len(){return Err("impossible structural schema count".into());}let mut schemas=Vec::new();let mut all=HashSet::new();
    for _ in 0..n{let m=usize::try_from(get_uvarint(data,pos)?).map_err(|_|"schema width too large")?;if m>data.len().saturating_sub(*pos){return Err("impossible schema key count".into());}let mut keys=Vec::new();let mut seen=HashSet::new();for _ in 0..m{let k=String::from_utf8(read_blob(data,pos)?.to_vec()).map_err(|e|e.to_string())?;if !seen.insert(k.clone()){return Err("duplicate schema key".into());}keys.push(k);}if !all.insert(keys.clone()){return Err("duplicate structural schema".into());}schemas.push(keys);}Ok(schemas)
}
fn is_subsequence(needle:&[String],haystack:&[String])->bool{let mut j=0;for x in haystack{if j<needle.len()&&needle[j]==*x{j+=1;}}j==needle.len()}
fn schema_first_index(schemas:&[Vec<String>])->HashMap<String,Vec<usize>>{
    let mut first=HashMap::<String,Vec<usize>>::new();
    for (sid,keys) in schemas.iter().enumerate(){if let Some(key)=keys.first(){first.entry(key.clone()).or_default().push(sid);}}
    first
}
fn encode_tree_schema_indexed(v:&Value,ids:&HashMap<String,usize>,schemas:&[Vec<String>],first:&HashMap<String,Vec<usize>>,out:&mut Vec<u8>)->Result<(),String>{
    fn put(v:&Value,ids:&HashMap<String,usize>,schemas:&[Vec<String>],first:&HashMap<String,Vec<usize>>,out:&mut Vec<u8>)->Result<(),String>{match v{
        Value::Null=>out.push(0),Value::Bool(false)=>out.push(1),Value::Bool(true)=>out.push(2),
        Value::Number(n) if is_integer_number(n)=>{out.push(3);put_big_uvarint(big_zigzag(&big_integer_value(v)?),out);},
        Value::Number(n)=>{let f=n.as_f64().ok_or("invalid float")?;if !f.is_finite(){return Err("non-finite JSON float".into());}out.push(4);out.extend_from_slice(&f.to_bits().to_be_bytes());},
        Value::String(s)=>if let Some(id)=ids.get(s){out.push(5);put_uvarint(*id as u128,out);}else{out.push(8);write_blob(s.as_bytes(),out);},
        Value::Array(a)=>{out.push(6);put_uvarint(a.len() as u128,out);for x in a{put(x,ids,schemas,first,out)?;}},
        Value::Object(m)=>{let keys:Vec<String>=m.keys().cloned().collect();let mut generic=1+uvarint_len(keys.len() as u128);for k in &keys{generic+=if let Some(i)=ids.get(k){1+uvarint_len(*i as u128)}else{1+uvarint_len(k.len() as u128)+k.len()};}
            let mut choice:Option<(usize,usize,bool)>=None;if let Some(firstkey)=keys.first(){if let Some(cands)=first.get(firstkey){for sid in cands{let sch=&schemas[*sid];if sch.len()<keys.len()||!is_subsequence(&keys,sch){continue;}let exact=keys==*sch;let cost=1+uvarint_len(*sid as u128)+if exact{0}else{(sch.len()+7)/8};if cost<generic&&choice.map(|x|cost<x.0).unwrap_or(true){choice=Some((cost,*sid,exact));}}}}
            if let Some((_cost,sid,exact))=choice{let sch=&schemas[sid];if exact{out.push(12);put_uvarint(sid as u128,out);for k in sch{put(&m[k],ids,schemas,first,out)?;}}else{out.push(13);put_uvarint(sid as u128,out);let mut bm=vec![0u8;(sch.len()+7)/8];for (i,k) in sch.iter().enumerate(){if m.contains_key(k){bm[i>>3]|=1<<(i&7);}}out.extend_from_slice(&bm);for k in sch{if let Some(x)=m.get(k){put(x,ids,schemas,first,out)?;}}}}
            else{out.push(7);put_uvarint(keys.len() as u128,out);for k in &keys{put(&Value::String(k.clone()),ids,schemas,first,out)?;put(&m[k],ids,schemas,first,out)?;}}
        }
    }Ok(())}
    put(v,ids,schemas,first,out)
}
fn encode_tree_schema(v:&Value,ids:&HashMap<String,usize>,schemas:&[Vec<String>],out:&mut Vec<u8>)->Result<(),String>{
    let first=schema_first_index(schemas);
    encode_tree_schema_indexed(v,ids,schemas,&first,out)
}
fn decode_tree_schema(data:&[u8],dict:&[String],schemas:&[Vec<String>])->Result<Value,String>{
    fn get(data:&[u8],p:&mut usize,dict:&[String],schemas:&[Vec<String>],depth:usize)->Result<Value,String>{if depth>1000{return Err("structural schema nesting too deep".into());}if *p>=data.len(){return Err("truncated structural schema document".into());}let tag=data[*p];*p+=1;match tag{
        0=>Ok(Value::Null),1=>Ok(Value::Bool(false)),2=>Ok(Value::Bool(true)),3=>Ok(Value::Number(big_number(&big_unzigzag(get_big_uvarint(data,p)?) )?)),
        4=>{if data.len()-*p<8{return Err("truncated schema float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;let f=f64::from_bits(u64::from_be_bytes(b));if !f.is_finite(){return Err("nonfinite schema float".into());}Ok(Value::Number(Number::from_f64(f).ok_or("invalid float")?))},
        5=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"dictionary index too large")?;Ok(Value::String(dict.get(i).ok_or("invalid dictionary reference")?.clone()))},
        8=>Ok(Value::String(String::from_utf8(read_blob(data,p)?.to_vec()).map_err(|e|e.to_string())?)),
        6=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"array count too large")?;if n>data.len().saturating_sub(*p){return Err("impossible schema array count".into());}let mut a=Vec::new();for _ in 0..n{a.push(get(data,p,dict,schemas,depth+1)?);}Ok(Value::Array(a))},
        7=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"object count too large")?;if n>(data.len().saturating_sub(*p))/2{return Err("impossible schema object count".into());}let mut m=Map::new();for _ in 0..n{let k=get(data,p,dict,schemas,depth+1)?;let key=k.as_str().ok_or("schema object key is not a string")?.to_string();if m.contains_key(&key){return Err("invalid or duplicate structural object key".into());}let v=get(data,p,dict,schemas,depth+1)?;m.insert(key,v);}Ok(Value::Object(m))},
        12|13=>{let sid=usize::try_from(get_uvarint(data,p)?).map_err(|_|"schema id too large")?;let sch=schemas.get(sid).ok_or("invalid structural schema reference")?;let indices:Vec<usize>=if tag==12{(0..sch.len()).collect()}else{let size=(sch.len()+7)/8;if size>data.len().saturating_sub(*p){return Err("truncated schema presence bitmap".into());}let bm=&data[*p..*p+size];*p+=size;if sch.len()%8>0&&size>0&&bm[size-1]&!((1u8<<(sch.len()%8))-1)!=0{return Err("invalid schema presence bitmap".into());}(0..sch.len()).filter(|i|bm[i>>3]&(1<<(i&7))!=0).collect()};let mut m=Map::new();for i in indices{let v=get(data,p,dict,schemas,depth+1)?;m.insert(sch[i].clone(),v);}Ok(Value::Object(m))},
        _=>Err(format!("unknown structural schema tag {tag}")),
    }}
    let mut p=0;let v=get(data,&mut p,dict,schemas,0)?;if p!=data.len(){return Err("trailing bytes after structural schema document".into());}Ok(v)
}
fn encode_schema_corpus(docs:&[Value],profile:&str)->Result<Vec<u8>,String>{let dict=train_string_dictionary(docs);let ids=string_ids(&dict);let schemas=train_schemas(docs,&ids);let first=schema_first_index(&schemas);let mut raw=encode_dictionary(&dict);encode_schema_table(&schemas,&mut raw);put_uvarint(docs.len() as u128,&mut raw);for d in docs{let mut item=Vec::new();encode_tree_schema_indexed(d,&ids,&schemas,&first,&mut item)?;write_blob(&item,&mut raw);}let (codec,packed)=best_compressed(&raw,profile)?;let mut out=CORPUS_V4.to_vec();out.push(codec);out.extend(packed);Ok(out)}
fn decode_schema_corpus(raw:&[u8])->Result<Vec<Value>,String>{let mut p=0;let dict=decode_dictionary(raw,&mut p)?;let schemas=decode_schema_table(raw,&mut p)?;let count=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"schema corpus count too large")?;if count>raw.len().saturating_sub(p){return Err("impossible schema corpus document count".into());}let mut docs=Vec::with_capacity(count);for _ in 0..count{let b=read_blob(raw,&mut p)?;docs.push(decode_tree_schema(b,&dict,&schemas)?);}if p!=raw.len(){return Err("trailing bytes after schema corpus".into());}Ok(docs)}

fn big_uvarint_len(n:&BigUint)->usize{
    if n.is_zero(){return 1;}
    ((n.bits()+6)/7) as usize
}
fn train_scalar_tables(docs:&[Value])->(Vec<BigInt>,Vec<u64>){
    let mut ints=HashMap::<BigInt,usize>::new();
    let mut floats=HashMap::<u64,usize>::new();
    fn walk(v:&Value,ints:&mut HashMap<BigInt,usize>,floats:&mut HashMap<u64,usize>){
        match v{
            Value::Number(n) if is_integer_number(n)=>{
                if let Ok(x)=big_integer_value(v){*ints.entry(x).or_default()+=1;}
            },
            Value::Number(n)=>if let Some(x)=n.as_f64(){if x.is_finite(){*floats.entry(x.to_bits()).or_default()+=1;}},
            Value::Array(a)=>for x in a{walk(x,ints,floats);},
            Value::Object(m)=>for x in m.values(){walk(x,ints,floats);},
            _=>{}
        }
    }
    for d in docs{walk(d,&mut ints,&mut floats);}
    let mut is:Vec<(i128,BigInt)>=ints.into_iter().filter_map(|(v,c)|{
        if c<3{return None;}
        let z=big_zigzag(&v);let entry=big_uvarint_len(&z) as i128;
        let inline=1+entry;
        // Source v29 estimates a scalar-table reference as tag + one-byte id.
        let saving=(c as i128)*(inline as i128-2)-entry;
        (saving>0).then_some((saving,v))
    }).collect();
    is.sort_by(|a,b|b.0.cmp(&a.0).then_with(||b.1.cmp(&a.1)));
    let mut fs:Vec<(i128,u64)>=floats.into_iter().filter_map(|(bits,c)|{
        let saving=(c as i128)*7-8;
        (c>=3&&saving>0).then_some((saving,bits))
    }).collect();
    fs.sort_by(|a,b|b.0.cmp(&a.0).then_with(||b.1.cmp(&a.1)));
    (is.into_iter().take(4096).map(|x|x.1).collect(),fs.into_iter().take(4096).map(|x|x.1).collect())
}
fn encode_tree_scalar(v:&Value,ids:&HashMap<String,usize>,schemas:&[Vec<String>],ints:&HashMap<BigInt,usize>,floats:&HashMap<u64,usize>,out:&mut Vec<u8>)->Result<(),String>{
    fn put(v:&Value,ids:&HashMap<String,usize>,schemas:&[Vec<String>],ints:&HashMap<BigInt,usize>,floats:&HashMap<u64,usize>,out:&mut Vec<u8>)->Result<(),String>{match v{
        Value::Number(n) if is_integer_number(n)=>{let x=big_integer_value(v)?;if let Some(i)=ints.get(&x){out.push(9);put_uvarint(*i as u128,out);}else{out.push(3);put_big_uvarint(big_zigzag(&x),out);}},
        Value::Number(n)=>{let f=n.as_f64().ok_or("invalid float")?;let bits=f.to_bits();if let Some(i)=floats.get(&bits){out.push(10);put_uvarint(*i as u128,out);}else{out.push(4);out.extend_from_slice(&bits.to_be_bytes());}},
        Value::Null=>out.push(0),Value::Bool(false)=>out.push(1),Value::Bool(true)=>out.push(2),
        Value::String(s)=>if let Some(i)=ids.get(s){out.push(5);put_uvarint(*i as u128,out);}else{out.push(8);write_blob(s.as_bytes(),out);},
        Value::Array(a)=>{out.push(6);put_uvarint(a.len() as u128,out);for x in a{put(x,ids,schemas,ints,floats,out)?;}},
        Value::Object(m)=>{
            let keys:Vec<String>=m.keys().cloned().collect();
            let mut generic=1+uvarint_len(keys.len() as u128);
            for key in &keys { generic+=if let Some(id)=ids.get(key){1+uvarint_len(*id as u128)}else{1+uvarint_len(key.len() as u128)+key.len()}; }
            let mut best:Option<(usize,usize,bool)>=None;
            if let Some(first)=keys.first(){
                for (sid,schema) in schemas.iter().enumerate(){
                    if schema.first()!=Some(first)||schema.len()<keys.len()||!is_subsequence(&keys,schema){continue;}
                    let exact=keys==*schema;
                    let cost=1+uvarint_len(sid as u128)+if exact{0}else{(schema.len()+7)/8};
                    if cost<generic&&best.map(|x|cost<x.0).unwrap_or(true){best=Some((cost,sid,exact));}
                }
            }
            if let Some((_cost,sid,exact))=best {
                let schema=&schemas[sid];
                if exact {out.push(12);put_uvarint(sid as u128,out);for key in schema{put(&m[key],ids,schemas,ints,floats,out)?;}}
                else {out.push(13);put_uvarint(sid as u128,out);let mut bitmap=vec![0u8;(schema.len()+7)/8];for (i,key) in schema.iter().enumerate(){if m.contains_key(key){bitmap[i>>3]|=1<<(i&7);}}out.extend_from_slice(&bitmap);for key in schema{if let Some(value)=m.get(key){put(value,ids,schemas,ints,floats,out)?;}}}
            } else {out.push(7);put_uvarint(keys.len() as u128,out);for k in keys{put(&Value::String(k.clone()),ids,schemas,ints,floats,out)?;put(&m[&k],ids,schemas,ints,floats,out)?;}}
        },
    }Ok(())}
    put(v,ids,schemas,ints,floats,out)
}
fn decode_tree_scalar(data:&[u8],dict:&[String],schemas:&[Vec<String>],ints:&[BigInt],floats:&[u64])->Result<Value,String>{
    fn get(data:&[u8],p:&mut usize,dict:&[String],schemas:&[Vec<String>],ints:&[BigInt],floats:&[u64],depth:usize)->Result<Value,String>{if depth>1000{return Err("scalar-schema nesting too deep".into());}if *p>=data.len(){return Err("truncated scalar-schema value".into());}let tag=data[*p];*p+=1;match tag{
        0=>Ok(Value::Null),1=>Ok(Value::Bool(false)),2=>Ok(Value::Bool(true)),3=>Ok(Value::Number(big_number(&big_unzigzag(get_big_uvarint(data,p)?) )?)),
        4=>{if data.len()-*p<8{return Err("truncated scalar float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;let f=f64::from_bits(u64::from_be_bytes(b));Ok(Value::Number(Number::from_f64(f).ok_or("invalid scalar float")?))},
        5=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"dictionary reference too large")?;Ok(Value::String(dict.get(i).ok_or("invalid scalar string reference")?.clone()))},
        8=>Ok(Value::String(String::from_utf8(read_blob(data,p)?.to_vec()).map_err(|e|e.to_string())?)),
        9=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"integer scalar id too large")?;Ok(Value::Number(big_number(ints.get(i).ok_or("invalid integer scalar reference")?)?))},
        10=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"float scalar id too large")?;let f=f64::from_bits(*floats.get(i).ok_or("invalid float scalar reference")?);Ok(Value::Number(Number::from_f64(f).ok_or("invalid scalar float")?))},
        6=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"array count too large")?;if n>data.len().saturating_sub(*p){return Err("impossible scalar array length".into());}let mut a=Vec::new();for _ in 0..n{a.push(get(data,p,dict,schemas,ints,floats,depth+1)?);}Ok(Value::Array(a))},
        7=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"object count too large")?;if n>(data.len().saturating_sub(*p))/2{return Err("impossible scalar object length".into());}let mut m=Map::new();for _ in 0..n{let k=get(data,p,dict,schemas,ints,floats,depth+1)?;let key=k.as_str().ok_or("scalar object key must be string")?.to_string();if m.contains_key(&key){return Err("invalid scalar object key".into());}let v=get(data,p,dict,schemas,ints,floats,depth+1)?;m.insert(key,v);}Ok(Value::Object(m))},
        12|13=>{
            let sid=usize::try_from(get_uvarint(data,p)?).map_err(|_|"schema id too large")?;
            let sch=schemas.get(sid).ok_or("invalid scalar schema id")?;
            let indices:Vec<usize>=if tag==12{(0..sch.len()).collect()}else{
                let size=(sch.len()+7)/8;
                if size>data.len().saturating_sub(*p){return Err("truncated scalar schema bitmap".into());}
                let bitmap=&data[*p..*p+size];*p+=size;
                if sch.len()%8!=0&&size>0&&bitmap[size-1]&!((1u8<<(sch.len()%8))-1)!=0{return Err("invalid scalar schema bitmap".into());}
                (0..sch.len()).filter(|i|bitmap[i>>3]&(1<<(i&7))!=0).collect()
            };
            let mut m=Map::new();for i in indices{m.insert(sch[i].clone(),get(data,p,dict,schemas,ints,floats,depth+1)?);}Ok(Value::Object(m))
        },
        _=>Err(format!("unknown scalar-schema tag {tag}")),
    }}let mut p=0;let v=get(data,&mut p,dict,schemas,ints,floats,0)?;if p!=data.len(){return Err("trailing scalar-schema bytes".into());}Ok(v)
}
fn encode_scalar_corpus(docs:&[Value],profile:&str)->Result<Vec<u8>,String>{let dict=train_string_dictionary(docs);let ids=string_ids(&dict);let schemas=train_schemas(docs,&ids);let (ints,floats)=train_scalar_tables(docs);let ii:HashMap<BigInt,usize>=ints.iter().cloned().enumerate().map(|(i,x)|(x,i)).collect();let fi:HashMap<u64,usize>=floats.iter().enumerate().map(|(i,x)|(*x,i)).collect();let mut raw=encode_dictionary(&dict);encode_schema_table(&schemas,&mut raw);put_uvarint(ints.len() as u128,&mut raw);for x in &ints{put_big_uvarint(big_zigzag(x),&mut raw);}put_uvarint(floats.len() as u128,&mut raw);for x in &floats{raw.extend_from_slice(&x.to_be_bytes());}put_uvarint(docs.len() as u128,&mut raw);for d in docs{let mut item=Vec::new();encode_tree_scalar(d,&ids,&schemas,&ii,&fi,&mut item)?;write_blob(&item,&mut raw);}let(c,p)=best_compressed(&raw,profile)?;let mut out=CORPUS_V5.to_vec();out.push(c);out.extend(p);Ok(out)}
fn decode_scalar_corpus(raw:&[u8])->Result<Vec<Value>,String>{let mut p=0;let dict=decode_dictionary(raw,&mut p)?;let schemas=decode_schema_table(raw,&mut p)?;let ni=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"integer scalar table too large")?;if ni>raw.len().saturating_sub(p){return Err("impossible integer scalar table".into());}let mut ints=Vec::new();for _ in 0..ni{ints.push(big_unzigzag(get_big_uvarint(raw,&mut p)?));}let nf=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"float scalar table too large")?;if nf>(raw.len().saturating_sub(p))/8{return Err("truncated float scalar table".into());}let mut floats=Vec::new();for _ in 0..nf{let mut b=[0;8];b.copy_from_slice(&raw[p..p+8]);p+=8;floats.push(u64::from_be_bytes(b));}let n=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"scalar corpus count too large")?;let mut docs=Vec::new();for _ in 0..n{let b=read_blob(raw,&mut p)?;docs.push(decode_tree_scalar(b,&dict,&schemas,&ints,&floats)?);}if p!=raw.len(){return Err("trailing scalar corpus bytes".into());}Ok(docs)}

#[derive(Clone,Debug,Hash,PartialEq,Eq)]
enum PathPart{Field(String),Index(usize)}
type PredictorPath=Vec<PathPart>;
#[derive(Clone)]
enum PredictorValue{Integer(BigInt),Float(u64)}
fn push_path(path:&PredictorPath,part:PathPart)->PredictorPath{let mut p=path.clone();p.push(part);p}
fn encode_predicted_tree(v:&Value,ids:&HashMap<String,usize>,previous:&mut HashMap<PredictorPath,PredictorValue>,path:&PredictorPath,out:&mut Vec<u8>)->Result<(),String>{match v{
    Value::Null=>out.push(0),Value::Bool(false)=>out.push(1),Value::Bool(true)=>out.push(2),
    Value::Number(n) if is_integer_number(n)=>{let x=big_integer_value(v)?;if let Some(PredictorValue::Integer(old))=previous.get(path){let delta=&x-old;out.push(9);out.push(1);put_big_uvarint(big_zigzag(&delta),out);}else{out.push(9);out.push(0);put_big_uvarint(big_zigzag(&x),out);}previous.insert(path.clone(),PredictorValue::Integer(x));},
    Value::Number(n)=>{let f=n.as_f64().ok_or("invalid predicted float")?;if !f.is_finite(){return Err("non-finite predicted float".into());}let bits=f.to_bits();if let Some(PredictorValue::Float(old))=previous.get(path){out.push(10);out.push(1);put_uvarint((bits^*old) as u128,out);}else{out.push(10);out.push(0);out.extend_from_slice(&bits.to_be_bytes());}previous.insert(path.clone(),PredictorValue::Float(bits));},
    Value::String(s)=>if let Some(i)=ids.get(s){out.push(5);put_uvarint(*i as u128,out);}else{out.push(8);write_blob(s.as_bytes(),out);},
    Value::Array(a)=>{out.push(6);put_uvarint(a.len() as u128,out);for(i,x)in a.iter().enumerate(){encode_predicted_tree(x,ids,previous,&push_path(path,PathPart::Index(i)),out)?;}},
    Value::Object(m)=>{out.push(7);put_uvarint(m.len() as u128,out);for(k,x)in m{encode_predicted_tree(&Value::String(k.clone()),ids,previous,&push_path(path,PathPart::Field("<key>".into())),out)?;encode_predicted_tree(x,ids,previous,&push_path(path,PathPart::Field(k.clone())),out)?;}},
}Ok(())}
fn decode_predicted_tree(data:&[u8],dict:&[String],previous:&mut HashMap<PredictorPath,PredictorValue>)->Result<Value,String>{
    fn get(data:&[u8],p:&mut usize,dict:&[String],previous:&mut HashMap<PredictorPath,PredictorValue>,path:&PredictorPath,depth:usize)->Result<Value,String>{
        if depth>1000{return Err("predicted corpus nesting is too deep".into());}if *p>=data.len(){return Err("truncated predicted corpus document".into());}let tag=data[*p];*p+=1;
        match tag{
            0=>Ok(Value::Null),1=>Ok(Value::Bool(false)),2=>Ok(Value::Bool(true)),
            3=>Ok(Value::Number(big_number(&big_unzigzag(get_big_uvarint(data,p)?) )?)),
            9=>{if *p>=data.len(){return Err("truncated predicted integer mode".into());}let mode=data[*p];*p+=1;let d=big_unzigzag(get_big_uvarint(data,p)?);let x=if mode==0{d}else if mode==1{match previous.get(path){Some(PredictorValue::Integer(old))=>old+&d,_=>return Err("integer delta has no matching predictor".into())}}else{return Err("unknown predicted integer mode".into())};previous.insert(path.clone(),PredictorValue::Integer(x.clone()));Ok(Value::Number(big_number(&x)?))},
            4=>{if data.len().saturating_sub(*p)<8{return Err("truncated predicted float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;let f=f64::from_bits(u64::from_be_bytes(b));if !f.is_finite(){return Err("nonfinite predicted float".into());}previous.insert(path.clone(),PredictorValue::Float(f.to_bits()));Ok(Value::Number(Number::from_f64(f).ok_or("invalid float")?))},
            10=>{if *p>=data.len(){return Err("truncated predicted float mode".into());}let mode=data[*p];*p+=1;let bits=if mode==0{if data.len().saturating_sub(*p)<8{return Err("truncated absolute predicted float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;u64::from_be_bytes(b)}else if mode==1{let old=match previous.get(path){Some(PredictorValue::Float(x))=>*x,_=>return Err("float XOR has no matching predictor".into())};old^(u64::try_from(get_uvarint(data,p)?).map_err(|_|"float XOR overflow")?)}else{return Err("unknown predicted float mode".into())};let f=f64::from_bits(bits);if !f.is_finite(){return Err("nonfinite predicted float".into());}previous.insert(path.clone(),PredictorValue::Float(bits));Ok(Value::Number(Number::from_f64(f).ok_or("invalid float")?))},
            5=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"dictionary id too large")?;Ok(Value::String(dict.get(i).ok_or("invalid corpus dictionary reference")?.clone()))},
            8=>Ok(Value::String(String::from_utf8(read_blob(data,p)?.to_vec()).map_err(|e|e.to_string())?)),
            6=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"array count too large")?;if n>data.len().saturating_sub(*p){return Err("impossible predicted array length".into());}let mut a=Vec::new();for i in 0..n{a.push(get(data,p,dict,previous,&push_path(path,PathPart::Index(i)),depth+1)?);}Ok(Value::Array(a))},
            7=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"object count too large")?;if n>(data.len().saturating_sub(*p))/2{return Err("impossible predicted object length".into());}let mut m=Map::new();for _ in 0..n{let k=get(data,p,dict,previous,&push_path(path,PathPart::Field("<key>".into())),depth+1)?;let key=k.as_str().ok_or("predicted object key is not a string")?.to_string();if m.contains_key(&key){return Err("duplicate predicted object key".into());}let x=get(data,p,dict,previous,&push_path(path,PathPart::Field(key.clone())),depth+1)?;m.insert(key,x);}Ok(Value::Object(m))},
            _=>Err(format!("unknown predicted corpus tag {tag}")),
        }
    }
    let mut p=0;let v=get(data,&mut p,dict,previous,&Vec::new(),0)?;if p!=data.len(){return Err("trailing bytes after predicted document".into());}Ok(v)
}
fn encode_predicted_corpus(docs:&[Value],dict:&[String])->Result<Vec<u8>,String>{let ids=string_ids(dict);let mut raw=encode_dictionary(dict);put_uvarint(docs.len() as u128,&mut raw);let mut prev=HashMap::new();for d in docs{let mut item=Vec::new();encode_predicted_tree(d,&ids,&mut prev,&Vec::new(),&mut item)?;write_blob(&item,&mut raw);}Ok(raw)}
fn decode_predicted_corpus(raw:&[u8])->Result<Vec<Value>,String>{let mut p=0;let dict=decode_dictionary(raw,&mut p)?;let n=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"predicted document count too large")?;if n>raw.len().saturating_sub(p){return Err("impossible predicted document count".into());}let mut prev=HashMap::new();let mut docs=Vec::new();for _ in 0..n{docs.push(decode_predicted_tree(read_blob(raw,&mut p)?,&dict,&mut prev)?);}if p!=raw.len(){return Err("trailing predicted corpus bytes".into());}Ok(docs)}

#[derive(Clone,Debug,Hash,PartialEq,Eq,PartialOrd,Ord)]
enum RelationPathPart{Key(String),Index(usize)}
type RelationPath=Vec<RelationPathPart>;
fn read_relation_path(data:&[u8],p:&mut usize)->Result<RelationPath,String>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"relation path too long")?;if n>data.len().saturating_sub(*p){return Err("impossible numeric predictor path length".into());}let mut out=Vec::new();for _ in 0..n{if *p>=data.len(){return Err("truncated relation path".into());}let tag=data[*p];*p+=1;match tag{0=>out.push(RelationPathPart::Key(String::from_utf8(read_blob(data,p)?.to_vec()).map_err(|e|e.to_string())?)),1=>out.push(RelationPathPart::Index(usize::try_from(get_uvarint(data,p)?).map_err(|_|"relation path index too large")?)),_=>return Err("unknown relation path component".into())}}Ok(out)}
fn write_relation_path(path:&RelationPath,out:&mut Vec<u8>){
    put_uvarint(path.len() as u128,out);
    for part in path {match part {
        RelationPathPart::Key(k)=>{out.push(0);write_blob(k.as_bytes(),out);},
        RelationPathPart::Index(i)=>{out.push(1);put_uvarint(*i as u128,out);},
    }}
}
type FlatIntegerRow=HashMap<RelationPath,(BigInt,usize)>;
fn flatten_integer_paths(value:&Value,path:&mut RelationPath,order:&mut usize,out:&mut FlatIntegerRow){
    match value {
        Value::Object(m)=>for (k,v) in m {path.push(RelationPathPart::Key(k.clone()));flatten_integer_paths(v,path,order,out);path.pop();},
        Value::Array(a)=>for (i,v) in a.iter().enumerate(){path.push(RelationPathPart::Index(i));flatten_integer_paths(v,path,order,out);path.pop();},
        Value::Number(n) if is_integer_number(n)=>if let Ok(x)=big_integer_value(value){out.insert(path.clone(),(x,*order));*order+=1;},
        _=>{},
    }
}
fn big_floor_div(a:&BigInt,b:&BigInt)->Result<BigInt,String>{
    if b<=&BigInt::zero(){return Err("floor-division denominator must be positive".into());}
    let q=a/b;let r=a%b;
    if !r.is_zero()&&a.sign()==Sign::Minus{Ok(q-BigInt::one())}else{Ok(q)}
}
fn limit_rational_denominator(value:&BigRational,max_denominator:u64)->BigRational{
    let max=BigInt::from(max_denominator);
    if value.denom()<=&max{return value.clone();}
    let(mut p0,mut p1)=(BigInt::zero(),BigInt::one());
    let(mut q0,mut q1)=(BigInt::one(),BigInt::zero());
    let(mut n,mut d)=(value.numer().clone(),value.denom().clone());
    loop{
        let a=n.div_floor(&d);
        let q2=&q0+&a*&q1;
        if q2>max{break;}
        let p2=&p0+&a*&p1;
        p0=p1;p1=p2;q0=q1;q1=q2;
        let remainder=&n-&a*&d;
        if remainder.is_zero(){break;}
        n=d;d=remainder;
    }
    let k=(&max-&q0).div_floor(&q1);
    let bound1=BigRational::new(&p0+&k*&p1,&q0+&k*&q1);
    let bound2=BigRational::new(p1,q1);
    if (&bound2-value).abs()<=(&bound1-value).abs(){bound2}else{bound1}
}
fn train_numeric_relations(docs:&[Value])->(HashMap<RelationPath,(RelationPath,i128,i128,u128)>,Vec<RelationPath>){
    let mut rows=Vec::<FlatIntegerRow>::new();
    for doc in docs {let mut row=HashMap::new();let mut order=0;flatten_integer_paths(doc,&mut Vec::new(),&mut order,&mut row);rows.push(row);}
    // Python's defaultdict preserves first-seen parent order; each sibling set
    // is then sorted by _path_key before fitting. HashMap iteration here would
    // otherwise make TRC3 relation-table ordering nondeterministic.
    let mut groups=Vec::<(RelationPath,Vec<RelationPath>,HashSet<RelationPath>)>::new();
    let mut group_index=HashMap::<RelationPath,usize>::new();
    for row in &rows {
        let mut in_order:Vec<(&RelationPath,&(BigInt,usize))>=row.iter().collect();
        in_order.sort_by_key(|(_,(_,order))|*order);
        for (path,_) in in_order {
            if !matches!(path.last(),Some(RelationPathPart::Key(_))){continue;}
            let parent=path[..path.len()-1].to_vec();
            let index=if let Some(index)=group_index.get(&parent){*index}else{
                let index=groups.len();group_index.insert(parent.clone(),index);
                groups.push((parent.clone(),Vec::new(),HashSet::new()));index
            };
            if groups[index].2.insert((*path).clone()){groups[index].1.push((*path).clone());}
        }
    }
    for (_,siblings,_) in &mut groups { siblings.sort(); }
    let mut relations=HashMap::new();
    let mut relation_order=Vec::new();
    for (_parent,siblings,_seen) in groups {
        for target in &siblings {
            let mut best:Option<(i128,RelationPath,i128,i128,u128)>=None;
            let mut target_bytes=Vec::new();write_relation_path(target,&mut target_bytes);
            for source in &siblings {
                if source==target{continue;}
                // Accumulate regression statistics directly from the rows.
                // Building a fresh Vec<(BigInt, BigInt)> for every sibling
                // pair duplicated large integer allocations in this O(S²N)
                // trainer, even though the pairs are only consumed twice.
                let mut paired_count=0usize;
                let mut distinct=HashSet::<&BigInt>::new();
                let(mut sx,mut sy,mut sxx,mut sxy)=(BigInt::zero(),BigInt::zero(),BigInt::zero(),BigInt::zero());
                for row in &rows {
                    let (Some((x,x_order)),Some((y,y_order)))=(row.get(source),row.get(target)) else{continue;};
                    if x_order>=y_order{continue;}
                    paired_count+=1;distinct.insert(x);
                    sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;
                }
                if paired_count<24{continue;}
                if distinct.len()<2{continue;}
                let n=BigInt::from(paired_count);
                let variance=&n*&sxx-&sx*&sx;
                if variance.is_zero(){continue;}
                let slope_raw=BigRational::new(&n*&sxy-&sx*&sy,variance);
                let slope=limit_rational_denominator(&slope_raw,128);
                let intercept_raw=BigRational::new(sy.clone(),n.clone())
                    - &slope*BigRational::new(sx.clone(),n.clone());
                let intercept=limit_rational_denominator(&intercept_raw,128);
                let denom=slope.denom().lcm(intercept.denom());
                if denom>BigInt::from(16384u32){continue;}
                let mut pn=slope.numer()*(&denom/slope.denom());
                let mut qn=intercept.numer()*(&denom/intercept.denom());
                let common=pn.abs().gcd(&qn.abs()).gcd(&denom);
                if common>BigInt::one(){pn/=&common;qn/=&common;}
                let reduced_denom=&denom/&common;
                let max_coeff=BigInt::one()<<62usize;
                if pn.abs()>max_coeff||qn.abs()>max_coeff||reduced_denom>max_coeff{continue;}
                let (Some(pn_i),Some(qn_i),Some(den_u))=(pn.to_i128(),qn.to_i128(),reduced_denom.to_u128()) else{continue;};
                let den_big=BigInt::from(den_u);
                let(mut residual_cost,mut absolute_cost)=(0usize,0usize);
                for row in &rows {
                    let (Some((x,x_order)),Some((y,y_order)))=(row.get(source),row.get(target)) else{continue;};
                    if x_order>=y_order{continue;}
                    let numerator=BigInt::from(pn_i)*x+BigInt::from(qn_i);
                    let pred=big_floor_div(&numerator,&den_big).expect("trained relation denominator is positive");
                    residual_cost+=big_uvarint_len(&big_zigzag(&(y-&pred)));
                    absolute_cost+=big_uvarint_len(&big_zigzag(y));
                }
                let mut source_bytes=Vec::new();write_relation_path(source,&mut source_bytes);
                let metadata=(target_bytes.len()+source_bytes.len()+uvarint_len(zigzag(pn_i))
                    +uvarint_len(zigzag(qn_i))+uvarint_len(den_u)+4) as i128;
                let gain=absolute_cost as i128-residual_cost as i128-metadata;
                // Keep a relation whenever it has a positive estimated byte
                // saving. The previous 8-byte safety margin rejected exact
                // predictors whose total gain was 8 bytes, leaving TRC3
                // unavailable for otherwise compressible numeric corpora.
                if gain>0&&best.as_ref().map(|b|gain>b.0).unwrap_or(true){best=Some((gain,source.clone(),pn_i,qn_i,den_u));}
            }
            if let Some((_gain,source,pn,qn,den))=best{relations.insert(target.clone(),(source,pn,qn,den));relation_order.push(target.clone());}
        }
    }
    (relations,relation_order)
}
fn encode_related_tree(value:&Value,ids:&HashMap<String,usize>,previous:&mut HashMap<PredictorPath,PredictorValue>,relations:&HashMap<RelationPath,(RelationPath,i128,i128,u128)>)->Result<Vec<u8>,String>{
    fn put(v:&Value,ids:&HashMap<String,usize>,prev:&mut HashMap<PredictorPath,PredictorValue>,rel:&HashMap<RelationPath,(RelationPath,i128,i128,u128)>,path:&PredictorPath,current:&mut HashMap<RelationPath,BigInt>,out:&mut Vec<u8>)->Result<(),String>{
        match v {
            Value::Null=>out.push(0),Value::Bool(false)=>out.push(1),Value::Bool(true)=>out.push(2),
            Value::Number(n) if is_integer_number(n)=>{
                let x=big_integer_value(v)?;
                let rp:RelationPath=path.iter().map(|p|match p{PathPart::Field(k)=>RelationPathPart::Key(k.clone()),PathPart::Index(i)=>RelationPathPart::Index(*i)}).collect();
                let source_value=rel.get(&rp).and_then(|(source,_,_,_)|current.get(source)).cloned();
                if let Some(source_value)=source_value {
                    let (_,pn,qn,den)=rel.get(&rp).unwrap();
                    let numerator=BigInt::from(*pn)*source_value+BigInt::from(*qn);
                    let predicted=big_floor_div(&numerator,&BigInt::from(*den))?;
                    out.push(11);put_big_uvarint(big_zigzag(&(&x-predicted)),out);
                }else{
                    out.push(9);
                    if let Some(PredictorValue::Integer(old))=prev.get(path){out.push(1);put_big_uvarint(big_zigzag(&(&x-old)),out);}else{out.push(0);put_big_uvarint(big_zigzag(&x),out);}
                }
                prev.insert(path.clone(),PredictorValue::Integer(x.clone()));current.insert(rp,x);
            },
            Value::Number(n)=>{
                let f=n.as_f64().ok_or("invalid related float")?;if !f.is_finite(){return Err("non-finite related float".into());}let bits=f.to_bits();out.push(10);
                if let Some(PredictorValue::Float(old))=prev.get(path){out.push(1);put_uvarint((bits^*old) as u128,out);}else{out.push(0);out.extend_from_slice(&bits.to_be_bytes());}
                prev.insert(path.clone(),PredictorValue::Float(bits));
            },
            Value::String(s)=>if let Some(id)=ids.get(s){out.push(5);put_uvarint(*id as u128,out);}else{out.push(8);write_blob(s.as_bytes(),out);},
            Value::Array(a)=>{out.push(6);put_uvarint(a.len() as u128,out);for(i,x)in a.iter().enumerate(){put(x,ids,prev,rel,&push_path(path,PathPart::Index(i)),current,out)?;}},
            Value::Object(m)=>{out.push(7);put_uvarint(m.len() as u128,out);for(k,x)in m{
                if let Some(id)=ids.get(k){out.push(5);put_uvarint(*id as u128,out);}else{out.push(8);write_blob(k.as_bytes(),out);}
                put(x,ids,prev,rel,&push_path(path,PathPart::Field(k.clone())),current,out)?;
            }},
        }Ok(())
    }
    let mut out=Vec::new();let mut current=HashMap::new();put(value,ids,previous,relations,&Vec::new(),&mut current,&mut out)?;Ok(out)
}
fn encode_related_corpus(docs:&[Value],dictionary:&[String])->Result<Vec<u8>,String>{
    let (relations,relation_order)=train_numeric_relations(docs);
    if relations.is_empty(){return Err("no profitable numeric relationships".into());}
    let ids=string_ids(dictionary);let mut raw=encode_dictionary(dictionary);put_uvarint(relations.len() as u128,&mut raw);
    // Fitting/tie-breaking retains Python's first-seen parent order and sorted
    // sibling order. The wire table itself follows Python's separate global
    // _path_key sort over all selected target paths.
    let mut serialized_targets:Vec<RelationPath>=relations.keys().cloned().collect();
    serialized_targets.sort(); // RelationPathPart::Key sorts before Index, like _path_key.
    for target in &serialized_targets {let (source,pn,qn,den)=relations.get(target).ok_or("missing trained relationship")?;write_relation_path(target,&mut raw);write_relation_path(source,&mut raw);put_uvarint(zigzag(*pn),&mut raw);put_uvarint(zigzag(*qn),&mut raw);put_uvarint(*den,&mut raw);}
    put_uvarint(docs.len() as u128,&mut raw);let mut previous=HashMap::new();
    for doc in docs{let item=encode_related_tree(doc,&ids,&mut previous,&relations)?;write_blob(&item,&mut raw);}
    Ok(raw)
}

// TRC3 path relation models are sibling-field mappings; full target/source paths
// are kept in the model and reconstructed in traversal order.
fn decode_related_tree(data:&[u8],dict:&[String],previous:&mut HashMap<PredictorPath,PredictorValue>,relations:&HashMap<RelationPath,(RelationPath,i128,i128,u128)>)->Result<Value,String>{
    fn get(data:&[u8],p:&mut usize,dict:&[String],prev:&mut HashMap<PredictorPath,PredictorValue>,rel:&HashMap<RelationPath,(RelationPath,i128,i128,u128)>,path:&PredictorPath,current:&mut HashMap<RelationPath,BigInt>,depth:usize)->Result<Value,String>{if depth>1000{return Err("related predictor nesting too deep".into());}if *p>=data.len(){return Err("truncated related predictor".into());}let tag=data[*p];*p+=1;match tag{
        0=>Ok(Value::Null),1=>Ok(Value::Bool(false)),2=>Ok(Value::Bool(true)),
        3=>{let x=big_unzigzag(get_big_uvarint(data,p)?);let rp:RelationPath=path.iter().map(|x|match x{PathPart::Field(k)=>RelationPathPart::Key(k.clone()),PathPart::Index(i)=>RelationPathPart::Index(*i)}).collect();current.insert(rp,x.clone());Ok(Value::Number(big_number(&x)?))},
        9=>{if *p>=data.len(){return Err("truncated related integer mode".into());}let mode=data[*p];*p+=1;let d=big_unzigzag(get_big_uvarint(data,p)?);let x=if mode==0{d}else if mode==1{match prev.get(path){Some(PredictorValue::Integer(old))=>old+&d,_=>return Err("missing related integer predictor".into())}}else{return Err("unknown related integer mode".into())};prev.insert(path.clone(),PredictorValue::Integer(x.clone()));let rp:RelationPath=path.iter().map(|x|match x{PathPart::Field(k)=>RelationPathPart::Key(k.clone()),PathPart::Index(i)=>RelationPathPart::Index(*i)}).collect();current.insert(rp,x.clone());Ok(Value::Number(big_number(&x)?))},
        11=>{let rp:RelationPath=path.iter().map(|x|match x{PathPart::Field(k)=>RelationPathPart::Key(k.clone()),PathPart::Index(i)=>RelationPathPart::Index(*i)}).collect();let (source,pn,qn,den)=rel.get(&rp).ok_or("integer relationship has no model")?;let x=current.get(source).ok_or("integer relationship source missing")?;let numerator=BigInt::from(*pn)*x+BigInt::from(*qn);let predicted=big_floor_div(&numerator,&BigInt::from(*den))?;let residual=big_unzigzag(get_big_uvarint(data,p)?);let value=predicted+residual;prev.insert(path.clone(),PredictorValue::Integer(value.clone()));current.insert(rp,value.clone());Ok(Value::Number(big_number(&value)?))},
        4=>{if data.len().saturating_sub(*p)<8{return Err("truncated related float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;let f=f64::from_bits(u64::from_be_bytes(b));prev.insert(path.clone(),PredictorValue::Float(f.to_bits()));Ok(Value::Number(Number::from_f64(f).ok_or("invalid related float")?))},
        10=>{if *p>=data.len(){return Err("truncated related float mode".into());}let mode=data[*p];*p+=1;let bits=if mode==0{if data.len().saturating_sub(*p)<8{return Err("truncated related float".into());}let mut b=[0;8];b.copy_from_slice(&data[*p..*p+8]);*p+=8;u64::from_be_bytes(b)}else if mode==1{let old=match prev.get(path){Some(PredictorValue::Float(x))=>*x,_=>return Err("missing float XOR predictor".into())};old^u64::try_from(get_uvarint(data,p)?).map_err(|_|"float XOR exceeds 64 bits")?}else{return Err("unknown related float mode".into())};let f=f64::from_bits(bits);prev.insert(path.clone(),PredictorValue::Float(bits));Ok(Value::Number(Number::from_f64(f).ok_or("invalid related float")?))},
        5=>{let i=usize::try_from(get_uvarint(data,p)?).map_err(|_|"dictionary id too large")?;Ok(Value::String(dict.get(i).ok_or("invalid related string reference")?.clone()))},
        8=>Ok(Value::String(String::from_utf8(read_blob(data,p)?.to_vec()).map_err(|e|e.to_string())?)),
        6=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"array length too large")?;let mut a=Vec::new();for i in 0..n{a.push(get(data,p,dict,prev,rel,&push_path(path,PathPart::Index(i)),current,depth+1)?);}Ok(Value::Array(a))},
        7=>{let n=usize::try_from(get_uvarint(data,p)?).map_err(|_|"object length too large")?;let mut m=Map::new();for _ in 0..n{let keyv=get(data,p,dict,prev,rel,&push_path(path,PathPart::Field("<key>".into())),current,depth+1)?;let key=keyv.as_str().ok_or("related object key is not a string")?.to_string();if m.contains_key(&key){return Err("duplicate related object key".into());}let v=get(data,p,dict,prev,rel,&push_path(path,PathPart::Field(key.clone())),current,depth+1)?;m.insert(key,v);}Ok(Value::Object(m))},
        _=>Err(format!("unknown related tree tag {tag}")),
    }}
    let mut p=0;let mut current=HashMap::new();let v=get(data,&mut p,dict,previous,relations,&Vec::new(),&mut current,0)?;if p!=data.len(){return Err("trailing related tree bytes".into());}Ok(v)
}
fn decode_related_corpus(raw:&[u8])->Result<Vec<Value>,String>{let mut p=0;let dict=decode_dictionary(raw,&mut p)?;let n=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"relation count too large")?;if n>raw.len().saturating_sub(p){return Err("impossible relation count".into());}let mut rel=HashMap::new();let mut seen_targets=HashSet::new();for _ in 0..n{let target=read_relation_path(raw,&mut p)?;let source=read_relation_path(raw,&mut p)?;let pn=unzigzag(get_uvarint(raw,&mut p)?)?;let qn=unzigzag(get_uvarint(raw,&mut p)?)?;let den=get_uvarint(raw,&mut p)?;if den==0||target.is_empty()||source.is_empty()||target.len()!=source.len()||target[..target.len()-1]!=source[..source.len()-1]||!matches!(target.last(),Some(RelationPathPart::Key(_)))||!matches!(source.last(),Some(RelationPathPart::Key(_)))||!seen_targets.insert(target.clone()){return Err("invalid related predictor model".into());}rel.insert(target,(source,pn,qn,den));}
    let count=usize::try_from(get_uvarint(raw,&mut p)?).map_err(|_|"document count too large")?;let mut docs=Vec::new();let mut prev=HashMap::new();for _ in 0..count{let b=read_blob(raw,&mut p)?;docs.push(decode_related_tree(b,&dict,&mut prev,&rel)?);}if p!=raw.len(){return Err("trailing related corpus bytes".into());}Ok(docs)}

pub fn encode_corpus(docs:&[Value],profile:&str)->Result<Vec<u8>,String>{
    validate_profile(profile)?;
    if profile=="ultra"{return encode_bytes(&Value::Array(docs.to_vec()),profile);}
    let dict=train_string_dictionary(docs);
    let ids=string_ids(&dict);

    // Match v29's _encode_corpus_v15 baseline tournament: choose the smallest
    // complete archive, including magic bytes, mode/codec headers, and payload.
    // Stable sorting preserves the source's first-candidate tie behavior.
    let mut baseline_candidates=Vec::<(Vec<u8>,usize)>::new();
    let mut local=Vec::new();
    put_uvarint(docs.len() as u128,&mut local);
    for d in docs { write_blob(&native_encode(d)?,&mut local); }
    let mut shared=encode_dictionary(&dict);
    put_uvarint(docs.len() as u128,&mut shared);
    for d in docs { let mut b=Vec::new();tree_encode(d,&ids,&mut b)?;write_blob(&b,&mut shared); }
    for (mode,raw) in [(0u8,local),(1u8,shared)] {
        let (codec,packed)=best_compressed(&raw,profile)?;
        let mut archive=CORPUS_V1.to_vec();archive.push(mode);archive.push(codec);archive.extend(packed);
        let archive_score=archive.len();
        baseline_candidates.push((archive,archive_score));
    }
    let predicted=encode_predicted_corpus(docs,&dict)?;
    let (pred_codec,pred_packed)=best_compressed(&predicted,profile)?;
    let mut predicted_archive=CORPUS_V2.to_vec();predicted_archive.push(pred_codec);predicted_archive.extend(pred_packed);
    let predicted_score=predicted_archive.len();
    baseline_candidates.push((predicted_archive,predicted_score));
    let monolithic=encode_bytes(&Value::Array(docs.to_vec()),profile)?;
    baseline_candidates.push((monolithic.clone(),monolithic.len()));
    baseline_candidates.sort_by_key(|candidate|candidate.1);
    let baseline=baseline_candidates.remove(0).0;

    // Preserve v29's outer comparison order: the chosen v15 baseline first,
    // then relation prediction, structural schemas, and cross-document scalar
    // tables. On equal final archive sizes, the earlier candidate wins.
    let mut candidates=vec![baseline];
    if let Ok(related)=encode_related_corpus(docs,&dict) {
        let (codec,packed)=best_compressed(&related,profile)?;
        let mut archive=CORPUS_V3.to_vec();archive.push(codec);archive.extend(packed);
        candidates.push(archive);
    }
    candidates.push(encode_schema_corpus(docs,profile)?);
    candidates.push(encode_scalar_corpus(docs,profile)?);
    candidates.sort_by_key(|archive|archive.len());
    Ok(candidates.remove(0))
}

pub fn decode_corpus(data:&[u8])->Result<Vec<Value>,String>{
    if data.starts_with(CORPUS_V6)||data.starts_with(CORPUS_V7)||data.starts_with(CORPUS_V8){return iter_decode_corpus(data);}
    if data.starts_with(BINARY_V1)||data.starts_with(BINARY_V2)||data.starts_with(BINARY_V3){let v=decode_bytes(data)?;return v.as_array().cloned().ok_or("TERSE corpus stream is not a list".into());}
    if data.starts_with(CORPUS_V4){if data.len()<5{return Err("truncated TRC4 archive".into());}return decode_schema_corpus(&decompress_payload(data[4],&data[5..])?);}
    if data.starts_with(CORPUS_V5){if data.len()<5{return Err("truncated TRC5 archive".into());}return decode_scalar_corpus(&decompress_payload(data[4],&data[5..])?);}
    if data.starts_with(CORPUS_V3){if data.len()<5{return Err("truncated TRC3 archive".into());}return decode_related_corpus(&decompress_payload(data[4],&data[5..])?);}
    if data.starts_with(CORPUS_V2){if data.len()<5{return Err("truncated TRC2 archive".into());}return decode_predicted_corpus(&decompress_payload(data[4],&data[5..])?);}
    if !data.starts_with(CORPUS_V1)||data.len()<6{return Err("not a TERSE corpus archive".into());}
    let mode=data[4];let raw=decompress_payload(data[5],&data[6..])?;let mut p=0;
    let docs=if mode==0{let n=usize::try_from(get_uvarint(&raw,&mut p)?).map_err(|_|"document count too large")?;let mut docs=Vec::new();for _ in 0..n{docs.push(native_decode(read_blob(&raw,&mut p)?)?);}docs}
    else if mode==1{let dict=decode_dictionary(&raw,&mut p)?;let n=usize::try_from(get_uvarint(&raw,&mut p)?).map_err(|_|"document count too large")?;let mut docs=Vec::new();for _ in 0..n{docs.push(tree_decode(read_blob(&raw,&mut p)?,&dict)?);}docs}
    else{return Err(format!("unknown TERSE corpus mode {mode}"));};if p!=raw.len(){return Err("trailing bytes after corpus archive".into());}Ok(docs)
}

// Shared corpus models. All four Python wire versions are understood.
// TRM4 training mirrors v29: a shared dictionary, structural schemas, a
// global Zstandard dictionary, and only those per-schema dictionaries that
// demonstrate held-out savings greater than their model-storage cost.
fn train_zstd_dictionary(samples:&[Vec<u8>],capacity:usize)->Vec<u8>{
    if samples.len()<8 || samples.iter().map(Vec::len).sum::<usize>()<2048 { return Vec::new(); }
    zstd::dict::from_samples(samples,capacity).unwrap_or_default()
}
fn compress_for_model(raw:&[u8],profile:&str)->Result<usize,String>{
    Ok(compression_candidates(raw,profile)?.into_iter().map(|(_,p)|p.len()).min().unwrap_or(raw.len()))
}
fn train_context_dictionaries(docs:&[Value],ids:&HashMap<String,usize>,schemas:&[Vec<String>],global_dictionary:&[u8],profile:&str)->Result<HashMap<usize,Vec<u8>>,String>{
    let schema_ids:HashMap<Vec<String>,usize>=schemas.iter().cloned().enumerate().map(|(i,k)|(k,i)).collect();
    let mut groups=Vec::<(usize,Vec<&Value>)>::new();
    let mut group_index=HashMap::<usize,usize>::new();
    for doc in docs {
        if let Value::Object(m)=doc {
            let keys:Vec<String>=m.keys().cloned().collect();
            if let Some(sid)=schema_ids.get(&keys) {
                if let Some(index)=group_index.get(sid) { groups[*index].1.push(doc); }
                else { let index=groups.len();group_index.insert(*sid,index);groups.push((*sid,vec![doc])); }
            }
        }
    }
    // Stable sort retains first document-encounter order for equal counts,
    // matching Python dict insertion order plus sorted(..., reverse=True).
    groups.sort_by(|a,b|b.1.len().cmp(&a.1.len()));
    let ranked:Vec<(usize,Vec<&Value>)>=groups.into_iter().take(32).collect();
    let first=schema_first_index(schemas);
    let level=if profile=="best"{22}else{1};
    let mut trained=HashMap::new();
    for (sid,members) in ranked {
        if members.len()<24 { continue; }
        let split=(members.len()*4/5).max(8).min(members.len());
        let train_members=&members[..split]; let validation=&members[split..];
        let mut samples=Vec::<Vec<u8>>::new(); let mut total=0usize;
        for doc in train_members.iter().take(2000) {
            let mut raw=Vec::new(); encode_tree_schema_indexed(doc,ids,schemas,&first,&mut raw)?;
            if total.saturating_add(raw.len())>2*1024*1024 {break;}
            total+=raw.len(); samples.push(raw);
        }
        if samples.len()<8 || total<2048 {continue;}
        let dictionary=train_zstd_dictionary(&samples,1024);
        if dictionary.is_empty(){continue;}
        let mut baseline_total=0usize; let mut context_total=0usize;
        for doc in validation {
            let mut raw=Vec::new(); encode_tree_schema_indexed(doc,ids,schemas,&first,&mut raw)?;
            let mut baseline=compress_for_model(&raw,profile)?;
            if !global_dictionary.is_empty(){
                baseline=baseline.min(zstd_dict_compress(&raw,global_dictionary,level)?.len());
            }
            let context=zstd_dict_compress(&raw,&dictionary,level)?.len()+uvarint_len(sid as u128);
            baseline_total=baseline_total.saturating_add(baseline);
            context_total=context_total.saturating_add(context);
        }
        if baseline_total.saturating_sub(context_total)>dictionary.len()+16 {trained.insert(sid,dictionary);}
    }
    Ok(trained)
}
fn encode_context_dictionary_table(context:&HashMap<usize,Vec<u8>>,out:&mut Vec<u8>){
    let mut entries:Vec<_>=context.iter().collect(); entries.sort_by_key(|(sid,_)|**sid);
    put_uvarint(entries.len() as u128,out);
    for (sid,dictionary) in entries {put_uvarint(*sid as u128,out);write_blob(dictionary,out);}
}
pub fn train_corpus_model(docs:&[Value],profile:&str)->Result<Vec<u8>,String>{
    validate_profile(profile)?;
    let dictionary=train_string_dictionary(docs);
    let ids=string_ids(&dictionary);
    let schemas=train_schemas(docs,&ids);
    let first=schema_first_index(&schemas);
    // Sample at most 2,000 evenly spaced documents and cap training input at
    // 4 MiB, matching v29's bounded-memory dictionary-training policy.
    let stride=((docs.len()+1999)/2000).max(1);
    let mut samples=Vec::<Vec<u8>>::new(); let mut total=0usize;
    for doc in docs.iter().step_by(stride).take(2000) {
        let mut raw=Vec::new(); encode_tree_schema_indexed(doc,&ids,&schemas,&first,&mut raw)?;
        if total.saturating_add(raw.len())>4*1024*1024 {break;}
        total+=raw.len(); samples.push(raw);
    }
    let dictionary_capacity=8192usize.min(512usize.max(total/16));
    let global_dictionary=if profile=="ultra"{Vec::new()}else{train_zstd_dictionary(&samples,dictionary_capacity)};
    let contexts=if profile=="ultra"{HashMap::new()}else{train_context_dictionaries(docs,&ids,&schemas,&global_dictionary,profile)?};
    let mut out=MODEL_V4.to_vec();
    out.extend(encode_dictionary(&dictionary));
    encode_schema_table(&schemas,&mut out);
    write_blob(&global_dictionary,&mut out);
    encode_context_dictionary_table(&contexts,&mut out);
    Ok(out)
}
#[derive(Clone,Debug)]
struct CorpusModel {
    dictionary:Vec<String>,
    schemas:Vec<Vec<String>>,
    zstd_dictionary:Vec<u8>,
    context_dictionaries:HashMap<usize,Vec<u8>>,
    version:u8,
}
fn parse_model(model:&[u8])->Result<CorpusModel,String>{
    if model.len()<4{return Err("truncated TERSE corpus model".into());}
    let mut p=4usize;
    let version;
    let dictionary=decode_dictionary(model,&mut p)?;
    let mut schemas=Vec::new();
    let mut zstd_dictionary=Vec::new();
    let mut context_dictionaries=HashMap::new();
    if model.starts_with(MODEL_V1){
        version=1;
    }else if model.starts_with(MODEL_V2){
        version=2;
        zstd_dictionary=read_blob(model,&mut p)?.to_vec();
    }else if model.starts_with(MODEL_V3){
        version=3;
        schemas=decode_schema_table(model,&mut p)?;
        zstd_dictionary=read_blob(model,&mut p)?.to_vec();
    }else if model.starts_with(MODEL_V4){
        version=4;
        schemas=decode_schema_table(model,&mut p)?;
        zstd_dictionary=read_blob(model,&mut p)?.to_vec();
        let count=usize::try_from(get_uvarint(model,&mut p)?).map_err(|_|"context dictionary count too large")?;
        if count>schemas.len(){return Err("impossible context dictionary count".into());}
        for _ in 0..count{
            let sid=usize::try_from(get_uvarint(model,&mut p)?).map_err(|_|"context schema id too large")?;
            let bytes=read_blob(model,&mut p)?.to_vec();
            if sid>=schemas.len()||context_dictionaries.insert(sid,bytes).is_some(){return Err("invalid context dictionary table".into());}
        }
    }else{return Err("not a TERSE corpus model (expected TRM1–TRM4)".into());}
    if p!=model.len(){return Err("trailing bytes in TERSE corpus model".into());}
    Ok(CorpusModel{dictionary,schemas,zstd_dictionary,context_dictionaries,version})
}
pub fn encode_with_model(value:&Value,model:&[u8],profile:&str)->Result<Vec<u8>,String>{
    validate_profile(profile)?;
    let parsed=parse_model(model)?;
    let ids=string_ids(&parsed.dictionary);
    let mut raw=Vec::new();
    if parsed.version>=3{encode_tree_schema(value,&ids,&parsed.schemas,&mut raw)?;}else{tree_encode(value,&ids,&mut raw)?;}
    let candidates=best_compressed(&raw,profile)?;
    let mut best_codec=candidates.0;
    let mut best_payload=candidates.1;
    let dict_level=if profile=="best"{22}else{1};
    if profile!="ultra"&&!parsed.zstd_dictionary.is_empty(){
        let packed=zstd_dict_compress(&raw,&parsed.zstd_dictionary,dict_level)?;
        if packed.len()<best_payload.len(){best_codec=7;best_payload=packed;}
    }
    if profile!="ultra"&&parsed.version>=4 {
        if let Value::Object(object)=value {
            let keys:Vec<String>=object.keys().cloned().collect();
            if let Some(sid)=parsed.schemas.iter().position(|schema|*schema==keys) {
                if let Some(dictionary)=parsed.context_dictionaries.get(&sid){
                    let packed=zstd_dict_compress(&raw,dictionary,dict_level)?;
                    let cost=packed.len()+uvarint_len(sid as u128);
                    if cost<best_payload.len(){best_codec=8;best_payload=packed;}
                }
            }
        }
    }
    let hash=Sha256::digest(model);
    let mut out=MODEL_DOC.to_vec();out.extend_from_slice(&hash[..8]);out.push(best_codec);
    if best_codec==8 {
        let object=value.as_object().ok_or("context dictionary requires an object document")?;
        let keys:Vec<String>=object.keys().cloned().collect();
        let sid=parsed.schemas.iter().position(|schema|*schema==keys).ok_or("context schema disappeared")?;
        put_uvarint(sid as u128,&mut out);
    }
    out.extend(best_payload);
    Ok(out)
}
pub fn decode_with_model(stream:&[u8],model:&[u8])->Result<Value,String>{
    if stream.len()<13||!stream.starts_with(MODEL_DOC){return Err("not a TERSE model-referenced document".into());}
    let hash=Sha256::digest(model);
    if stream[4..12]!=hash[..8]{return Err("TERSE corpus model fingerprint mismatch".into());}
    let parsed=parse_model(model)?;
    let codec=stream[12];
    let mut p=13usize;
    let raw=match codec{
        7=>{
            if parsed.zstd_dictionary.is_empty(){return Err("stream requires a Zstandard dictionary absent from the model".into());}
            zstd_dict_decompress(&stream[p..],&parsed.zstd_dictionary)?
        },
        8=>{
            let sid=usize::try_from(get_uvarint(stream,&mut p)?).map_err(|_|"context schema id too large")?;
            let dictionary=parsed.context_dictionaries.get(&sid).ok_or("stream requires a context dictionary absent from the model")?;
            zstd_dict_decompress(&stream[p..],dictionary)?
        },
        _=>decompress_payload(codec,&stream[p..])?,
    };
    if parsed.version>=3{decode_tree_schema(&raw,&parsed.dictionary,&parsed.schemas)}else{tree_decode(&raw,&parsed.dictionary)}
}

fn schema_candidate_score(keys:&[String],count:usize)->i128{
    if count<2||keys.len()<2{return 0;}
    let mut key_cost=0usize;let mut table_cost=uvarint_len(keys.len() as u128);
    for key in keys{let n=key.as_bytes().len();key_cost+=1+uvarint_len(n as u128)+n;table_cost+=uvarint_len(n as u128)+n;}
    let generic=1+uvarint_len(keys.len() as u128)+key_cost;
    (count as i128)*(generic.saturating_sub(2) as i128)-table_cost as i128
}
fn encode_schema_batch(batch:&[Value],schema_ids:&HashMap<Vec<String>,usize>)->Result<Vec<u8>,String>{
    let mut segments=Vec::<Value>::new();let mut active:Option<i64>=None;let mut values=Vec::<Value>::new();
    for doc in batch{
        let (sid,value)=if let Value::Object(m)=doc{let keys:Vec<String>=m.keys().cloned().collect();if let Some(id)=schema_ids.get(&keys){(*id as i64,Value::Array(m.values().cloned().collect()))}else{(-1,doc.clone())}}else{(-1,doc.clone())};
        if active!=Some(sid){if let Some(id)=active{segments.push(serde_json::json!([id,values]));}active=Some(sid);values=vec![value];}else{values.push(value);}
    }
    if let Some(id)=active{segments.push(serde_json::json!([id,values]));}
    let body=compact_json(&Value::Array(segments))?;
    let mut record=vec![1u8];write_blob(&body,&mut record);Ok(record)
}
fn encode_schema_stream_to<I,W>(documents:I,batch_size:usize,profile:&str,sink:&mut W)->Result<usize,String>
where I:IntoIterator<Item=Value>, W:Write {
    encode_schema_stream_auto_to(documents,Some(batch_size.max(1)),profile,sink)
}

fn take_stream_batch<I:Iterator<Item=Value>>(pending:&mut VecDeque<Value>,iter:&mut I,count:usize)->Vec<Value>{
    // An explicit batch size can be much larger than the input iterator.
    // Reserve modestly and grow only as documents actually arrive.
    let mut batch=Vec::with_capacity(count.min(512));
    while batch.len()<count { if let Some(v)=pending.pop_front(){batch.push(v);}else{break;} }
    while batch.len()<count { if let Some(v)=iter.next(){batch.push(v);}else{break;} }
    batch
}
fn stream_sample_stats(sample:&[Value],sample_json:&[u8])->(bool,usize,f64){
    if sample.is_empty(){return (false,0,0.0);}
    let mut row_table=sample.iter().all(Value::is_object);
    let mut key_count=0usize;
    let mut avg=sample_json.len() as f64/sample.len() as f64;
    if row_table {
        let mut keys=HashSet::new();let mut cells=0usize;
        for row in sample { if let Some(m)=row.as_object(){cells+=m.len();for k in m.keys(){keys.insert(k.clone());}} }
        key_count=keys.len();let density=if key_count==0{0.0}else{cells as f64/(sample.len()*key_count) as f64};
        row_table=key_count>0&&density>=0.5;
    }
    if !avg.is_finite(){avg=0.0;}
    (row_table,key_count,avg)
}
fn nearest_power_of_two(value:f64,low:usize,high:usize)->usize{
    let v=value.max(low as f64).min(high as f64);
    // Python v29 uses int(value).bit_length()-1, which truncates toward zero
    // before finding the lower power of two. Since these estimates are
    // positive and clamped, usize conversion reproduces that rule exactly and
    // avoids log2 rounding differences at power-of-two boundaries.
    let truncated=v as usize;
    let exponent=(usize::BITS-1-truncated.leading_zeros()) as u32;
    let lower=1usize.checked_shl(exponent).unwrap_or(high).min(high);
    let upper=lower.saturating_mul(2).min(high);
    if v-lower as f64 <= upper as f64-v {lower}else{upper}
}
fn auto_stream_batch_size(profile:&str,row_table:bool,key_count:usize,avg_json_bytes:f64,avg_frame_bytes:Option<f64>)->usize{
    let target=if profile=="fast"{64.0*1024.0}else{256.0*1024.0};
    if row_table {
        let cap=if profile=="fast" {if key_count<=4&&avg_json_bytes<=128.0{512}else{32}}
                 else if key_count<=4&&avg_json_bytes<=128.0{512}else{128};
        if let Some(frame)=avg_frame_bytes {if frame>0.0{return cap.min(nearest_power_of_two(target/frame,8,512));}}
        return cap;
    }
    let estimate=avg_frame_bytes.filter(|x|*x>0.0).map(|x|target/x).unwrap_or_else(||target/avg_json_bytes.max(1.0));
    nearest_power_of_two(estimate,8,512)
}

struct CountingWriter<W>{inner:W,written:usize}
impl<W> CountingWriter<W>{fn new(inner:W)->Self{Self{inner,written:0}}}
impl<W:Write> Write for CountingWriter<W>{
    fn write(&mut self,buf:&[u8])->std::io::Result<usize>{let n=self.inner.write(buf)?;self.written+=n;Ok(n)}
    fn flush(&mut self)->std::io::Result<()>{self.inner.flush()}
}

fn encode_schema_stream_auto_to<I,W>(documents:I,batch_size:Option<usize>,profile:&str,sink:&mut W)->Result<usize,String>
where I:IntoIterator<Item=Value>, W:Write {
    validate_profile(profile)?;
    if batch_size==Some(0){return Err("batch_size must be a positive integer or auto".into());}
    let mut iter=documents.into_iter();let mut pending=VecDeque::new();
    for _ in 0..32 {if let Some(v)=iter.next(){pending.push_back(v);}else{break;}}
    if pending.is_empty(){sink.write_all(CORPUS_V8).map_err(|e|e.to_string())?;let mut w=zstd::stream::Encoder::new(sink,if profile=="fast"{1}else{3}).map_err(|e|e.to_string())?;w.finish().map_err(|e|e.to_string())?;return Ok(0);}
    let sample:Vec<Value>=pending.iter().cloned().collect();
    let sample_raw=compact_json(&Value::Array(sample.clone()))?;
    let (_row_table,key_count,avg_json)=stream_sample_stats(&sample,&sample_raw);
    let mut current=match batch_size{Some(n)=>n,None=>auto_stream_batch_size(profile,false,key_count,avg_json,None)};
    let mut schemas=Vec::<Vec<String>>::new();let mut schema_ids=HashMap::<Vec<String>,usize>::new();
    // Keep insertion order separately from the lookup map. Python Counter's
    // most_common() uses first-seen order for ties; this reproduces that rule.
    let mut shape_counts=Vec::<(Vec<String>,usize)>::new();let mut shape_index=HashMap::<Vec<String>,usize>::new();
    let level=if profile=="fast"{1}else{3};
    sink.write_all(CORPUS_V8).map_err(|e|e.to_string())?;
    let counter=CountingWriter::new(sink);
    let mut writer=zstd::stream::Encoder::new(counter,level).map_err(|e|e.to_string())?;
    let mut total=0usize;let mut group_start=0usize;let mut group_docs=0usize;let mut group_batches=0usize;let mut group_raw=0usize;
    let mut ema=sample_raw.len() as f64/sample.len().max(1) as f64;
    loop {
        let batch=take_stream_batch(&mut pending,&mut iter,current);
        if batch.is_empty(){break;}
        total+=batch.len();
        let mut local=Vec::<(Vec<String>,usize)>::new();let mut local_index=HashMap::<Vec<String>,usize>::new();
        for doc in &batch{if let Value::Object(m)=doc{let keys:Vec<String>=m.keys().cloned().collect();if let Some(i)=local_index.get(&keys){local[*i].1+=1;}else{let i=local.len();local_index.insert(keys.clone(),i);local.push((keys,1));}}}
        for (keys,n) in &local{if let Some(i)=shape_index.get(keys){shape_counts[*i].1+=*n;}else{let i=shape_counts.len();shape_index.insert(keys.clone(),i);shape_counts.push((keys.clone(),*n));}}
        if shape_counts.len()>8192 {
            // Stable descending-count ordering retains Counter insertion order
            // for equal counts; rebuilding the index preserves the same order.
            shape_counts.sort_by(|a,b|b.1.cmp(&a.1));shape_counts.truncate(4096);
            shape_index.clear();for (i,(keys,_)) in shape_counts.iter().enumerate(){shape_index.insert(keys.clone(),i);}
        }
        let room=384usize.saturating_sub(schemas.len()).min(32);
        if room>0 {
            let mut candidates:Vec<(i128,usize,usize,Vec<String>)>=Vec::new();
            for (keys,_) in &local {
                if schema_ids.contains_key(keys){continue;}
                let count=shape_index.get(keys).map(|i|shape_counts[*i].1).unwrap_or(0);
                let score=schema_candidate_score(keys,count);
                if score>0{candidates.push((score,count,keys.len(),keys.clone()));}
            }
            // Match Python's complete reverse tuple sort:
            // (score, count, width, ordered key tuple).
            candidates.sort_by(|a,b|b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)).then(b.3.cmp(&a.3)));
            let added:Vec<Vec<String>>=candidates.into_iter().take(room).map(|x|x.3).collect();
            if !added.is_empty(){let mut update=vec![0u8];encode_schema_table(&added,&mut update);let record_raw=update.len();write_blob_to(&update,&mut writer)?;group_raw+=record_raw;for keys in added{let sid=schemas.len();schema_ids.insert(keys.clone(),sid);schemas.push(keys);}}
        }
        let record=encode_schema_batch(&batch,&schema_ids)?;
        if group_docs==0{group_start=writer.get_ref().written;}
        let record_raw=record.len();write_blob_to(&record,&mut writer)?;
        group_docs+=batch.len();group_batches+=1;group_raw+=record_raw;
        if group_batches>=4||group_raw>=256*1024 {
            writer.flush().map_err(|e|e.to_string())?;
            let compressed=writer.get_ref().written.saturating_sub(group_start);
            let measured=compressed as f64/group_docs.max(1) as f64;
            ema=0.65*ema+0.35*measured;
            if batch_size.is_none(){let proposed=auto_stream_batch_size(profile,false,key_count,avg_json,Some(ema));current=(current/2).max((current*2).min(proposed));}
            group_start=writer.get_ref().written;group_docs=0;group_batches=0;group_raw=0;
        }
    }
    if group_docs>0 {writer.flush().map_err(|e|e.to_string())?;}
    let counter=writer.finish().map_err(|e|e.to_string())?;counter.inner.flush().map_err(|e|e.to_string())?;
    Ok(total)
}
fn encode_schema_stream(docs:&[Value],batch_size:usize,profile:&str)->Result<Vec<u8>,String>{
    let mut out=Vec::new();encode_schema_stream_to(docs.iter().cloned(),batch_size,profile,&mut out)?;Ok(out)
}
pub fn encode_corpus_stream(docs:&[Value],batch_size:usize,shared_history:bool,schema_learning:bool,profile:&str)->Result<Vec<u8>,String>{
    validate_profile(profile)?;if schema_learning&&shared_history&&profile!="best"&&profile!="ultra"{return encode_schema_stream(docs,batch_size.max(1),profile);}
    if shared_history&&profile!="best"&&profile!="ultra"{
        let mut raw=Vec::new();for batch in docs.chunks(batch_size.max(1)){let json=compact_json(&Value::Array(batch.to_vec()))?;write_blob(&json,&mut raw);}
        let packed=zstd::stream::encode_all(Cursor::new(raw),if profile=="fast"{1}else{3}).map_err(|e|e.to_string())?;let mut out=CORPUS_V7.to_vec();out.extend(packed);Ok(out)
    }else{
        let mut out=CORPUS_V6.to_vec();for batch in docs.chunks(batch_size.max(1)){let payload=encode_bytes(&Value::Array(batch.to_vec()),profile)?;write_blob(&payload,&mut out);}out.push(0);Ok(out)
    }
}
fn write_uvarint<W:Write>(mut n:u128,sink:&mut W)->Result<(),String>{
    while n>=0x80{sink.write_all(&[((n as u8)&0x7f)|0x80]).map_err(|e|e.to_string())?;n>>=7;}
    sink.write_all(&[n as u8]).map_err(|e|e.to_string())
}
fn write_blob_to<W:Write>(bytes:&[u8],sink:&mut W)->Result<(),String>{write_uvarint(bytes.len() as u128,sink)?;sink.write_all(bytes).map_err(|e|e.to_string())}
/// Write a corpus archive to a binary sink from an iterator of owned documents.
/// TRC6, TRC7, and TRC8 are emitted incrementally; TRC8 learns root schemas
/// online and writes append-only schema updates before the batches that use them.
pub fn encode_corpus_stream_to<I,W>(documents:I,sink:&mut W,batch_size:usize,shared_history:bool,schema_learning:bool,profile:&str)->Result<usize,String>
where I:IntoIterator<Item=Value>, W:Write {
    validate_profile(profile)?;let size=batch_size.max(1);
    if schema_learning && shared_history && profile!="best" && profile!="ultra" {
        return encode_schema_stream_to(documents,size,profile,sink);
    }
    if shared_history&&profile!="best"&&profile!="ultra" {
        sink.write_all(CORPUS_V7).map_err(|e|e.to_string())?;
        let mut encoder=zstd::stream::Encoder::new(sink,if profile=="fast"{1}else{3}).map_err(|e|e.to_string())?;
        let initial_capacity=size.min(512);
        let mut batch=Vec::with_capacity(initial_capacity);let mut count=0usize;
        for doc in documents {batch.push(doc);if batch.len()==size{
            let json=compact_json(&Value::Array(std::mem::take(&mut batch)))?;
            write_blob_to(&json,&mut encoder)?;batch=Vec::with_capacity(initial_capacity);count+=size;
        }}
        if !batch.is_empty(){count+=batch.len();let json=compact_json(&Value::Array(batch))?;write_blob_to(&json,&mut encoder)?;}
        encoder.finish().map_err(|e|e.to_string())?;Ok(count)
    }else{
        sink.write_all(CORPUS_V6).map_err(|e|e.to_string())?;
        let initial_capacity=size.min(512);
        let mut batch=Vec::with_capacity(initial_capacity);let mut count=0usize;
        for doc in documents {batch.push(doc);if batch.len()==size{
            let payload=encode_bytes(&Value::Array(std::mem::take(&mut batch)),profile)?;
            write_blob_to(&payload,sink)?;batch=Vec::with_capacity(initial_capacity);count+=size;
        }}
        if !batch.is_empty(){count+=batch.len();let payload=encode_bytes(&Value::Array(batch),profile)?;write_blob_to(&payload,sink)?;}
        write_uvarint(0,sink)?;Ok(count)
    }
}

/// Options matching the Python v29 `encode_corpus_stream` defaults.
/// `None` means automatic selection; `Some(0)` workers explicitly disables
/// parallel encoding; an absent schema-learning flag keeps the fast TRC6/TRC7
/// strategy rather than enabling the more CPU-intensive TRC8 path.
#[derive(Clone,Debug,Default)]
pub struct StreamOptions {
    pub batch_size: Option<usize>,
    pub workers: Option<usize>,
    pub shared_history: Option<bool>,
    pub schema_learning: Option<bool>,
}
fn json_batch_bytes(batch:&[Value])->Result<Vec<u8>,String>{
    compact_json(&Value::Array(batch.to_vec()))
}
fn encode_batches_threads(batches:Vec<Vec<Value>>,profile:&str)->Vec<(usize,Result<Vec<u8>,String>)>{
    thread::scope(|scope|{
        let handles:Vec<_>=batches.into_iter().map(|batch|scope.spawn(move ||{let n=batch.len();(n,encode_bytes(&Value::Array(batch),profile))})).collect();
        handles.into_iter().map(|h|h.join().unwrap_or_else(|_|(0,Err("TERSE batch worker panicked".into())))).collect()
    })
}

struct ProcessBatchWorker{child:Child,input:Option<ChildStdin>,output:ChildStdout}
struct ProcessBatchPool{workers:Vec<ProcessBatchWorker>}
fn reserve_worker_slots<T>(count:usize)->Result<Vec<T>,String>{
    let mut slots=Vec::new();
    slots.try_reserve_exact(count).map_err(|e|format!("invalid process worker count: {e}"))?;
    Ok(slots)
}
impl ProcessBatchPool{
    fn new(count:usize,profile:&str)->Result<Option<Self>,String>{
        if count<=1{return Ok(None);}
        #[cfg(test)] { let _=(count,profile); return Ok(None); }
        #[cfg(not(test))] {
            let executable=if let Some(path)=env::var_os("TERSE_WORKER_EXECUTABLE"){std::path::PathBuf::from(path)}else{env::current_exe().map_err(|e|e.to_string())?};
            let stem=executable.file_stem().and_then(|x|x.to_str()).unwrap_or("");
            if env::var_os("TERSE_WORKER_EXECUTABLE").is_none()&&!stem.starts_with("terse") { return Ok(None); }
            let mut workers: Vec<ProcessBatchWorker>=reserve_worker_slots(count)?;
            for _ in 0..count{
                let spawned=Command::new(&executable).arg("__terse_worker_encode_batches").arg(profile)
                    .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn();
                let mut child=match spawned{Ok(child)=>child,Err(e)=>{
                    for worker in &mut workers { worker.input.take(); let _=worker.child.wait(); }
                    return Err(format!("cannot start TERSE process worker: {e}"));
                }};
                let input=match child.stdin.take(){Some(x)=>x,None=>{
                    let _=child.kill();let _=child.wait();
                    for worker in &mut workers { worker.input.take(); let _=worker.child.wait(); }
                    return Err("process worker stdin was not piped".into());
                }};
                let output=match child.stdout.take(){Some(x)=>x,None=>{
                    drop(input);let _=child.kill();let _=child.wait();
                    for worker in &mut workers { worker.input.take(); let _=worker.child.wait(); }
                    return Err("process worker stdout was not piped".into());
                }};
                workers.push(ProcessBatchWorker{child,input:Some(input),output});
            }
            Ok(Some(Self{workers}))
        }
    }
    fn encode_batches(&mut self,batches:Vec<Vec<Value>>)->Result<Vec<(usize,Result<Vec<u8>,String>)>,String>{
        if batches.len()>self.workers.len(){return Err("too many batches for process worker pool".into());}
        let mut counts=Vec::with_capacity(batches.len());
        for (worker,batch) in self.workers.iter_mut().zip(batches.iter()){
            let count=batch.len();
            let raw=compact_json(&Value::Array(batch.clone()))?;
            let input=worker.input.as_mut().ok_or("process worker is closed")?;
            write_blob_to(&raw,input)?;input.flush().map_err(|e|e.to_string())?;
            counts.push(count);
        }
        let mut out=Vec::with_capacity(batches.len());
        for (worker,count) in self.workers.iter_mut().zip(counts){
            let response=read_blob_reader(&mut worker.output,false)?.ok_or("process worker returned no response")?;
            if response.is_empty(){return Err("empty response from TERSE process worker".into());}
            if response[0]==0{out.push((count,Ok(response[1..].to_vec())));}
            else{out.push((count,Err(String::from_utf8_lossy(&response[1..]).into_owned())));}
        }
        Ok(out)
    }
}
impl Drop for ProcessBatchPool{
    fn drop(&mut self){
        for worker in &mut self.workers{worker.input.take();}
        // On an error, a worker may be blocked writing a response that the
        // caller never reached. Kill workers before waiting to avoid cleanup
        // deadlocking on an unread pipe.
        for worker in &mut self.workers{let _=worker.child.kill();}
        for worker in &mut self.workers{let _=worker.child.wait();}
    }
}
fn process_batch_worker(profile:&str)->Result<(),String>{
    validate_profile(profile)?;
    let stdin=std::io::stdin();let stdout=std::io::stdout();let mut input=stdin.lock();let mut output=stdout.lock();
    while let Some(raw)=read_blob_reader(&mut input,true)?{
        let response=(||->Result<Vec<u8>,String>{
            let value:Value=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
            if !value.is_array(){return Err("worker input must be a JSON array".into());}
            encode_bytes(&value,profile)
        })();
        let mut framed=Vec::new();
        match response{Ok(bytes)=>{framed.push(0);framed.extend_from_slice(&bytes);},Err(e)=>{framed.push(1);framed.extend_from_slice(e.as_bytes());}}
        write_blob_to(&framed,&mut output)?;output.flush().map_err(|e|e.to_string())?;
    }
    Ok(())
}

fn encode_v6_sampled_to<I,W>(sample:Vec<Value>,mut iter:I,sink:&mut W,profile:&str,batch_size:Option<usize>,workers:Option<usize>,total_hint:Option<usize>,row_table:bool,key_count:usize,avg_json:f64,sample_json_size:usize)->Result<usize,String>
where I:Iterator<Item=Value>,W:Write {
    if batch_size==Some(0){return Err("batch_size must be positive or automatic".into());}
    let sample_count=sample.len();
    let mut pending:VecDeque<Value>=sample.into();let mut current=batch_size.unwrap_or_else(||auto_stream_batch_size(profile,row_table,key_count,avg_json,None));
    sink.write_all(CORPUS_V6).map_err(|e|e.to_string())?;let mut total=0usize;
    let first=take_stream_batch(&mut pending,&mut iter,current);
    if first.is_empty(){write_uvarint(0,sink)?;return Ok(0);}
    let first_payload=encode_bytes(&Value::Array(first.clone()),profile)?;
    write_blob_to(&first_payload,sink)?;total+=first.len();
    let mut ema=first_payload.len() as f64/first.len().max(1) as f64;
    if batch_size.is_none(){current=auto_stream_batch_size(profile,row_table,key_count,avg_json,Some(ema));}
    let auto_workers=workers.is_none();
    let mut effective=workers.unwrap_or(0);
    if auto_workers&&!row_table {
        let cpu=thread::available_parallelism().map(|x|x.get()).unwrap_or(1);
        let estimated=total_hint.map(|n|sample_json_size as f64/sample_count.max(1) as f64*n as f64);
        if total_hint.unwrap_or(0)>=4096&&estimated.unwrap_or(0.0)>=4.0*1024.0*1024.0&&cpu>=2{effective=cpu.min(4);}
    }
    if effective<=1{effective=0;}
    // The standalone `terse` executable uses persistent worker processes, as
    // Python v29 uses a ProcessPoolExecutor. Embedded callers whose executable
    // is not this CLI, and unit-test harnesses, transparently use scoped threads.
    let mut process_pool=if effective>1{ProcessBatchPool::new(effective,profile)?}else{None};
    loop {
        let mut batches=Vec::<Vec<Value>>::new();
        if effective>1 {for _ in 0..effective{let b=take_stream_batch(&mut pending,&mut iter,current);if b.is_empty(){break;}batches.push(b);}}
        else {let b=take_stream_batch(&mut pending,&mut iter,current);if !b.is_empty(){batches.push(b);}}
        if batches.is_empty(){break;}
        let payloads:Vec<(usize,Result<Vec<u8>,String>)>=if effective>1 {
            if let Some(pool)=process_pool.as_mut(){pool.encode_batches(batches)?}
            else {encode_batches_threads(batches,profile)}
        }else{batches.into_iter().map(|batch|{let n=batch.len();(n,encode_bytes(&Value::Array(batch),profile))}).collect()};
        for (n,payload) in payloads {let payload=payload?;write_blob_to(&payload,sink)?;total+=n;let measured=payload.len() as f64/n.max(1) as f64;ema=0.65*ema+0.35*measured;if batch_size.is_none(){let proposed=auto_stream_batch_size(profile,row_table,key_count,avg_json,Some(ema));current=(current/2).max((current*2).min(proposed));}}
    }
    write_uvarint(0,sink)?;Ok(total)
}
fn encode_v7_sampled_to<I,W>(sample:Vec<Value>,mut iter:I,sink:&mut W,profile:&str,batch_size:Option<usize>,workers:Option<usize>,total_hint:Option<usize>,row_table:bool,key_count:usize,avg_json:f64,sample_raw:Vec<u8>,auto_select:bool)->Result<usize,String>
where I:Iterator<Item=Value>,W:Write {
    if batch_size==Some(0){return Err("batch_size must be positive or automatic".into());}
    if row_table {return encode_v6_sampled_to(sample,iter,sink,profile,batch_size,workers,total_hint,true,key_count,avg_json,sample_raw.len());}
    let mut window_log: Option<u32> = None;
    if auto_select {
        let compressed=zstd::stream::encode_all(Cursor::new(&sample_raw),1).map_err(|e|e.to_string())?;
        let ratio=compressed.len() as f64/sample_raw.len().max(1) as f64;
        if ratio<=0.45 { window_log=Some(if profile=="fast"{18}else{20}); }
        if ratio>=0.60 {
            // v29 deliberately disables automatic process parallelism on this
            // incompressible-data fallback; only an explicit worker count is
            // retained. The ordinary TRC6 selector still auto-scales workers.
            let fallback_workers=if workers.is_none(){Some(0)}else{workers};
            return encode_v6_sampled_to(sample,iter,sink,profile,batch_size,fallback_workers,total_hint,false,key_count,avg_json,sample_raw.len());
        }
    }
    let sample_count=sample.len();
    let mut pending:VecDeque<Value>=sample.into();let mut current=batch_size.unwrap_or_else(||auto_stream_batch_size(profile,false,key_count,avg_json,None));
    sink.write_all(CORPUS_V7).map_err(|e|e.to_string())?;
    let counter=CountingWriter::new(sink);let mut writer=zstd::stream::Encoder::new(counter,if profile=="fast"{1}else{3}).map_err(|e|e.to_string())?;
    if let Some(log)=window_log { writer.window_log(log).map_err(|e|format!("cannot set Zstandard window log: {e}"))?; }
    let mut total=0usize;let mut group_start=0usize;let mut group_docs=0usize;let mut group_batches=0usize;let mut group_raw=0usize;
    let mut ema=sample_raw.len() as f64/sample_count.max(1) as f64;
    loop {
        let batch=take_stream_batch(&mut pending,&mut iter,current);if batch.is_empty(){break;}
        let raw=json_batch_bytes(&batch)?;let raw_size=raw.len();
        if group_docs==0{group_start=writer.get_ref().written;}
        // v29 counts the length-prefix as part of each logical TRC7 record
        // when deciding when to flush the persistent Zstandard frame.
        write_blob_to(&raw,&mut writer)?;total+=batch.len();group_docs+=batch.len();group_batches+=1;
        group_raw+=uvarint_len(raw_size as u128)+raw_size;
        if group_batches>=4||group_raw>=256*1024 {
            writer.flush().map_err(|e|e.to_string())?;let compressed=writer.get_ref().written.saturating_sub(group_start);let measured=compressed as f64/group_docs.max(1) as f64;ema=0.65*ema+0.35*measured;
            if batch_size.is_none(){let proposed=auto_stream_batch_size(profile,false,key_count,avg_json,Some(ema));current=(current/2).max((current*2).min(proposed));}
            group_start=writer.get_ref().written;group_docs=0;group_batches=0;group_raw=0;
        }
    }
    if group_docs>0{writer.flush().map_err(|e|e.to_string())?;}
    let counter=writer.finish().map_err(|e|e.to_string())?;counter.inner.flush().map_err(|e|e.to_string())?;Ok(total)
}

/// High-level streaming API implementing v29's automatic strategy selection.
/// Sized iterators enable conservative automatic worker selection. The
/// standalone CLI uses persistent child processes; embedded callers use
/// scoped threads unless a TERSE worker executable is configured.
pub fn encode_corpus_stream_with_options_to<I,W>(documents:I,sink:&mut W,profile:&str,options:StreamOptions)->Result<usize,String>
where I:IntoIterator<Item=Value>,W:Write {
    validate_profile(profile)?;
    if matches!(options.batch_size,Some(0)){return Err("batch_size must be positive or automatic".into());}
    if matches!(options.workers,Some(0)){} // zero is a valid serial override
    let mut iter=documents.into_iter();
    let (lower,upper)=iter.size_hint();let total_hint=if upper==Some(lower){Some(lower)}else{None};
    let mut sample=Vec::new();for _ in 0..32{if let Some(v)=iter.next(){sample.push(v);}else{break;}}
    if sample.is_empty(){
        // Python v29 emits an empty TRC8 frame for an explicit schema-learning
        // request. Other empty configurations collapse to the zero-frame TRC6
        // representation (including the TRC7 selector's empty fallback).
        let use_schema=options.schema_learning.unwrap_or(false)
            && profile!="best"
            && profile!="ultra"
            && options.shared_history!=Some(false)
            && !options.workers.map(|n|n>1).unwrap_or(false);
        if use_schema {
            sink.write_all(CORPUS_V8).map_err(|e|e.to_string())?;
            let writer=zstd::stream::Encoder::new(sink,if profile=="fast"{1}else{3}).map_err(|e|e.to_string())?;
            writer.finish().map_err(|e|e.to_string())?;
        } else {
            sink.write_all(CORPUS_V6).map_err(|e|e.to_string())?;
            write_uvarint(0,sink)?;
        }
        return Ok(0);
    }
    let sample_raw=json_batch_bytes(&sample)?;let sample_size=sample_raw.len();
    let (row_table,key_count,avg_json)=stream_sample_stats(&sample,&sample_raw);
    let workers=options.workers;
    let shared=options.shared_history;
    let schema=options.schema_learning.unwrap_or(false);
    if profile=="best"||profile=="ultra"||shared==Some(false)||workers.map(|n|n>1).unwrap_or(false){
        return encode_v6_sampled_to(sample,iter,sink,profile,options.batch_size,workers,total_hint,row_table,key_count,avg_json,sample_size);
    }
    if schema {
        // Explicit TRC8 request; it keeps the source's CPU-heavy opt-in policy.
        // The first sample is replayed so schema learning sees the whole stream.
        let replay=sample.into_iter().chain(iter);
        return encode_schema_stream_auto_to(replay,options.batch_size,profile,sink);
    }
    if shared==Some(true){
        return encode_v7_sampled_to(sample,iter,sink,profile,options.batch_size,workers,total_hint,row_table,key_count,avg_json,sample_raw,false);
    }
    // Python's automatic selector uses TRC7 only for sufficiently large,
    // sized inputs with automatic batch/worker settings; otherwise TRC6.
    let auto_eligible=total_hint.map(|n|n>=1024).unwrap_or(false)&&options.batch_size.is_none()&&workers.is_none();
    if auto_eligible {
        encode_v7_sampled_to(sample,iter,sink,profile,options.batch_size,workers,total_hint,row_table,key_count,avg_json,sample_raw,true)
    } else {
        encode_v6_sampled_to(sample,iter,sink,profile,options.batch_size,workers,total_hint,row_table,key_count,avg_json,sample_size)
    }
}
pub fn encode_corpus_stream_with_options<I>(documents:I,profile:&str,options:StreamOptions)->Result<Vec<u8>,String>
where I:IntoIterator<Item=Value>{let mut out=Vec::new();encode_corpus_stream_with_options_to(documents,&mut out,profile,options)?;Ok(out)}

/// Decode TRC6–TRC8 batches and return documents in archive order.
/// The returned Vec is materialized; use decode_corpus_stream_to for callbacks.
fn read_uvarint_reader<R:Read>(reader:&mut R,allow_eof:bool)->Result<Option<u128>,String>{
    let mut first=[0u8;1];match reader.read(&mut first){Ok(0) if allow_eof=>return Ok(None),Ok(0)=>return Err("truncated stream varint".into()),Ok(_)=>{},Err(e)=>return Err(e.to_string())}
    let mut value=(first[0]&0x7f) as u128;if first[0]&0x80==0{return Ok(Some(value));}
    let mut shift=7u32;
    // Python v29's framing varints are deliberately capped at ten bytes.
    // General TERSE integer payloads use the separate arbitrary-precision
    // varint reader; archive record lengths remain bounded framing metadata.
    for _ in 1..10 {
        let mut b=[0u8;1];reader.read_exact(&mut b).map_err(|_|"truncated stream varint")?;
        value|=((b[0]&0x7f) as u128)<<shift;
        if b[0]&0x80==0{return Ok(Some(value));}
        shift+=7;
    }
    Err("stream frame length varint is too large".into())
}
fn read_blob_reader<R:Read>(reader:&mut R,allow_eof:bool)->Result<Option<Vec<u8>>,String>{
    let n=match read_uvarint_reader(reader,allow_eof)?{Some(n)=>n,None=>return Ok(None)};
    let n=usize::try_from(n).map_err(|_|"stream record is too large")?;if n>(1usize<<31){return Err("stream record is unreasonably large".into());}
    let mut out=vec![0u8;n];reader.read_exact(&mut out).map_err(|_|"truncated stream record")?;Ok(Some(out))
}
/// Incrementally decode TRC6/TRC7/TRC8 and deliver documents to a callback.
/// At most one compressed batch/record plus its decoded JSON tree is buffered.
pub fn decode_corpus_stream_to<R,F>(mut source:R,mut on_document:F)->Result<usize,String>
where R:Read,F:FnMut(Value)->Result<(),String>{
    let mut magic=[0u8;4];source.read_exact(&mut magic).map_err(|_|"truncated TERSE corpus header")?;let mut count=0usize;
    if &magic==CORPUS_V6{
        loop{let size=usize::try_from(read_uvarint_reader(&mut source,false)?.ok_or("missing TRC6 terminator")?).map_err(|_|"TRC6 frame too large")?;if size==0{break;}if size>(1usize<<31){return Err("TRC6 frame is unreasonably large".into());}
            let mut frame=vec![0u8;size];source.read_exact(&mut frame).map_err(|_|"truncated TRC6 frame")?;let batch=decode_bytes(&frame)?;let docs=batch.as_array().ok_or("TRC6 frame is not a JSON list")?;for doc in docs{on_document(doc.clone())?;count+=1;}}
        let mut extra=[0u8;1];if source.read(&mut extra).map_err(|e|e.to_string())?!=0{return Err("trailing bytes after TRC6 archive".into());}return Ok(count);
    }
    if &magic==CORPUS_V7{
        let mut decoder=zstd::stream::read::Decoder::new(source).map_err(|e|e.to_string())?.single_frame();
        while let Some(batch_bytes)=read_blob_reader(&mut decoder,true)?{let batch:Value=serde_json::from_slice(&batch_bytes).map_err(|e|format!("invalid TRC7 JSON batch: {e}"))?;let docs=batch.as_array().ok_or("TRC7 batch does not contain a JSON list")?;for doc in docs{on_document(doc.clone())?;count+=1;}}
        let mut trailing=decoder.finish();let mut extra=[0u8;1];if trailing.read(&mut extra).map_err(|e|e.to_string())?!=0{return Err("trailing bytes after TRC7 Zstandard frame".into());}
        return Ok(count);
    }
    if &magic==CORPUS_V8{
        let mut decoder=zstd::stream::read::Decoder::new(source).map_err(|e|e.to_string())?.single_frame();let mut schemas=Vec::<Vec<String>>::new();let mut schema_ids=HashSet::<Vec<String>>::new();
        while let Some(record)=read_blob_reader(&mut decoder,true)?{
            if record.is_empty(){return Err("empty TRC8 logical record".into());}
            let mut p=1usize;match record[0]{
                0=>{let additions=decode_schema_table(&record,&mut p)?;if p!=record.len(){return Err("trailing bytes in TRC8 schema update".into());}if schemas.len()+additions.len()>4096{return Err("TRC8 schema table is too large".into());}
                    for schema in additions{if !schema_ids.insert(schema.clone()){return Err("duplicate TRC8 schema update".into());}schemas.push(schema);}},
                1=>{let body=read_blob(&record,&mut p)?;if p!=record.len(){return Err("trailing bytes in TRC8 batch record".into());}
                    let wrapped:Value=serde_json::from_slice(body).map_err(|e|format!("invalid TRC8 JSON batch: {e}"))?;let segments=wrapped.as_array().ok_or("TRC8 batch does not contain an array")?;
                    for segment in segments{let pair=segment.as_array().ok_or("invalid TRC8 schema segment")?;if pair.len()!=2{return Err("invalid TRC8 schema segment width".into());}
                        let sid=pair[0].as_i64().ok_or("invalid TRC8 schema ID")?;let values=pair[1].as_array().ok_or("invalid TRC8 schema segment values")?;
                        if sid==-1{for v in values{on_document(v.clone())?;count+=1;}}
                        else if sid<0{return Err("invalid negative TRC8 schema reference".into());}
                        else{let schema=schemas.get(sid as usize).ok_or("invalid TRC8 schema reference")?;for row in values{let cells=row.as_array().ok_or("invalid TRC8 schema row")?;if cells.len()!=schema.len(){return Err("TRC8 schema value count mismatch".into());}let mut object=Map::new();for(k,v)in schema.iter().zip(cells){object.insert(k.clone(),v.clone());}on_document(Value::Object(object))?;count+=1;}}
                    }
                },
                kind=>return Err(format!("unknown TRC8 logical record type: {kind}")),
            }
        }
        let mut trailing=decoder.finish();let mut extra=[0u8;1];if trailing.read(&mut extra).map_err(|e|e.to_string())?!=0{return Err("trailing bytes after TRC8 Zstandard frame".into());}
        return Ok(count);
    }
    Err("not a TERSE streaming corpus (TRC6/TRC7/TRC8) archive".into())
}
/// Materializing convenience wrapper around the incremental corpus decoder.
pub fn iter_decode_corpus(data:&[u8])->Result<Vec<Value>,String>{
    let mut docs=Vec::new();decode_corpus_stream_to(Cursor::new(data),|doc|{docs.push(doc);Ok(())})?;Ok(docs)
}

// CLI helpers and self-test. Streaming APIs accept arbitrary iterators and
// binary sinks; worker subprocesses are managed by the standalone CLI.
fn canon(v:&Value)->String{
    fn put(value:&Value,out:&mut String) {
        match value {
            Value::Null=>out.push_str("null"),
            Value::Bool(value)=>out.push_str(if *value {"true"} else {"false"}),
            Value::Number(number) if is_integer_number(number)=>{
                out.push_str("integer:");
                out.push_str(&canonical_integer_text(number).unwrap_or_else(|_|number.to_string()));
                out.push(';');
            }
            Value::Number(number)=>{
                out.push_str("float:");
                if let Some(value)=number.as_f64() { out.push_str(&format!("{:016x}",value.to_bits())); }
                else { out.push_str(&number.to_string()); }
                out.push(';');
            }
            Value::String(value)=>{
                out.push_str(&serde_json::to_string(value).unwrap_or_default());
                out.push(';');
            }
            Value::Array(items)=>{
                out.push('[');
                for item in items { put(item,out); }
                out.push(']');
            }
            Value::Object(object)=>{
                let mut keys:Vec<&String>=object.keys().collect();
                keys.sort();
                out.push('{');
                for key in keys {
                    out.push_str(&serde_json::to_string(key).unwrap_or_default());
                    out.push(':');
                    if let Some(child)=object.get(key) { put(child,out); }
                }
                out.push('}');
            }
        }
    }
    let mut out=String::new();
    put(v,&mut out);
    out
}
fn self_test()->Result<(),String>{
    // v29's best profile tries every codec even for short payloads, while
    // fast/adaptive skip the compression setup below 128 bytes.
    let short_payload=vec![b'x';64];
    if compression_candidates(&short_payload,"best")?.len()<=1
        || compression_candidates(&short_payload,"fast")?.len()!=1
        || compression_candidates(&short_payload,"adaptive")?.len()!=1
        || compression_candidates(&short_payload,"ultra")?.len()!=1 {
        return Err("short-payload compression profile selection differs from v29".into());
    }
    let repetitive=vec![b'x';4096];
    if !compression_candidates(&repetitive,"ultra")?.iter().any(|(codec,_)|*codec==5||*codec==9){
        return Err("ultra profile did not select a fast compressed codec".into());
    }
    for (value, expected) in [(1.0,"1.0"),(-0.0,"-0.0"),(1e-5,"1e-05"),(1e-4,"0.0001"),(1e16,"1e+16"),(1e15,"1000000000000000.0")] {
        if python_float_repr_raw(value)? != expected { return Err(format!("Python float repr mismatch for {value:?}: {}",python_float_repr_raw(value)?)); }
    }
    let unicode_probe=vec![
        Value::String("éééééééé".into()), Value::String("éééééééé".into()),
        Value::String("øøøøøøøø".into()), Value::String("øøøøøøøø".into()),
        Value::String("漢漢漢漢漢漢漢漢".into()), Value::String("漢漢漢漢漢漢漢漢".into()),
        Value::String("éééééééé".into()), Value::String("øøøøøøøø".into()),
    ];
    let unicode_cells:Vec<Cell>=unicode_probe.into_iter().map(Cell::Value).collect();
    let unicode_type=choose_string_type(&unicode_cells,"best");
    if unicode_type==MIXED { return Err("Unicode string planner failed".into()); }
    let shared_docs:Vec<Value>=(0..24).map(|i|{
        let mut row=Map::new();
        row.insert("left".into(),if i==0{Value::Null}else{Value::String(format!("label-{}",i%3))});
        if i!=1 { row.insert("right".into(),Value::String(format!("label-{}",(i+1)%3))); }
        Value::Object(row)
    }).collect();
    let shared_value=Value::Array(shared_docs.clone());
    let mut shared_encoder=Encoder::new("fast");
    shared_encoder.val(&shared_value)?;
    let shared_text=shared_encoder.out;
    // left has a null and right has an absent cell. Both Q columns must use
    // the table-wide mode (4), not independently inferred flag modes.
    if !shared_text.starts_with("<24;leftQrightQ:3;label-1^label-2^label-0^4") {
        return Err(format!("shared-dictionary global mode was not selected as expected: {}", &shared_text[..shared_text.len().min(96)]));
    }
    if canon(&shared_value)!=canon(&decode(&shared_text)?) {
        return Err("table-shared dictionary global null/absent flags failed".into());
    }
    let shared_ablation_text=with_feature_disabled("pack",||{
        with_feature_disabled("dict",||{
            let mut encoder=Encoder::new("fast");
            encoder.val(&shared_value)?;
            Ok::<String,String>(encoder.out)
        })
    })?;
    if !shared_ablation_text.starts_with("<24;leftQrightQ:") {
        return Err("table-shared Q dictionary incorrectly depends on dict/pack feature switches".into());
    }
    if canon(&shared_value)!=canon(&decode(&shared_ablation_text)?) {
        return Err("table-shared Q dictionary failed with dict/pack ablated".into());
    }
    let dictionary_probe=Value::Array(vec![Value::String("bravo".into()),Value::String("alpha".into()),Value::String("bravo".into()),Value::String("alpha".into())]);
    if train_string_dictionary(&[dictionary_probe]) != vec!["bravo".to_string(),"alpha".to_string()] { return Err("stable string-dictionary tie ordering failed".into()); }
    let scale_cells:Vec<Cell>=[Some(1.25),Some(2.5),None,Some(1.0),Some(3.75),Some(2.0),Some(0.5),Some(1.5)].iter().map(|item|match item{Some(x)=>Cell::Value(Value::Number(Number::from_f64(*x).unwrap())),None=>Cell::Value(Value::Null)}).collect();
    if choose_column_type(&scale_cells,"fast") != SCALED { return Err("nullable scaled-decimal planning failed".into()); }
    let tests=vec![serde_json::json!(null),serde_json::json!(true),serde_json::json!(-44),serde_json::json!(1.25),serde_json::json!("escape ~#^%é"),serde_json::json!([1,"x",false,null,[3,4],{"k":"v"}]),serde_json::json!([{"id":1,"name":"a"},{"id":2,"name":"b"},{"id":3,"name":"a"},{"id":4,"name":"b"},{"id":5,"name":"a"},{"id":6,"name":"b"},{"id":7,"name":"a"},{"id":8,"name":"b"}])];for v in tests{let t=encode_with_profile(&v,"best")?;let r=decode(&t)?;if canon(&v)!=canon(&r){return Err(format!("text roundtrip failed: {t}"));}let b=encode_bytes(&v,"best")?;let r=decode_bytes(&b)?;if canon(&v)!=canon(&r){return Err("binary roundtrip failed".into());}}
    // For nested list columns v29 charges the two column type markers to the
    // packed ARRAY parts, and brackets only to the generic representation.
    let empty_arrays=Value::Array((0..8).map(|_|serde_json::json!({"items":[]})).collect());
    let mut array_probe=Encoder::new("fast");array_probe.val(&empty_arrays)?;
    if !array_probe.out.contains("items[:") { return Err(format!("nested-array planner did not select the v29 ARRAY column: {}",array_probe.out)); }
    if canon(&empty_arrays)!=canon(&decode(&array_probe.out)?){return Err("nested-array column roundtrip failed".into());}
    for (value,expected) in [(8.0,8usize),(8.49,8usize),(8.5,8usize),(12.0,8usize),(12.01,16usize),(15.0,16usize),(511.9,512usize)] {
        if nearest_power_of_two(value,8,512)!=expected{return Err(format!("batch-size power-of-two rounding mismatch for {value}"));}
    }
    let docs=vec![serde_json::json!({"id":1,"name":"a"}),serde_json::json!({"id":2,"name":"a"}),serde_json::json!({"id":3,"name":"b"})];let c=encode_corpus(&docs,"adaptive")?;if canon(&Value::Array(docs.clone()))!=canon(&Value::Array(decode_corpus(&c)?)){return Err("corpus roundtrip failed".into());}let m=train_corpus_model(&docs,"fast")?;for d in &docs{let e=encode_with_model(d,&m,"fast")?;if canon(d)!=canon(&decode_with_model(&e,&m)?){return Err("model roundtrip failed".into());}}let stream=encode_corpus_stream(&docs,2,true,false,"fast")?;if canon(&Value::Array(docs.clone()))!=canon(&Value::Array(iter_decode_corpus(&stream)?)){return Err("stream roundtrip failed".into());}let stream8=encode_corpus_stream(&docs,2,true,true,"fast")?;if canon(&Value::Array(docs.clone()))!=canon(&Value::Array(iter_decode_corpus(&stream8)?)){return Err("TRC8 roundtrip failed".into());}let mut corrupt7=stream.clone();corrupt7.push(0);if decode_corpus_stream_to(Cursor::new(corrupt7),|_|Ok(())).is_ok(){return Err("TRC7 trailing-byte validation failed".into());}let mut corrupt8=stream8.clone();corrupt8.push(0);if decode_corpus_stream_to(Cursor::new(corrupt8),|_|Ok(())).is_ok(){return Err("TRC8 trailing-byte validation failed".into());}let mut sink=Vec::new();let count=encode_corpus_stream_to(docs.clone(),&mut sink,2,false,false,"fast")?;if count!=docs.len()||canon(&Value::Array(docs.clone()))!=canon(&Value::Array(iter_decode_corpus(&sink)?)){return Err("stream sink roundtrip failed".into());}
    for archive in [&stream,&stream8] {let mut streamed=Vec::new();let count=decode_corpus_stream_to(Cursor::new(archive),|v|{streamed.push(v);Ok(())})?;if count!=docs.len()||canon(&Value::Array(docs.clone()))!=canon(&Value::Array(streamed)){return Err("stream callback decoder failed".into());}}
    let stream6=encode_corpus_stream(&docs,2,false,false,"fast")?;let mut streamed6=Vec::new();let count6=decode_corpus_stream_to(Cursor::new(&stream6),|v|{streamed6.push(v);Ok(())})?;if count6!=docs.len()||canon(&Value::Array(docs.clone()))!=canon(&Value::Array(streamed6)){return Err("TRC6 callback decoder failed".into());}
    let wide:Value=serde_json::from_str(r#"{"a":12345678901234567890123456789012345678901234567890,"b":[-98765432109876543210987654321098765432109876543210]}"#).map_err(|e|e.to_string())?;
    let text=encode_with_profile(&wide,"best")?;if canon(&wide)!=canon(&decode(&text)?){return Err("arbitrary-precision text roundtrip failed".into());}
    let base=BigInt::from(10u8).pow(120);
    let offsets=[0i64,4,0,0,7,15,1,2,5];
    let mut big_rows=Vec::new();
    for (i,offset) in offsets.iter().enumerate(){let mut row=Map::new();if i==2{row.insert("v".into(),Value::Null);}else if i!=3{let num=&base+BigInt::from(*offset);row.insert("v".into(),Value::Number(big_number(&num)?));}big_rows.push(Value::Object(row));}
    let big_table=Value::Array(big_rows);
    let big_table_encoded=encode_with_profile(&big_table,"best")?;
    if canon(&big_table)!=canon(&decode(&big_table_encoded)?){return Err("arbitrary-precision ranged-column roundtrip failed".into());}

    let schema_docs:Vec<Value>=(0..32).map(|i|serde_json::json!({"a":i,"b":"repeated","c":i*2})).collect();
    let dictionary=train_string_dictionary(&schema_docs);let ids=string_ids(&dictionary);let schemas=train_schemas(&schema_docs,&ids);let (int_values,float_values)=train_scalar_tables(&schema_docs);
    let int_ids:HashMap<BigInt,usize>=int_values.iter().cloned().enumerate().map(|(i,v)|(v,i)).collect();let float_ids:HashMap<u64,usize>=float_values.iter().enumerate().map(|(i,v)|(*v,i)).collect();
    let partial=serde_json::json!({"a":7,"c":14});let mut partial_bytes=Vec::new();encode_tree_scalar(&partial,&ids,&schemas,&int_ids,&float_ids,&mut partial_bytes)?;
    if partial_bytes.first()!=Some(&13) { return Err("TRC5 partial-schema tag 13 was not selected".into()); }
    if canon(&partial)!=canon(&decode_tree_scalar(&partial_bytes,&dictionary,&schemas,&int_values,&float_values)?){return Err("TRC5 partial-schema roundtrip failed".into());}
    let binary=encode_bytes(&wide,"best")?;if canon(&wide)!=canon(&decode_bytes(&binary)?){return Err("arbitrary-precision binary roundtrip failed".into());}
    let wide_docs=vec![wide.clone()];let archive=encode_corpus(&wide_docs,"best")?;if canon(&Value::Array(wide_docs.clone()))!=canon(&Value::Array(decode_corpus(&archive)?)){return Err("arbitrary-precision corpus roundtrip failed".into());}
    let wide_dict=train_string_dictionary(&wide_docs);
    let predicted_raw=encode_predicted_corpus(&wide_docs,&wide_dict)?;
    let (predicted_codec,predicted_payload)=best_compressed(&predicted_raw,"best")?;
    let mut predicted_archive=CORPUS_V2.to_vec();predicted_archive.push(predicted_codec);predicted_archive.extend(predicted_payload);
    if canon(&Value::Array(wide_docs.clone()))!=canon(&Value::Array(decode_corpus(&predicted_archive)?)){return Err("arbitrary-precision TRC2 prediction roundtrip failed".into());}
    let scalar_archive=encode_scalar_corpus(&wide_docs,"best")?;
    if canon(&Value::Array(wide_docs.clone()))!=canon(&Value::Array(decode_corpus(&scalar_archive)?)){return Err("arbitrary-precision TRC5 scalar roundtrip failed".into());}
    let mut related_wide_docs=Vec::new();
    for i in 0..48i64 {
        let big_num=format!("{}{}", "9".repeat(55), i);
        let json=format!(r#"{{"source":{},"target":{},"wide":{}}}"#,i,3*i+7,big_num);
        related_wide_docs.push(serde_json::from_str::<Value>(&json).map_err(|e|e.to_string())?);
    }
    let related_raw=encode_related_corpus(&related_wide_docs,&train_string_dictionary(&related_wide_docs))?;
    let (related_codec,related_payload)=best_compressed(&related_raw,"best")?;
    let mut related_archive=CORPUS_V3.to_vec();related_archive.push(related_codec);related_archive.extend(related_payload);
    if canon(&Value::Array(related_wide_docs.clone()))!=canon(&Value::Array(decode_corpus(&related_archive)?)){return Err("arbitrary-precision TRC3 relationship roundtrip failed".into());}
    let wide_model=train_corpus_model(&wide_docs,"fast")?;let wide_encoded=encode_with_model(&wide,&wide_model,"fast")?;if canon(&wide)!=canon(&decode_with_model(&wide_encoded,&wide_model)?){return Err("arbitrary-precision model roundtrip failed".into());}
    // In the standalone CLI this exercises the persistent subprocess pool;
    // unit-test builds exercise the equivalent scoped-thread fallback.
    let worker_docs:Vec<Value>=(0..80).map(|i|serde_json::json!({"id":i,"payload":format!("process-worker-batch-{}",i%7)})).collect();
    let worker_options=StreamOptions{batch_size:Some(8),workers:Some(2),shared_history:Some(false),schema_learning:Some(false)};
    let worker_archive=encode_corpus_stream_with_options(worker_docs.iter().cloned(),"fast",worker_options)?;
    if canon(&Value::Array(worker_docs.clone()))!=canon(&Value::Array(iter_decode_corpus(&worker_archive)?)){return Err("parallel process-worker stream roundtrip failed".into());}
    Ok(())}


// ---------------------------------------------------------------------------
// Python-compatible MT19937 PRNG and deterministic demo-data commands.
// This mirrors random.Random(integer_seed), getrandbits, _randbelow, choice,
// randint, uniform, shuffle, and the CPython 3.11 sample selection algorithm.
struct PythonRandom {
    mt: [u32; 624],
    index: usize,
}
impl PythonRandom {
    fn new(seed: u64) -> Self {
        // CPython converts integer seeds to little-endian 32-bit words and
        // initializes MT19937 with init_by_array (rather than init_genrand).
        let mut key = vec![seed as u32];
        if seed >> 32 != 0 { key.push((seed >> 32) as u32); }
        Self::init_by_array(&key)
    }
    fn init_genrand(seed: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = seed;
        for i in 1..624 {
            mt[i] = 1812433253u32
                .wrapping_mul(mt[i-1] ^ (mt[i-1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, index: 624 }
    }
    fn init_by_array(key: &[u32]) -> Self {
        let mut rng = Self::init_genrand(19650218);
        let mut i = 1usize;
        let mut j = 0usize;
        let mut k = 624.max(key.len());
        while k > 0 {
            let x = rng.mt[i-1] ^ (rng.mt[i-1] >> 30);
            rng.mt[i] = (rng.mt[i] ^ x.wrapping_mul(1664525))
                .wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1; j += 1;
            if i >= 624 { rng.mt[0] = rng.mt[623]; i = 1; }
            if j >= key.len() { j = 0; }
            k -= 1;
        }
        k = 623;
        while k > 0 {
            let x = rng.mt[i-1] ^ (rng.mt[i-1] >> 30);
            rng.mt[i] = (rng.mt[i] ^ x.wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 { rng.mt[0] = rng.mt[623]; i = 1; }
            k -= 1;
        }
        rng.mt[0] = 0x80000000;
        rng.index = 624;
        rng
    }
    fn next_u32(&mut self) -> u32 {
        const MATRIX_A: u32 = 0x9908b0df;
        const UPPER_MASK: u32 = 0x80000000;
        const LOWER_MASK: u32 = 0x7fffffff;
        if self.index >= 624 {
            for kk in 0..(624-397) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk+1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk+397] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            for kk in (624-397)..623 {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk+1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk-(624-397)] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            let y = (self.mt[623] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[623] = self.mt[396] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }
    fn getrandbits(&mut self, k: u32) -> u128 {
        if k == 0 { return 0; }
        let mut value = 0u128;
        let mut produced = 0u32;
        while produced < k {
            let take = (k - produced).min(32);
            let mut word = self.next_u32();
            if take < 32 { word >>= 32 - take; }
            value |= (word as u128) << produced;
            produced += take;
        }
        value
    }
    fn randbelow(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let bits = usize::BITS - n.leading_zeros();
        loop {
            let v = self.getrandbits(bits) as usize;
            if v < n { return v; }
        }
    }
    fn randint(&mut self, a: i64, b: i64) -> i64 {
        a + self.randbelow((b - a + 1) as usize) as i64
    }
    fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as u64;
        let b = (self.next_u32() >> 6) as u64;
        ((a << 26) + b) as f64 / 9007199254740992.0
    }
    fn uniform(&mut self, a: f64, b: f64) -> f64 { a + (b-a) * self.random() }
    fn choice<'a,T>(&mut self, items: &'a [T]) -> &'a T { &items[self.randbelow(items.len())] }
    fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        if k > n { panic!("sample larger than population"); }
        let mut result = Vec::with_capacity(k);
        let mut setsize = 21usize;
        if k > 5 {
            let target = k.saturating_mul(3).max(1);
            let mut power = 1usize;
            while power < target { power = power.saturating_mul(4); }
            setsize = setsize.saturating_add(power);
        }
        if n <= setsize {
            let mut pool: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = self.randbelow(n-i);
                result.push(pool[j]);
                pool[j] = pool[n-i-1];
            }
        } else {
            let mut selected = HashSet::with_capacity(k);
            for _ in 0..k {
                let mut j = self.randbelow(n);
                while selected.contains(&j) { j = self.randbelow(n); }
                selected.insert(j);
                result.push(j);
            }
        }
        result
    }
}
fn py_round(value:f64, scale:f64)->f64 {
    // Formatting at decimal precision rounds the original binary float once,
    // avoiding the extra multiplication-rounding error in (value*scale).
    let digits=scale.log10().round().max(0.0) as usize;
    format!("{:.*}",digits,value).parse::<f64>().unwrap_or(value)
}
fn demo_data(path:&str)->Result<(),String>{
    let mut rng=PythonRandom::new(3);let tags=["red","blue","green","gold","gray"];
    let countries=["US","BR","DE","FR","JP","IN","MX","ES","IT","CA","UK","AU"];
    let cities=["Lima","Oslo","Kyoto","Cairo","Quito","Perth","Turin","Accra"];
    let roles=["admin","user","guest"];let statuses=["paid","shipped","returned"];let event_types=["view","click","buy","login","logout","err"];
    let mut ts=1_700_000_000i64;let mut users=Vec::new();
    for i in 0..2000{ts+=rng.randint(0,3600);users.push(serde_json::json!({"id":i,"name":format!("user{i}"),"email":format!("user{i}@example.com"),"role":rng.choice(&roles),"country":rng.choice(&countries),"active":rng.random()<0.5,"score":py_round(rng.random()*100.0,100.0),"signup":ts,"tags":[rng.choice(&tags),rng.choice(&tags)]}));}
    let mut orders=Vec::new();for i in 0..600{ts+=rng.randint(0,600);let mut items=Vec::new();let item_count=rng.randint(1,5) as usize;for _ in 0..item_count{items.push(serde_json::json!({"sku":format!("SKU-{:04}",rng.randint(0,199)),"qty":rng.randint(1,5),"price":py_round(rng.random()*50.0,100.0)}));}
        orders.push(serde_json::json!({"id":1000+i,"placed":ts,"customer":{"id":rng.randint(1,900),"city":rng.choice(&cities)},"status":rng.choice(&statuses),"items":items}));}
    let types=["view","click","buy","login","logout","err"];let errors=["timeout","denied","bad input: \"x\""];let uas=["ff","chrome","safari"];
    let mut events=Vec::new();for _ in 0..1500{ts+=rng.randint(0,30);let mut e=Map::new();e.insert("ts".into(),serde_json::json!(ts));e.insert("type".into(),serde_json::json!(rng.choice(&types)));
        if rng.random()<0.7{e.insert("user".into(),serde_json::json!(rng.randint(0,1999)));}
        if rng.random()<0.5{e.insert("duration".into(),serde_json::json!(py_round(rng.random()*9.0,1000.0)));}
        if rng.random()<0.1{e.insert("error".into(),serde_json::json!(rng.choice(&errors)));}
        if rng.random()<0.3{e.insert("meta".into(),serde_json::json!({"ip":format!("10.0.{}.{}",rng.randint(0,9),rng.randint(0,255)),"ua":rng.choice(&uas)}));}
        events.push(Value::Object(e));}
    let value=serde_json::json!({"users":users,"orders":orders,"events":events});
    let raw=serde_json::to_vec_pretty(&value).map_err(|e|e.to_string())?;fs::write(path,raw).map_err(|e|e.to_string())
}
fn demo_data2(path:&str)->Result<(),String>{
    let mut rng=PythonRandom::new(8);let services=["auth","billing","search","gateway","mailer","cron"];let levels=["info","info","info","info","info","info","info","info","warn","error"];
    let mut logs=Vec::new();let mut ts=1_700_000_000i64;
    for svc in services{for _ in 0..500{ts+=rng.randint(0,5);logs.push(serde_json::json!({"service":svc,"ts":ts,"level":rng.choice(&levels),"url":format!("https://api.example.com/v2/{svc}/items/{}/detail",rng.randint(0,99999)),"ms":rng.randint(1,900)}));}}
    let mut metrics=Vec::new();let mut temp=21.0f64;let mut hum=50i64;
    for i in 0..2000{temp=py_round(temp+rng.uniform(-0.3,0.3),10.0);hum=(hum+rng.randint(-2,2)).clamp(0,100);metrics.push(serde_json::json!({"t":1_700_000_000+60*i,"temp":temp,"humidity":hum,"door":rng.random()<0.1}));}
    let names=["Ana","Leo","Mia","Zoe","Kai","Eva","Noa","Rui"];let tagpool:Vec<String>=(0..20).map(|i|format!("tag{i}")).collect();let mut posts=Vec::new();
    for i in 0..800{let tag_count=rng.randint(0,4) as usize;let ids=rng.sample_indices(tagpool.len(),tag_count);let tags:Vec<String>=ids.into_iter().map(|j|tagpool[j].clone()).collect();let mut comments=Vec::new();for _ in 0..rng.randint(0,4){comments.push(serde_json::json!({"user":rng.choice(&names),"ts":1_700_000_000+rng.randint(0,1_000_000),"likes":rng.randint(0,40)}));}
        posts.push(serde_json::json!({"id":i,"author":{"id":rng.randint(1,60),"name":rng.choice(&names)},"tags":tags,"comments":comments}));}
    let value=serde_json::json!({"logs":logs,"metrics":metrics,"posts":posts});let raw=serde_json::to_vec_pretty(&value).map_err(|e|e.to_string())?;fs::write(path,raw).map_err(|e|e.to_string())
}
fn median_seconds(mut values:Vec<f64>)->f64{values.sort_by(|a,b|a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));values[values.len()/2]}
fn gzip_size(raw:&[u8])->Result<usize,String>{
    use flate2::write::GzEncoder as GzipEncoder;
    let mut encoder=GzipEncoder::new(Vec::new(),Compression::new(9));
    encoder.write_all(raw).map_err(|e|e.to_string())?;
    Ok(encoder.finish().map_err(|e|e.to_string())?.len())
}
fn benchmark_row(name:&str,text:&str)->Result<(),String>{
    let raw=text.as_bytes();let g=gzip_size(raw)?;let x=compress_one(3,raw,9)?.len();
    println!("  {name:<24}{:>9}{:>9}{:>9}",raw.len(),g,x);Ok(())
}
fn benchmark_one(label:&str,value:&Value,ablate:bool)->Result<(),String>{
    let mini=String::from_utf8(compact_json(value)?).map_err(|e|e.to_string())?;
    println!("\n{label}\n  {:<24}{:>9}{:>9}{:>9}","","raw","gzip-9","lzma");
    benchmark_row("JSON minified",&mini)?;
    let full=encode(value)?;
    if canon(&decode(&full)?)!=canon(value){return Err("TERSE text round-trip failed in benchmark".into());}
    benchmark_row("TERSE text",&full)?;
    if ablate {
        for name in ["dict","seq","delta","ranged","scale","pack","refs","flt","nest","affix","rle","sdelta","xorflt","gorilla","block","adapt_block"] {
            let encoded=with_feature_disabled(name,||encode(value))?;
            if canon(&decode(&encoded)?)!=canon(value){return Err(format!("ablation without {name} failed round-trip"));}
            benchmark_row(&format!("  v29 without {name}"),&encoded)?;
        }
    }
    Ok(())
}
fn benchmark_job<E, D>(
    name: &str,
    raw_size: usize,
    repeats: usize,
    expected: &Value,
    mut encoder: E,
    mut decoder: D,
) -> Result<(), String>
where
    E: FnMut(&str) -> Result<Vec<u8>, String>,
    D: FnMut(&[u8]) -> Result<Value, String>,
{
    let mut results = Vec::<(f64, Vec<u8>)>::new();
    for profile in ["ultra", "fast", "adaptive", "best"] {
        let mut encode_times = Vec::with_capacity(repeats);
        let mut stream = Vec::new();
        for _ in 0..repeats {
            let started = std::time::Instant::now();
            stream = encoder(profile)?;
            encode_times.push(started.elapsed().as_secs_f64());
        }
        let mut decode_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let started = std::time::Instant::now();
            let restored = decoder(&stream)?;
            decode_times.push(started.elapsed().as_secs_f64());
            if canon(&restored) != canon(expected) {
                return Err(format!("{name} {profile} profile failed round-trip"));
            }
        }
        let encode_seconds = median_seconds(encode_times);
        let decode_seconds = median_seconds(decode_times);
        let throughput = if encode_seconds > 0.0 {
            raw_size as f64 / encode_seconds / 1_048_576.0
        } else { f64::INFINITY };
        println!(
            "{name:8} {profile:4}: encode {:>9.3} ms ({:>8.2} MiB/s), decode {:>9.3} ms, size {:>10} bytes",
            encode_seconds * 1000.0,
            throughput,
            decode_seconds * 1000.0,
            stream.len()
        );
        results.push((encode_seconds, stream));
    }
    let ultra = &results[0];
    let fast = &results[1];
    let adaptive = &results[2];
    let best = &results[3];
    let ratio = if ultra.0 > 0.0 { fast.0 / ultra.0 } else { f64::INFINITY };
    println!(
        "         fast/ultra latency {:.2}x; ultra/fast/adaptive/best sizes {}/{}/{}/{}",
        ratio,
        ultra.1.len(),
        fast.1.len(),
        adaptive.1.len(),
        best.1.len()
    );
    Ok(())
}

fn benchmark_file(path: &str, repeats: usize, speed: bool) -> Result<(), String> {
    let value = read_json(path)?;
    let raw = compact_json(&value)?;
    let repeats = repeats.max(1);
    if !speed {
        if let Value::Object(m) = &value {
            if m.len() > 1 {
                for (k, v) in m {
                    benchmark_one(&format!("[{k}]"), &serde_json::json!({k:v}), false)?;
                }
            }
        }
        benchmark_one("[ALL]", &value, true)?;
        return Ok(());
    }

    println!("Input: {} bytes; repetitions: {}", raw.len(), repeats);
    benchmark_job(
        "text",
        raw.len(),
        repeats,
        &value,
        |profile| Ok(encode_with_profile(&value, profile)?.into_bytes()),
        |stream| {
            let text = std::str::from_utf8(stream).map_err(|e| e.to_string())?;
            decode(text)
        },
    )?;
    benchmark_job(
        "binary",
        raw.len(),
        repeats,
        &value,
        |profile| encode_bytes(&value, profile),
        decode_bytes,
    )?;
    if let Value::Array(documents) = &value {
        benchmark_job(
            "corpus",
            raw.len(),
            repeats,
            &value,
            |profile| encode_corpus(documents, profile),
            |stream| Ok(Value::Array(decode_corpus(stream)?)),
        )?;
    }
    Ok(())
}

fn usage(){
    eprintln!("TERSE v29 Rust port\n  terse test\n  terse encode <input.json> <output.terse> [ultra|fast|adaptive|best]\n  terse decode <input.terse> <output.json>\n  terse encode-bin <input.json> <output.bin> [ultra|fast|adaptive|best]\n  terse decode-bin <input.bin> <output.json>\n  terse encode-corpus <input.json> <output.bin> [ultra|fast|adaptive|best]\n  terse decode-corpus <input.bin> <output.json>\n  terse train-corpus <input.json> <model.bin> [ultra|fast|adaptive|best]\n  terse encode-model <model.bin> <input.json> <output.bin> [ultra|fast|adaptive|best]\n  terse decode-model <model.bin> <input.bin> <output.json>\n  terse roundtrip <input.json> <output.json>\n  terse encode-stream <input.json> <output.bin> [6|7|8] [batch-size]
  terse encode-stream-auto <input.json> <output.bin> [profile] [batch|auto] [workers|auto] [history|auto] [schema|auto]
  terse bench <input.json>
  terse bench-speed <input.json> [repeats]
  terse demo-data <output.json>
  terse demo-data2 <output.json>");
}
fn read_json(path:&str)->Result<Value,String>{let raw=fs::read_to_string(path).map_err(|e|e.to_string())?;serde_json::from_str(&raw).map_err(|e|e.to_string())}
fn write_json(path:&str,value:&Value)->Result<(),String>{let out=serde_json::to_string_pretty(value).map_err(|e|e.to_string())?;fs::write(path,out).map_err(|e|e.to_string())}
fn arg_profile(args:&[String],index:usize)->&str{args.get(index).map(String::as_str).unwrap_or("fast")}
fn run_cli()->Result<(),String>{
    let a:Vec<String>=env::args().collect();if a.len()<2{usage();return Err("missing command".into());}
    if a[1]=="__terse_worker_encode_batches"{if a.len()!=3{return Err("invalid internal worker invocation".into());}return process_batch_worker(&a[2]);}
    match a[1].as_str(){
        "test"=>{self_test()?;println!("TERSE Rust self-test passed");Ok(())},
        "bench" if a.len()==3=>benchmark_file(&a[2],1,false),
        "bench-speed" if (3..=4).contains(&a.len())=>{let n=a.get(3).map(|x|x.parse::<usize>().map_err(|e|e.to_string())).transpose()?.unwrap_or(5);benchmark_file(&a[2],n,true)},
        "demo-data" if a.len()==3=>demo_data(&a[2]),
        "demo-data2" if a.len()==3=>demo_data2(&a[2]),
        "encode" if (4..=5).contains(&a.len())=>{let v=read_json(&a[2])?;let t=encode_with_profile(&v,arg_profile(&a,4))?;fs::write(&a[3],t).map_err(|e|e.to_string())},
        "decode" if a.len()==4=>{let t=fs::read_to_string(&a[2]).map_err(|e|e.to_string())?;let v=decode(t.trim_end())?;write_json(&a[3],&v)},
        "encode-bin" if (4..=5).contains(&a.len())=>{let v=read_json(&a[2])?;let b=encode_bytes(&v,arg_profile(&a,4))?;fs::write(&a[3],b).map_err(|e|e.to_string())},
        "decode-bin" if a.len()==4=>{let b=fs::read(&a[2]).map_err(|e|e.to_string())?;let v=decode_bytes(&b)?;write_json(&a[3],&v)},
        "encode-corpus" if (4..=5).contains(&a.len())=>{let v=read_json(&a[2])?;let docs=v.as_array().ok_or("encode-corpus expects a JSON array")?;fs::write(&a[3],encode_corpus(docs,arg_profile(&a,4))?).map_err(|e|e.to_string())},
        "decode-corpus" if a.len()==4=>{let b=fs::read(&a[2]).map_err(|e|e.to_string())?;let v=Value::Array(decode_corpus(&b)?);write_json(&a[3],&v)},
        "train-corpus" if (4..=5).contains(&a.len())=>{let v=read_json(&a[2])?;let docs=v.as_array().ok_or("train-corpus expects a JSON array")?;fs::write(&a[3],train_corpus_model(docs,arg_profile(&a,4))?).map_err(|e|e.to_string())},
        "encode-model" if (5..=6).contains(&a.len())=>{let m=fs::read(&a[2]).map_err(|e|e.to_string())?;let v=read_json(&a[3])?;fs::write(&a[4],encode_with_model(&v,&m,arg_profile(&a,5))?).map_err(|e|e.to_string())},
        "decode-model" if a.len()==5=>{let m=fs::read(&a[2]).map_err(|e|e.to_string())?;let b=fs::read(&a[3]).map_err(|e|e.to_string())?;write_json(&a[4],&decode_with_model(&b,&m)?)},
        "roundtrip" if a.len()==4=>{let v=read_json(&a[2])?;let t=encode(&v)?;write_json(&a[3],&decode(&t)?)},
        "encode-stream" if (4..=6).contains(&a.len())=>{let v=read_json(&a[2])?;let docs=v.as_array().ok_or("encode-stream expects a JSON array")?;let mode=a.get(4).map(String::as_str).unwrap_or("7");let batch=a.get(5).map(|x|x.parse::<usize>().map_err(|e|e.to_string())).transpose()?.unwrap_or(128);let (shared,schema)=match mode{"6"=>(false,false),"7"=>(true,false),"8"=>(true,true),_=>return Err("stream mode must be 6, 7, or 8".into())};fs::write(&a[3],encode_corpus_stream(docs,batch,shared,schema,"fast")?).map_err(|e|e.to_string())},
        "encode-stream-auto" if (4..=9).contains(&a.len())=>{
            let v=read_json(&a[2])?;let docs=v.as_array().ok_or("encode-stream-auto expects a JSON array")?;
            let profile=a.get(4).map(String::as_str).unwrap_or("fast");
            let batch=match a.get(5).map(String::as_str).unwrap_or("auto"){"auto"=>None,x=>Some(x.parse::<usize>().map_err(|e|e.to_string())?)};
            let workers=match a.get(6).map(String::as_str).unwrap_or("auto"){"auto"=>None,x=>Some(x.parse::<usize>().map_err(|e|e.to_string())?)};
            let shared=match a.get(7).map(String::as_str).unwrap_or("auto"){"auto"=>None,"on"|"true"=>Some(true),"off"|"false"=>Some(false),_=>return Err("history must be auto, on, or off".into())};
            let schema=match a.get(8).map(String::as_str).unwrap_or("auto"){"auto"=>None,"on"|"true"=>Some(true),"off"|"false"=>Some(false),_=>return Err("schema must be auto, on, or off".into())};
            let opts=StreamOptions{batch_size:batch,workers,shared_history:shared,schema_learning:schema};
            let mut out=Vec::new();encode_corpus_stream_with_options_to(docs.iter().cloned(),&mut out,profile,opts)?;fs::write(&a[3],out).map_err(|e|e.to_string())
        },
        _=>{usage();Err("invalid command or arguments".into())}
    }
}
fn main(){if let Err(e)=run_cli(){eprintln!("error: {e}");process::exit(1);}}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn canonical_comparison_uses_float_values_not_exponent_spelling(){
        let parsed:Value=serde_json::from_str("2.8876299133365496e-08").unwrap();
        let value=parsed.as_f64().unwrap();
        let normalized=Value::Number(Number::from_f64(value).unwrap());
        assert_eq!(value.to_bits(),normalized.as_f64().unwrap().to_bits());
        assert_eq!(canon(&parsed),canon(&normalized));
    }
    #[test] fn array_column_rejects_overflow_and_impossible_lengths(){
        let overflow=format!("~{}~{}~^",usize::MAX,usize::MAX);
        assert!(Decoder::new(&overflow).column(ARRAY,2).is_err());
        assert!(Decoder::new("~3~^").column(ARRAY,1).is_err());
    }
    #[test] fn decoder_rejects_overflowing_escape_lengths(){
        let escape=format!("%{}:x",usize::MAX);
        assert!(Decoder::new(&escape).escaped().is_err());
        assert!(Decoder::new("x").take(usize::MAX).is_err());
    }
    #[test] fn packed_integer_codec_roundtrips_all_bit_widths(){
        let mut state=0x7061_636b_6564u64;
        for bits in 1..=64{
            let mask=if bits==64{u64::MAX}else{(1u64<<bits)-1};
            for count in [0usize,1,2,5,6,7,63,64,65,127,129]{
                let values:Vec<u64>=(0..count).map(|_|{
                    state=state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    state&mask
                }).collect();
                let packed=pack(&values,bits);
                let chars:Vec<char>=packed.chars().collect();
                let mut pos=0;
                assert_eq!(unpack(&chars,&mut pos,count,bits).unwrap(),values,"bits={bits}, count={count}");
                assert_eq!(pos,chars.len(),"bits={bits}, count={count}");
            }
        }
        // A one-bit payload stores five zero padding bits in its final digit.
        let mut pos=0;
        assert!(unpack(&['X'],&mut pos,1,1).is_err());
    }
    #[test] fn base64_wide_parser_rejects_u128_overflow(){
        assert_eq!(unb64_wide("_").unwrap(),63);
        assert!(unb64_wide(&"z".repeat(22)).is_err());
    }
    #[test] fn impossible_worker_capacity_returns_error_instead_of_panicking(){
        assert!(reserve_worker_slots::<u8>(usize::MAX).is_err());
    }
    #[test] fn lz4_block_codec_roundtrips_boundaries_and_repetition(){
        let mut samples=vec![Vec::new()];
        for length in [1usize,3,4,11,12,13,15,16,254,255,256,270,1024,65536]{
            samples.push(vec![b'a';length]);
            samples.push((0..length).map(|i|b"abcd"[i%4]).collect());
            let mut state=length as u64+1;
            samples.push((0..length).map(|_|{state=state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);(state>>32)as u8}).collect());
        }
        for raw in samples{
            let block=lz4_block_compress(&raw);
            assert_eq!(lz4_block_decompress(&block,raw.len()).unwrap(),raw);
            let payload=lz4_compress(&raw).unwrap();
            assert_eq!(decompress_payload(9,&payload).unwrap(),raw);
        }
        assert!(lz4_decompress(&[0;7]).is_err());
        assert!(lz4_block_decompress(&[0,0,0],8).is_err());
    }
    #[test] fn ultra_profile_roundtrips_text_binary_corpus_stream_and_model(){
        let value=serde_json::json!({"message":"repeat-this-pattern-".repeat(2000),"items":[1,2,3,4]});
        let raw=compact_json(&value).unwrap();
        let packed=compress_one(9,&raw,0).unwrap();
        assert!(packed.len()<raw.len());
        let binary=encode_bytes(&value,"ultra").unwrap();
        assert_eq!(binary.get(0..4),Some(BINARY_V3.as_slice()));
        assert_eq!(binary[4],5,"highly repetitive JSON should use level-1 Zstandard when its sample is smaller");
        assert_eq!(decode_bytes(&binary).unwrap(),value);
        let text=encode_with_profile(&value,"ultra").unwrap();
        assert!(text.starts_with("~s1"),"highly repetitive TERSE text should use the Zstandard wrapper");
        assert_eq!(decode(&text).unwrap(),value);

        let docs=vec![value.clone(),value.clone()];
        let corpus=encode_corpus(&docs,"ultra").unwrap();
        assert_eq!(decode_corpus(&corpus).unwrap(),docs);
        let stream=encode_corpus_stream(&docs,1,true,true,"ultra").unwrap();
        assert!(stream.starts_with(CORPUS_V6));
        assert_eq!(iter_decode_corpus(&stream).unwrap(),docs);
        let model=train_corpus_model(&docs,"ultra").unwrap();
        let encoded=encode_with_model(&value,&model,"ultra").unwrap();
        assert_eq!(decode_with_model(&encoded,&model).unwrap(),value);
    }
    #[test] fn adaptive_integer_plan_matches_exhaustive_allowed_block_search(){
        fn reference(values:&[BigInt])->usize{
            let sizes=[8usize,16,24,32,48,64,96,128];
            let n=values.len();
            let mut costs=vec![usize::MAX;n+1];
            costs[n]=0;
            for start in (0..n).rev(){
                for size in sizes{
                    let end=(start+size).min(n);
                    if costs[end]==usize::MAX{continue;}
                    let chunk=&values[start..end];
                    let min=chunk.iter().min().unwrap();
                    let max=chunk.iter().max().unwrap();
                    let Some(span)=(max-min).to_u64() else {continue;};
                    let bits=(64-span.leading_zeros() as usize).max(1);
                    let packed_len=(chunk.len()*bits+5)/6;
                    let block_len=(end-start).to_string().len()+1+min.to_string().len()+1+bits.to_string().len()+1+packed_len;
                    costs[start]=costs[start].min(block_len+costs[end]);
                }
            }
            costs[0]
        }
        let mut state=0xada7_71e5u64;
        for n in [1usize,7,8,9,31,32,63,64,127,128,129,255,257]{
            let mut values=Vec::with_capacity(n);
            for i in 0..n{
                state=state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let base=BigInt::from(i/8)<<100usize;
                values.push(base+BigInt::from((state>>32)%1000));
            }
            let expected=reference(&values);
            let (cost,blocks)=adaptive_integer_plan(&values).unwrap();
            assert_eq!(cost,expected,"n={n}");
            let mut body=String::new();
            let mut next=0;
            for (start,end,min,bits) in blocks{
                assert_eq!(start,next,"n={n}");
                body.push_str(&format!("{};{}~{};{}",end-start,min,bits,pack_offsets_big(&values[start..end],&min,bits).unwrap()));
                next=end;
            }
            assert_eq!(next,n,"n={n}");
            assert_eq!(body.len(),cost,"n={n}");
        }
    }
    #[test] fn adaptive_integer_encoder_uses_the_planned_boundaries(){
        let values:Vec<BigInt>=(0..257).map(|i|(BigInt::from(i/8)<<100usize)+BigInt::from(i%8)).collect();
        let cells:Vec<Cell>=values.iter().map(|value|Cell::Value(Value::Number(big_number(value).unwrap()))).collect();
        let (cost,_)=adaptive_integer_plan(&values).unwrap();
        let mut encoder=Encoder::new("best");
        encoder.column_body(&cells,ADAPT_BLOCK).unwrap();
        assert_eq!(encoder.out.len(),cost);
        let decoded=Decoder::new(&encoder.out).column(ADAPT_BLOCK,cells.len()).unwrap();
        let restored:Vec<BigInt>=decoded.iter().map(|cell|cell_bigint(cell).unwrap()).collect();
        assert_eq!(restored,values);
    }
    fn rt(v: Value) { let s=encode(&v).unwrap();let r=decode(&s).unwrap();assert_eq!(v,r,"encoded as {s}"); }
    #[test] fn scalar_roundtrips(){rt(serde_json::json!(null));rt(serde_json::json!(true));rt(serde_json::json!(-123456));rt(serde_json::json!(2.5));rt(serde_json::json!("hello"));rt(serde_json::json!("a~b^c%é"));}
    #[test] fn compact_json_string_escaping_matches_serde(){
        let controls:String=(0u8..=0x1f).map(char::from).collect();
        let value=serde_json::json!({"quote\"key":format!("{controls} quote \" slash / backslash \\ é漢字🙂 \u{2028}\u{2029}")});
        assert_eq!(compact_json(&value).unwrap(),serde_json::to_vec(&value).unwrap());
    }
    #[test] fn unrepresentable_float_column_returns_error_without_panicking(){
        let value:Value=serde_json::from_str(r#"[{"v":0.5},{"v":0.75},{"v":1.25},{"v":2.5},{"v":3.75},{"v":0.125},{"v":7.5},{"v":1e4000}]"#).unwrap();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||encode_with_profile(&value,"best")));
        assert!(result.is_ok(),"planner panicked on an unrepresentable decimal token");
        assert!(result.unwrap().is_err(),"TERSE must report values outside its finite f64 range");
    }
    #[test] fn nested_arrays_roundtrip(){rt(serde_json::json!([1,"two",false,null,[3,4],{"k":"v"}]));}
    #[test] fn packed_boolean_array_columns_roundtrip(){
        let value=Value::Array((0..16).map(|row|serde_json::json!({
            "flags":(0..8).map(|bit|((row+bit)%3)==0).collect::<Vec<_>>()
        })).collect());
        let mut encoder=Encoder::new("fast");
        encoder.val(&value).unwrap();
        assert!(encoder.out.contains("flags[:"),"expected compact array-column encoding: {}",encoder.out);
        assert_eq!(decode(&encoder.out).unwrap(),value);
    }
    #[test] fn tables_roundtrip(){rt(serde_json::json!([
        {"id":1,"name":"alpha","ok":true},
        {"id":2,"name":"beta","ok":false},
        {"id":3,"name":"alpha","ok":true},
        {"id":4,"name":"beta","ok":false},
        {"id":5,"name":"alpha","ok":true},
        {"id":6,"name":"beta","ok":false},
        {"id":7,"name":"alpha","ok":true},
        {"id":8,"name":"beta","ok":false},
        {"id":9,"name":"alpha","ok":true}
    ]));}
    #[test] fn long_dictionary_rle_runs_roundtrip(){
        let value=Value::Array((0..300).map(|_|serde_json::json!({"level":"info"})).collect());
        let encoded=encode_with_profile(&value,"best").unwrap();
        assert_eq!(canon(&decode(&encoded).unwrap()),canon(&value));
    }
    #[test] fn sparse_table_roundtrip(){rt(serde_json::json!([
        {"a":1,"b":"x"},{"a":2},{"a":3,"b":null},{"a":4,"b":"x"},
        {"a":5,"b":"y"},{"a":6},{"a":7,"b":"x"},{"a":8,"b":"y"}
    ]));}
    #[test] fn python_random_compatibility(){
        let mut r=PythonRandom::new(3);
        let expected:[f64;5]=[0.23796462709189137,0.5442292252959519,0.36995516654807925,0.6039200385961945,0.625720304108054];
        for x in expected { assert_eq!(r.random().to_bits(),x.to_bits()); }
        let mut r=PythonRandom::new(3);let got:Vec<i64>=(0..5).map(|_|r.randint(0,3600)).collect();assert_eq!(got,vec![974,2427,2229,534,1515]);
        let mut r=PythonRandom::new(3);assert_eq!(r.sample_indices(20,4),vec![7,18,17,4]);
    }
    #[test] fn feature_ablation_preserves_roundtrip(){
        let v=serde_json::json!([{"id":1,"name":"prefix-a"},{"id":2,"name":"prefix-b"},{"id":3,"name":"prefix-a"},{"id":4,"name":"prefix-b"},{"id":5,"name":"prefix-a"},{"id":6,"name":"prefix-b"},{"id":7,"name":"prefix-a"},{"id":8,"name":"prefix-b"}]);
        for name in ["dict","seq","delta","ranged","scale","pack","refs","flt","nest","affix","rle","sdelta","xorflt","gorilla","block","adapt_block"]{
            let t=with_feature_disabled(name,||encode_with_profile(&v,"best")).unwrap();assert_eq!(canon(&decode(&t).unwrap()),canon(&v),"feature {name}");
        }
    }
    #[test] fn arbitrary_precision_corpus_formats(){
        let large:Value=serde_json::from_str(r#"{"big":12345678901234567890123456789012345678901234567890,"neg":-98765432109876543210987654321098765432109876543210}"#).unwrap();
        let docs=vec![large.clone()];
        let dict=train_string_dictionary(&docs);
        let predicted=encode_predicted_corpus(&docs,&dict).unwrap();
        let (codec,payload)=best_compressed(&predicted,"best").unwrap();
        let mut trc2=CORPUS_V2.to_vec();trc2.push(codec);trc2.extend(payload);
        assert_eq!(decode_corpus(&trc2).unwrap(),docs);
        let trc5=encode_scalar_corpus(&docs,"best").unwrap();
        assert_eq!(decode_corpus(&trc5).unwrap(),docs);

        let mut related_docs=Vec::new();
        for i in 0..48i64 {
            let huge=format!("{}{}", "8".repeat(60), i);
            let json=format!(r#"{{"source":{},"target":{},"huge":{}}}"#,i,5*i-9,huge);
            related_docs.push(serde_json::from_str::<Value>(&json).unwrap());
        }
        let related=encode_related_corpus(&related_docs,&train_string_dictionary(&related_docs)).unwrap();
        let (codec,payload)=best_compressed(&related,"best").unwrap();
        let mut trc3=CORPUS_V3.to_vec();trc3.push(codec);trc3.extend(payload);
        assert_eq!(decode_corpus(&trc3).unwrap(),related_docs);
        assert_eq!(decode_corpus(&encode_corpus(&related_docs,"best").unwrap()).unwrap(),related_docs);
    }
    #[test] fn automatic_streaming_roundtrip(){
        let docs:Vec<Value>=(0..1100).map(|i|serde_json::json!({"id":i,"group":i%7,"label":format!("item-{}",i%11)})).collect();
        let options=StreamOptions::default();let archive=encode_corpus_stream_with_options(docs.clone(),"fast",options).unwrap();
        assert_eq!(canon(&Value::Array(docs.clone())),canon(&Value::Array(iter_decode_corpus(&archive).unwrap())));
        let opts=StreamOptions{batch_size:Some(64),workers:Some(2),shared_history:Some(false),schema_learning:Some(false)};
        let parallel=encode_corpus_stream_with_options(docs.clone(),"fast",opts).unwrap();
        assert_eq!(canon(&Value::Array(docs.clone())),canon(&Value::Array(iter_decode_corpus(&parallel).unwrap())));
    }
    #[test] fn v29_planner_regressions(){
        // Adaptive blocks are an independent best-profile candidate, not
        // conditional on the fixed-size block feature being enabled.
        let mut block_cells=Vec::new();
        let stride=BigInt::one()<<100usize;
        for block in 0..20usize {
            let base=&stride*BigInt::from(block);
            for offset in 0..8usize {
                let value=&base+BigInt::from(offset);
                block_cells.push(Cell::Value(Value::Number(big_number(&value).unwrap())));
            }
        }
        let chosen=with_feature_disabled("block",||choose_int_type(&block_cells,"best"));
        assert_eq!(chosen,ADAPT_BLOCK,"adaptive block planning must survive fixed-block ablation");

        // Scaled decimals may retain null cells; only the delta submode is
        // restricted to complete columns.
        let nullable_floats:Vec<Cell>=(0..80).map(|i|{
            if i%13==0 { Cell::Value(Value::Null) }
            else { Cell::Value(Value::Number(Number::from_f64(i as f64/2.0).unwrap())) }
        }).collect();
        assert_eq!(choose_float_type(&nullable_floats,"fast"),SCALED);
    }
    #[test] fn arbitrary_precision_text_columns_roundtrip(){
        let base=BigInt::one()<<180usize;
        let mut rows=Vec::new();
        for i in 0..24i128 {
            let mut object=Map::new();
            object.insert("sequence".into(),Value::Number(number_from_i128(i).unwrap()));
            let offset=BigInt::from((i*i*17+i*3)%37);
            object.insert("large".into(),Value::Number(big_number(&(&base+offset)).unwrap()));
            rows.push(Value::Object(object));
        }
        let value=Value::Array(rows);
        let text=encode_with_profile(&value,"best").unwrap();
        assert_eq!(decode(&text).unwrap(),value);
    }
    #[test] fn python_float_spelling_matches_repr_thresholds(){
        let cases=[
            (0.0,"0.0"),(-0.0,"-0.0"),(0.5,"0.5"),
            (1e-5,"1e-05"),(1e-4,"0.0001"),
            (1e15,"1000000000000000.0"),(1e16,"1e+16"),
        ];
        for (value,expected) in cases {assert_eq!(python_float_repr_raw(value).unwrap(),expected);}
        assert_eq!(_float_repr(0.5).unwrap(),".5");
    }
    #[test] fn python_float_repr_breaks_exact_decimal_ties_to_even(){
        let cases=[
            (0xc2ab207be892b5a0,"-14913165871450.812"),
            (0x42e1704d2f005014,"153392231481984.62"),
            (0x43143b6eecfbb591,"1423711785643364.2"),
            (0xc31e4ea3df014491,"-2132678757339428.2"),
            (0x430f7add3baca392,"1107601860695154.2"),
            (0xc311cbd80d469341,"-1252300850046160.2"),
            (0x43017824b7d3513a,"614646712789543.2"),
            (0xc31a28df78e06101,"-1840822416316480.2"),
            (0x42e276c744adc584,"162410868862508.12"),
            (0x42e07f7e1057ef14,"145118095130488.62"),
            (0xc31747b189b61379,"-1638188077384926.2"),
            (0xc30c4553c9c70efa,"-994690689720799.2"),
            (0x42b0148e0bde0110,"17680468532737.062"),
            (0x430b12247d2fba5a,"952471537448779.2"),
            (0xc31638115a4b6c69,"-1563524167031578.2"),
            (0xc2d49258979d3128,"-90475136447684.62"),
            (0xc31c0c7234ec2211,"-1973746000398468.2"),
            (0x42b50ce4281d62d0,"23145111625058.812"),
            (0xc2bd7f78390ab290,"-32433315056306.562"),
            (0x4312f1a38d01b679,"1333058582113694.2"),
        ];
        for (bits,expected) in cases {
            assert_eq!(python_float_repr_raw(f64::from_bits(bits)).unwrap(),expected);
        }
    }
    #[test] fn legacy_schema_decoders_reject_duplicate_object_keys(){
        // tag 7, two key/value pairs, both with inline key "a" and null values.
        let duplicate=vec![7,2,8,1,b'a',0,8,1,b'a',0];
        assert!(tree_decode(&duplicate,&[]).is_err());
        assert!(decode_tree_schema(&duplicate,&[],&[]).is_err());
        assert!(decode_tree_scalar(&duplicate,&[],&[],&[],&[]).is_err());
        assert!(decode_predicted_tree(&duplicate,&[],&mut HashMap::new()).is_err());
        assert!(decode_related_tree(&duplicate,&[],&mut HashMap::new(),&HashMap::new()).is_err());
    }
    #[test] fn corpus_and_native_tree_depth_limits_match_python(){
        let mut nested=Vec::new();
        for _ in 0..1001 { nested.extend_from_slice(&[6,1]); }
        nested.push(0);
        assert!(tree_decode(&nested,&[]).is_err(),"shared corpus trees cap nesting at 1,000");
        let mut native=vec![0]; // empty native string dictionary
        native.extend_from_slice(&nested);
        assert!(native_decode(&native).is_ok(),"native trees permit nesting up to 10,000");
    }
    #[test] fn stream_framing_varints_are_limited_to_ten_bytes(){
        let mut valid=Cursor::new(vec![0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01]);
        assert_eq!(read_uvarint_reader(&mut valid,false).unwrap(),Some(1u128<<63));
        let mut invalid=Cursor::new(vec![0x80;10]);
        assert!(read_uvarint_reader(&mut invalid,false).is_err());
    }
    #[test] fn inline_duplicate_schema_advances_definition_ids(){
        let mut encoder=Encoder::new("fast");
        let a=vec![("a".to_string(),INT)];
        let b=vec![("b".to_string(),INT)];
        encoder.header(&a); // definition 0
        encoder.header(&a); // reference is not shorter; inline definition 1
        encoder.header(&b); // must therefore be definition 2
        assert_eq!(encoder.schemas.len(),3);
        assert_eq!(encoder.schema_ids.get(&a),Some(&0));
        assert_eq!(encoder.schema_ids.get(&b),Some(&2));
        encoder.header(&b); // first definition remains the reference target
        assert_eq!(encoder.schemas.len(),4);
        assert_eq!(encoder.schema_ids.get(&b),Some(&2));

        // Exercise the same sequence through the public text codec: after
        // two short inline `a` schemas, `long` must be referenced as &2;.
        let value:Value=serde_json::from_str(r#"[{"a":1},{"a":2},0,{"long":3},{"long":4}]"#).unwrap();
        let text=encode_with_profile(&value,"fast").unwrap();
        assert!(text.contains("&2;"),"later schema reference must use its inline-definition index: {text}");
        assert_eq!(decode(&text).unwrap(),value);
    }
    #[test] fn relation_training_preserves_python_parent_order(){
        let docs:Vec<Value>=(0..48).map(|i|serde_json::json!({
            "z":{"x":i,"y":5*i+1},
            "a":{"x":i,"y":3*i+7}
        })).collect();
        let (_relations,order)=train_numeric_relations(&docs);
        let render=|path:&RelationPath|path.iter().map(|part|match part{
            RelationPathPart::Key(k)=>k.clone(),
            RelationPathPart::Index(i)=>i.to_string(),
        }).collect::<Vec<_>>();
        let got:Vec<Vec<String>>=order.iter().map(render).collect();
        assert_eq!(got,vec![vec!["z".to_string(),"y".to_string()],vec!["a".to_string(),"y".to_string()]]);
    }
    #[test] fn indexed_schema_encoder_matches_one_shot_output(){
        let docs=vec![
            serde_json::json!({"user":"a","score":1,"meta":{"active":true}}),
            serde_json::json!({"user":"b","score":2,"meta":{"active":false}}),
            serde_json::json!({"user":"c","score":3,"meta":{"active":true}}),
        ];
        let dictionary=train_string_dictionary(&docs);
        let ids=string_ids(&dictionary);
        let schemas=train_schemas(&docs,&ids);
        let first=schema_first_index(&schemas);
        for doc in &docs {
            let mut one_shot=Vec::new();
            let mut indexed=Vec::new();
            encode_tree_schema(doc,&ids,&schemas,&mut one_shot).unwrap();
            encode_tree_schema_indexed(doc,&ids,&schemas,&first,&mut indexed).unwrap();
            assert_eq!(indexed,one_shot);
        }
    }
    #[test] fn explicit_huge_stream_batch_size_does_not_preallocate(){
        let docs=vec![serde_json::json!({"id":1}),serde_json::json!({"id":2})];
        let mut encoded=Vec::new();
        assert_eq!(encode_corpus_stream_to(docs.clone(),&mut encoded,usize::MAX,false,false,"fast").unwrap(),docs.len());
        assert_eq!(iter_decode_corpus(&encoded).unwrap(),docs);
    }
    #[test] fn relation_wire_table_uses_global_python_path_sort(){
        let docs:Vec<Value>=(0..48).map(|i|serde_json::json!({
            "z":{"x":i,"y":5*i+1},
            "a":{"x":i,"y":3*i+7}
        })).collect();
        let (relations,training_order)=train_numeric_relations(&docs);
        assert_eq!(training_order.len(),2);
        let dictionary=train_string_dictionary(&docs);
        let raw=encode_related_corpus(&docs,&dictionary).unwrap();
        let mut pos=0;
        let _dictionary=decode_dictionary(&raw,&mut pos).unwrap();
        let count=usize::try_from(get_uvarint(&raw,&mut pos).unwrap()).unwrap();
        let mut serialized=Vec::new();
        for _ in 0..count {
            let target=read_relation_path(&raw,&mut pos).unwrap();
            let _source=read_relation_path(&raw,&mut pos).unwrap();
            let _pn=get_uvarint(&raw,&mut pos).unwrap();
            let _qn=get_uvarint(&raw,&mut pos).unwrap();
            let _den=get_uvarint(&raw,&mut pos).unwrap();
            serialized.push(target);
        }
        let mut expected:Vec<RelationPath>=relations.keys().cloned().collect();
        expected.sort();
        assert_eq!(serialized,expected,"TRC3 wire relation rows use global _path_key ordering");
        assert_eq!(decode_related_corpus(&raw).unwrap(),docs);
    }
    #[test] fn related_predictor_decoder_rejects_duplicate_and_non_field_targets(){
        let mut raw=encode_dictionary(&[]);
        put_uvarint(2,&mut raw);
        let target=vec![RelationPathPart::Key("obj".into()),RelationPathPart::Key("y".into())];
        let source=vec![RelationPathPart::Key("obj".into()),RelationPathPart::Key("x".into())];
        for _ in 0..2 {
            write_relation_path(&target,&mut raw);
            write_relation_path(&source,&mut raw);
            put_uvarint(2,&mut raw); // zigzag(1)
            put_uvarint(0,&mut raw); // zigzag(0)
            put_uvarint(1,&mut raw);
        }
        assert!(decode_related_corpus(&raw).is_err(),"duplicate target paths must be rejected");

        let mut raw=encode_dictionary(&[]);
        put_uvarint(1,&mut raw);
        let invalid_target=vec![RelationPathPart::Key("obj".into()),RelationPathPart::Index(0)];
        write_relation_path(&invalid_target,&mut raw);
        write_relation_path(&source,&mut raw);
        put_uvarint(2,&mut raw);
        put_uvarint(0,&mut raw);
        put_uvarint(1,&mut raw);
        assert!(decode_related_corpus(&raw).is_err(),"relationship target must end in an object key");
    }
    #[test] fn json_integer_negative_zero_is_canonicalized_like_python(){
        let value:Value=serde_json::from_str("-0").unwrap();
        assert_eq!(compact_json(&value).unwrap(),b"0");
        assert_eq!(encode_with_profile(&value,"fast").unwrap(),"0~");
    }
    #[test] fn native_tree_encoder_matches_interned_dictionary_wire_layout(){
        let value:Value=serde_json::from_str(r#"{"name":"same","other":"same"}"#).unwrap();
        let encoded=native_encode(&value).unwrap();
        // Dictionary has only the repeated value, in first-seen order.
        let expected=vec![1,4,b's',b'a',b'm',b'e',7,2,8,4,b'n',b'a',b'm',b'e',5,0,
                          8,5,b'o',b't',b'h',b'e',b'r',5,0];
        assert_eq!(encoded,expected);
        assert_eq!(native_decode(&encoded).unwrap(),value);
        let mut trb2=BINARY_V2.to_vec();trb2.push(1);trb2.push(0);trb2.extend_from_slice(&encoded);
        assert_eq!(decode_bytes(&trb2).unwrap(),value);
        let mut local=Vec::new();put_uvarint(1,&mut local);write_blob(&encoded,&mut local);
        let mut trc1=CORPUS_V1.to_vec();trc1.push(0);trc1.push(0);trc1.extend_from_slice(&local);
        assert_eq!(decode_corpus(&trc1).unwrap(),vec![value]);
    }
    #[test] fn native_tree_encoder_roundtrips_arbitrary_precision_integers(){
        let large=BigInt::one()<<240usize;
        let value=Value::Array(vec![Value::Number(big_number(&large).unwrap()),Value::Number(big_number(&(-&large-BigInt::from(17))).unwrap())]);
        assert_eq!(native_decode(&native_encode(&value).unwrap()).unwrap(),value);
    }
    #[test] fn partial_schema_tag13_roundtrip(){
        let ids=HashMap::new();
        let schemas=vec![vec!["a".to_string(),"b".to_string(),"c".to_string()]];
        let value:Value=serde_json::from_str(r#"{"a":1,"c":3}"#).unwrap();
        let mut encoded=Vec::new();
        encode_tree_schema(&value,&ids,&schemas,&mut encoded).unwrap();
        assert_eq!(encoded[0],13,"a schema subset should use the partial-schema tag");
        assert_eq!(decode_tree_schema(&encoded,&[],&schemas).unwrap(),value);
    }
    #[test] fn empty_explicit_schema_stream_uses_trc8(){
        let options=StreamOptions{schema_learning:Some(true),..StreamOptions::default()};
        let archive=encode_corpus_stream_with_options(Vec::<Value>::new(),"fast",options).unwrap();
        assert_eq!(&archive[..4],CORPUS_V8);
        assert!(iter_decode_corpus(&archive).unwrap().is_empty());
        let best_options=StreamOptions{schema_learning:Some(true),..StreamOptions::default()};
        let best=encode_corpus_stream_with_options(Vec::<Value>::new(),"best",best_options).unwrap();
        assert_eq!(&best[..4],CORPUS_V6,"best profile must retain the TRC6 fallback");
    }
    #[test] fn fast_dense_binary_uses_columnar_mode(){
        let rows:Vec<Value>=(0..80).map(|i|serde_json::json!({"id":i,"group":i%4,"label":format!("group-{}",i%4)})).collect();
        let encoded=encode_bytes(&Value::Array(rows.clone()),"fast").unwrap();
        let is_v1=encoded.starts_with(BINARY_V1);
        let is_v2_columnar=encoded.starts_with(BINARY_V2)&&encoded.get(4)==Some(&0);
        assert!(is_v1||is_v2_columnar,"fast dense-row binary output must use TERSE columnar mode");
        assert_eq!(decode_bytes(&encoded).unwrap(),Value::Array(rows));
    }
}
