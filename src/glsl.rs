//! WebGL 2 shaders (GLSL ES 3.00) as WGSL, for a WebGL 2 layer drawn with
//! WebGPU.
//!
//! A program's two shaders go through naga's GLSL preprocessor, are rewritten
//! into the Vulkan-style GLSL 4.50 that naga's GLSL frontend reads, and come
//! out as WGSL, with what the layer needs to feed them: where each uniform
//! sits in the uniform buffer, each attribute's location and each texture's
//! bindings.
//!
//! The rewrite, on the preprocessed tokens:
//! - Loose uniforms of both stages go into one read-only storage buffer at
//!   binding 0, laid out the same in both (a uniform buffer would demand a
//!   16-byte stride for arrays of scalars, which GLSL ES does not have).
//!   `bool` uniforms are stored as `int`.
//! - A `samplerXX` becomes a texture and a sampler (bindings 1, 2, 3, ...).
//!   WebGPU has no arrays of textures, so an array of samplers becomes one
//!   texture per element, indexed with constants only. A function taking a
//!   sampler takes the pair instead.
//! - Attributes and varyings get locations; a matrix attribute becomes one
//!   vector attribute per column. Integer varyings are `flat`.
//! - The vertex shader's `main` is wrapped: WebGPU's clip space has depth in
//!   0..1, not -1..1, and the layer renders upside down (Y flipped), so that
//!   the rows of every render target are in WebGL's order (row 0 at the
//!   bottom) and `gl_FragCoord`, viewports, scissors and `readPixels` keep
//!   WebGL's meaning. The layer presents the default framebuffer flipped back.
//! - `gl_PointSize`: WebGPU draws points one pixel large. With `points` set,
//!   the vertex shader is made for drawing each point as two triangles
//!   (6 vertices per instance, the attributes stepping per instance), and
//!   `gl_PointCoord` comes from a varying.

use naga::front::glsl;
use naga::{ShaderStage, TypeInner};
use pp_rs::pp::Preprocessor;
use pp_rs::token::{Punct, TokenValue};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, PartialEq)]
enum T {
    Id(String),
    Lit(String),
    P(&'static str),
}

fn punct(p: Punct) -> &'static str {
    use Punct::*;
    match p {
        AddAssign => "+=",
        SubAssign => "-=",
        MulAssign => "*=",
        DivAssign => "/=",
        ModAssign => "%=",
        LeftShiftAssign => "<<=",
        RightShiftAssign => ">>=",
        AndAssign => "&=",
        XorAssign => "^=",
        OrAssign => "|=",
        Increment => "++",
        Decrement => "--",
        LogicalAnd => "&&",
        LogicalOr => "||",
        LogicalXor => "^^",
        LessEqual => "<=",
        GreaterEqual => ">=",
        EqualEqual => "==",
        NotEqual => "!=",
        LeftShift => "<<",
        RightShift => ">>",
        LeftBrace => "{",
        RightBrace => "}",
        LeftParen => "(",
        RightParen => ")",
        LeftBracket => "[",
        RightBracket => "]",
        LeftAngle => "<",
        RightAngle => ">",
        Semicolon => ";",
        Comma => ",",
        Colon => ":",
        Dot => ".",
        Equal => "=",
        Bang => "!",
        Minus => "-",
        Tilde => "~",
        Plus => "+",
        Star => "*",
        Slash => "/",
        Percent => "%",
        Pipe => "|",
        Caret => "^",
        Ampersand => "&",
        Question => "?",
    }
}

fn float_text(v: f32) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

/// The shader's tokens after the preprocessor: macros expanded, `#if`s
/// decided, `#version`, `#extension` and `#pragma` dropped.
fn tokens(src: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    for item in Preprocessor::new(src) {
        let tok = item.map_err(|(e, loc)| format!("preprocessor: {e:?} at {loc:?}"))?;
        out.push(match tok.value {
            TokenValue::Ident(s) => T::Id(s),
            TokenValue::Integer(i) => {
                T::Lit(if i.signed { i.value.to_string() } else { format!("{}u", i.value) })
            }
            TokenValue::Float(f) => T::Lit(float_text(f.value)),
            TokenValue::Punct(p) => T::P(punct(p)),
            TokenValue::Version(_) | TokenValue::Extension(_) | TokenValue::Pragma(_) => continue,
        });
    }
    Ok(out)
}

fn is(t: &T, s: &str) -> bool {
    match t {
        T::Id(x) => x == s,
        T::P(p) => *p == s,
        T::Lit(_) => false,
    }
}

fn id(t: &T) -> Option<&str> {
    if let T::Id(s) = t {
        Some(s)
    } else {
        None
    }
}

/// Splits at top level: declarations end at `;`, a function at its closing
/// brace, a struct at the `;` after its brace.
fn statements(toks: Vec<T>) -> Vec<Vec<T>> {
    let mut out = Vec::new();
    let mut cur: Vec<T> = Vec::new();
    let mut depth = 0i32;
    for t in toks {
        let close = is(&t, "}");
        let semi = is(&t, ";");
        if is(&t, "{") {
            depth += 1;
        } else if close {
            depth -= 1;
        }
        cur.push(t);
        if depth == 0 && semi {
            out.push(std::mem::take(&mut cur));
        } else if depth == 0 && close {
            // A struct or an interface block goes on to its `;`.
            let decl = cur.first().map_or(false, |f| is(f, "struct") || is(f, "uniform") || is(f, "layout"))
                && !cur.iter().any(|t| is(t, "("));
            if !decl {
                out.push(std::mem::take(&mut cur));
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_commas(toks: &[T]) -> Vec<&[T]> {
    let mut parts = Vec::new();
    let mut depth = 0;
    let mut start = 0;
    for (i, t) in toks.iter().enumerate() {
        if is(t, "(") || is(t, "[") {
            depth += 1;
        } else if is(t, ")") || is(t, "]") {
            depth -= 1;
        } else if depth == 0 && is(t, ",") {
            parts.push(&toks[start..i]);
            start = i + 1;
        }
    }
    parts.push(&toks[start..]);
    parts
}

fn text(toks: &[T]) -> String {
    let mut s = String::new();
    for t in toks {
        match t {
            T::Id(x) | T::Lit(x) => s.push_str(x),
            T::P(p) => s.push_str(p),
        }
        s.push(if is(t, ";") || is(t, "{") || is(t, "}") { '\n' } else { ' ' });
    }
    s
}

fn lex(s: &str) -> Vec<T> {
    tokens(s).expect("a fragment of our own")
}

/// A sampler type: (`i`/`u` prefix, dimension, shadow).
fn sampler(ty: &str) -> Option<(&str, &str, bool)> {
    let (prefix, rest) = if let Some(r) = ty.strip_prefix("isampler") {
        ("i", r)
    } else if let Some(r) = ty.strip_prefix("usampler") {
        ("u", r)
    } else if let Some(r) = ty.strip_prefix("sampler") {
        ("", r)
    } else {
        return None;
    };
    let (dim, shadow) = match rest.strip_suffix("Shadow") {
        Some(d) => (d, true),
        None => (rest, false),
    };
    matches!(dim, "2D" | "3D" | "Cube" | "2DArray").then_some((prefix, dim, shadow))
}

fn columns(ty: &str) -> usize {
    match ty {
        "mat2" => 2,
        "mat3" => 3,
        "mat4" => 4,
        _ => 1,
    }
}

fn is_int(ty: &str) -> bool {
    matches!(ty, "int" | "uint" | "ivec2" | "ivec3" | "ivec4" | "uvec2" | "uvec3" | "uvec4")
}

/// A declarator: a name and, for an array, its size's tokens.
fn declarator(toks: &[T]) -> Result<(String, Vec<T>), String> {
    let name = toks.first().and_then(id).ok_or("a declaration without a name")?.to_string();
    let arr = if toks.len() > 1 { toks[1..].to_vec() } else { Vec::new() };
    Ok((name, arr))
}

fn array_len(arr: &[T]) -> Result<usize, String> {
    match arr {
        [T::P("["), T::Lit(n), T::P("]")] => n.trim_end_matches('u').parse().map_err(|_| format!("array size {n}")),
        _ => Err(format!("an array of samplers needs a constant size, not {}", text(arr))),
    }
}

#[derive(Default)]
struct Stage {
    structs: Vec<(String, Vec<T>)>,
    /// Statements other than the declarations rewritten here, in order.
    body: Vec<Vec<T>>,
    uniforms: Vec<(String, String, Vec<T>)>,
    samplers: Vec<(String, String, Option<usize>)>,
    inputs: Vec<(String, String, String, Vec<T>)>,
    outputs: Vec<(String, String, String, Vec<T>)>,
    /// Declarations kept as written (`layout(location = 0) out vec4 ...`).
    kept: Vec<Vec<T>>,
}

fn parse(src: &str) -> Result<Stage, String> {
    let mut toks = tokens(src)?;
    // Precision does not exist in WGSL: drop `precision ...;` and the qualifiers.
    let mut i = 0;
    let mut clean = Vec::with_capacity(toks.len());
    while i < toks.len() {
        if is(&toks[i], "precision") {
            while i < toks.len() && !is(&toks[i], ";") {
                i += 1;
            }
            i += 1;
            continue;
        }
        if is(&toks[i], "highp") || is(&toks[i], "mediump") || is(&toks[i], "lowp") {
            i += 1;
            continue;
        }
        // `const in float x` (a parameter): naga takes `in float x`.
        if is(&toks[i], "const") && toks.get(i + 1).map_or(false, |t| is(t, "in") || is(t, "out") || is(t, "inout")) {
            i += 1;
            continue;
        }
        clean.push(std::mem::replace(&mut toks[i], T::P(";")));
        i += 1;
    }
    let mut st = Stage::default();
    for s in statements(clean) {
        let first = s.first().and_then(id).unwrap_or("");
        let no_paren = !s.iter().any(|t| is(t, "(") || is(t, "{"));
        if first == "struct" {
            let name = s.get(1).and_then(id).ok_or("a struct without a name")?.to_string();
            st.structs.push((name, s));
            continue;
        }
        if first == "uniform" && s.iter().any(|t| is(t, "{")) {
            return Err("uniform blocks are not supported yet".into());
        }
        if first == "uniform" && no_paren {
            let ty = s.get(1).and_then(id).ok_or("a uniform without a type")?.to_string();
            for d in split_commas(&s[2..s.len() - 1]) {
                let (name, arr) = declarator(d)?;
                if sampler(&ty).is_some() {
                    let n = if arr.is_empty() { None } else { Some(array_len(&arr)?) };
                    st.samplers.push((name, ty.clone(), n));
                } else {
                    st.uniforms.push((name, ty.clone(), arr));
                }
            }
            continue;
        }
        let (qual, rest) = match first {
            "flat" | "smooth" | "centroid" => (first.to_string(), &s[1..]),
            _ => (String::new(), &s[..]),
        };
        let io = rest.first().and_then(id).unwrap_or("");
        if (io == "in" || io == "out") && no_paren && rest.len() >= 4 {
            let ty = rest.get(1).and_then(id).ok_or("an in/out without a type")?.to_string();
            for d in split_commas(&rest[2..rest.len() - 1]) {
                let (name, arr) = declarator(d)?;
                let entry = (qual.clone(), ty.clone(), name, arr);
                if io == "in" {
                    st.inputs.push(entry);
                } else {
                    st.outputs.push(entry);
                }
            }
            continue;
        }
        if first == "layout" {
            st.kept.push(s);
            continue;
        }
        st.body.push(s);
    }
    Ok(st)
}

/// What a program's uniforms, attributes and textures are, for the layer.
#[derive(Serialize, Debug, Default)]
#[serde(rename_all = "camelCase")]
pub struct Reflection {
    /// Bytes of the uniform buffer (binding 0), 0 when there are no uniforms.
    pub uniform_size: u32,
    /// Drawn as points: where the viewport's size in pixels goes (two `f32`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_viewport_offset: Option<u32>,
    pub uniforms: Vec<UniformInfo>,
    pub attributes: Vec<AttributeInfo>,
    pub textures: Vec<TextureInfo>,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct UniformInfo {
    /// The name as WebGL's `getActiveUniform` gives it (`lights[0].color`,
    /// `weights[0]` for an array of non-structs).
    pub name: String,
    /// GLSL type: `float`, `vec3`, `mat4`, `bool`, `ivec2`, ...
    #[serde(rename = "type")]
    pub ty: String,
    pub offset: u32,
    /// Elements: more than 1 for an array.
    pub count: u32,
    /// Bytes from one element to the next (arrays).
    pub stride: u32,
    /// Bytes from one matrix column to the next (matrices).
    pub column_stride: u32,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct AttributeInfo {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: String,
    /// First location; a matrix takes one location per column.
    pub location: u32,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TextureInfo {
    /// `map`, or `shadowMap[1]` for an element of an array.
    pub name: String,
    #[serde(rename = "type")]
    pub ty: String,
    pub texture_binding: u32,
    pub sampler_binding: u32,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Translated {
    pub vertex: String,
    pub fragment: String,
    #[serde(flatten)]
    pub reflection: Reflection,
}

fn replace_ident(toks: &mut Vec<T>, name: &str, with: &[T]) {
    let mut out = Vec::with_capacity(toks.len());
    for (i, t) in toks.iter().enumerate() {
        let after_dot = i > 0 && is(&toks[i - 1], ".");
        if !after_dot && is(t, name) {
            out.extend_from_slice(with);
        } else {
            out.push(t.clone());
        }
    }
    *toks = out;
}

/// `name[k]` (constant k) → the k-th texture and sampler.
fn replace_sampler_array(toks: &mut Vec<T>, name: &str, ty: &str) -> Result<(), String> {
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let after_dot = i > 0 && is(&toks[i - 1], ".");
        if !after_dot && is(&toks[i], name) {
            match (toks.get(i + 1), toks.get(i + 2), toks.get(i + 3)) {
                (Some(T::P("[")), Some(T::Lit(k)), Some(T::P("]"))) => {
                    let k = k.trim_end_matches('u');
                    out.extend(lex(&format!("{ty}({name}_{k}_t,{name}_{k}_s)")));
                    i += 4;
                    continue;
                }
                _ => return Err(format!("`{name}` is an array of samplers: WebGPU needs a constant index")),
            }
        }
        out.push(toks[i].clone());
        i += 1;
    }
    *toks = out;
    Ok(())
}

/// Functions that take samplers take a texture and a sampler for each.
fn split_sampler_params(body: &mut [Vec<T>], takes: &mut HashMap<String, ()>) {
    for s in body.iter_mut() {
        // `type name ( params ) { ... }` or a prototype ending in `;`.
        let (Some(T::Id(_)), Some(T::Id(fname)), Some(T::P("("))) = (s.first(), s.get(1), s.get(2)) else { continue };
        let fname = fname.clone();
        let mut depth = 0;
        let mut close = None;
        for (i, t) in s.iter().enumerate().skip(2) {
            if is(t, "(") {
                depth += 1;
            } else if is(t, ")") {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            }
        }
        let Some(close) = close else { continue };
        let params: Vec<Vec<T>> = split_commas(&s[3..close]).into_iter().map(|p| p.to_vec()).collect();
        if !params.iter().any(|p| p.iter().any(|t| id(t).map_or(false, |x| sampler(x).is_some()))) {
            continue;
        }
        takes.insert(fname, ());
        let mut new_params: Vec<T> = Vec::new();
        let mut locals = Vec::new();
        for (k, p) in params.iter().enumerate() {
            if k > 0 {
                new_params.push(T::P(","));
            }
            let p: Vec<T> = p.iter().filter(|t| !is(t, "in")).cloned().collect();
            match (p.first().and_then(id), p.get(1).and_then(id)) {
                (Some(ty), Some(n)) if sampler(ty).is_some() => {
                    let (pre, dim, shadow) = sampler(ty).unwrap();
                    new_params.extend(lex(&format!(
                        "{pre}texture{dim} {n}_pt, sampler{} {n}_ps",
                        if shadow { "Shadow" } else { "" }
                    )));
                    locals.push((n.to_string(), lex(&format!("{ty}({n}_pt,{n}_ps)"))));
                }
                _ => new_params.extend(p),
            }
        }
        let mut tail = s[close..].to_vec();
        for (n, with) in &locals {
            replace_ident(&mut tail, n, with);
        }
        let mut new = s[..3].to_vec();
        new.extend(new_params);
        new.extend(tail);
        *s = new;
    }
}

/// `f(sampler2D(a_t,a_s), ...)` where `f` takes the pair → `f(a_t,a_s, ...)`.
fn split_sampler_args(toks: Vec<T>, takes: &HashMap<String, ()>) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(toks.len());
    // For each open parenthesis: is it the call of a function that takes pairs?
    let mut calls: Vec<bool> = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let t = &toks[i];
        if is(t, "(") {
            let callee = out.last().and_then(id).map_or(false, |f| takes.contains_key(f));
            calls.push(callee);
        } else if is(t, ")") {
            calls.pop();
        }
        if calls.last() == Some(&true) && id(t).map_or(false, |x| sampler(x).is_some()) {
            if let (Some(T::P("(")), Some(a), Some(T::P(",")), Some(b), Some(T::P(")"))) =
                (toks.get(i + 1), toks.get(i + 2), toks.get(i + 3), toks.get(i + 4), toks.get(i + 5))
            {
                out.push(a.clone());
                out.push(T::P(","));
                out.push(b.clone());
                i += 6;
                continue;
            }
        }
        out.push(t.clone());
        i += 1;
    }
    out
}

fn glsl_type_of(module: &naga::Module, ty: naga::Handle<naga::Type>) -> String {
    let scalar = |s: naga::Scalar| match s.kind {
        naga::ScalarKind::Float => "",
        naga::ScalarKind::Sint => "i",
        naga::ScalarKind::Uint => "u",
        naga::ScalarKind::Bool => "b",
        _ => "?",
    };
    match &module.types[ty].inner {
        TypeInner::Scalar(s) => match s.kind {
            naga::ScalarKind::Float => "float".into(),
            naga::ScalarKind::Sint => "int".into(),
            naga::ScalarKind::Uint => "uint".into(),
            naga::ScalarKind::Bool => "bool".into(),
            _ => "?".into(),
        },
        TypeInner::Vector { size, scalar: s } => format!("{}vec{}", scalar(*s), *size as u8),
        TypeInner::Matrix { columns, rows, .. } => {
            if *columns as u8 == *rows as u8 {
                format!("mat{}", *columns as u8)
            } else {
                format!("mat{}x{}", *columns as u8, *rows as u8)
            }
        }
        _ => "?".into(),
    }
}

fn flatten(module: &naga::Module, ty: naga::Handle<naga::Type>, name: String, offset: u32, bools: &HashMap<String, ()>, out: &mut Vec<UniformInfo>) {
    let layouter = {
        let mut l = naga::proc::Layouter::default();
        let _ = l.update(module.to_ctx());
        l
    };
    flatten_with(module, &layouter, ty, name, offset, bools, out)
}

fn flatten_with(module: &naga::Module, layouter: &naga::proc::Layouter, ty: naga::Handle<naga::Type>, name: String, offset: u32, bools: &HashMap<String, ()>, out: &mut Vec<UniformInfo>) {
    match &module.types[ty].inner {
        TypeInner::Struct { members, .. } => {
            for m in members {
                let n = m.name.clone().unwrap_or_default();
                let full = if name.is_empty() { n } else { format!("{name}.{n}") };
                flatten_with(module, layouter, m.ty, full, offset + m.offset, bools, out);
            }
        }
        TypeInner::Array { base, size, stride } => {
            let count = match size {
                naga::ArraySize::Constant(n) => n.get(),
                _ => 0,
            };
            if matches!(module.types[*base].inner, TypeInner::Struct { .. }) {
                for k in 0..count {
                    flatten_with(module, layouter, *base, format!("{name}[{k}]"), offset + k * stride, bools, out);
                }
            } else {
                let mut info = leaf(module, layouter, *base, format!("{name}[0]"), offset, bools);
                info.count = count;
                info.stride = *stride;
                out.push(info);
            }
        }
        _ => out.push(leaf(module, layouter, ty, name, offset, bools)),
    }
}

fn leaf(module: &naga::Module, layouter: &naga::proc::Layouter, ty: naga::Handle<naga::Type>, name: String, offset: u32, bools: &HashMap<String, ()>) -> UniformInfo {
    let mut gl_ty = glsl_type_of(module, ty);
    let mut gl_name = name.clone();
    // A bool uniform is stored as an int named `<name>_b`.
    let base = name.split('[').next().unwrap_or("").rsplit('.').next().unwrap_or("").to_string();
    if let Some(stripped) = base.strip_suffix("_b") {
        if bools.contains_key(stripped) {
            gl_ty = gl_ty.replace("int", "bool").replace("ivec", "bvec");
            gl_name = name.replacen(&base, stripped, 1);
        }
    }
    let column_stride = match &module.types[ty].inner {
        TypeInner::Matrix { rows, scalar, .. } => {
            naga::proc::Alignment::from(*rows) * (scalar.width as u32)
        }
        _ => 0,
    };
    let _ = layouter;
    UniformInfo { name: gl_name, ty: gl_ty, offset, count: 1, stride: 0, column_stride }
}

const POINT_CORNERS: &str = "const vec2 pointCorner_[6] = vec2[6](vec2(-1.0,-1.0), vec2(1.0,-1.0), vec2(-1.0,1.0), vec2(-1.0,1.0), vec2(1.0,-1.0), vec2(1.0,1.0));";

/// `modf`, which naga's GLSL frontend does not have (three.js packs depth with it).
fn modf() -> String {
    ["float", "vec2", "vec3", "vec4"]
        .iter()
        .map(|t| format!("{t} modf({t} x, out {t} whole) {{ whole = trunc(x); return x - whole; }}\n"))
        .collect()
}

/// Translates a WebGL 2 program. With `points`, the vertex shader draws each
/// point as a quad: 6 vertices per point, attributes stepping per instance.
pub fn translate(vs: &str, fs: &str, points: bool) -> Result<Translated, String> {
    let mut v = parse(vs).map_err(|e| format!("vertex shader: {e}"))?;
    let mut f = parse(fs).map_err(|e| format!("fragment shader: {e}"))?;

    // One uniform block for both stages, so both read the same buffer.
    let mut uniforms: Vec<(String, String, Vec<T>)> = Vec::new();
    for u in v.uniforms.iter().chain(f.uniforms.iter()) {
        match uniforms.iter().find(|x| x.0 == u.0) {
            Some(x) if x.1 != u.1 || x.2 != u.2 => return Err(format!("uniform `{}` has different types in the two shaders", u.0)),
            Some(_) => {}
            None => uniforms.push(u.clone()),
        }
    }
    let mut samplers: Vec<(String, String, Option<usize>)> = Vec::new();
    for s in v.samplers.iter().chain(f.samplers.iter()) {
        if !samplers.iter().any(|x| x.0 == s.0) {
            samplers.push(s.clone());
        }
    }
    // Struct types the block uses must be known in both stages.
    let mut structs: Vec<(String, Vec<T>)> = Vec::new();
    for s in v.structs.iter().chain(f.structs.iter()) {
        if !structs.iter().any(|x| x.0 == s.0) {
            structs.push(s.clone());
        }
    }
    let mut bools = HashMap::new();
    let mut block = String::new();
    for (name, ty, arr) in &uniforms {
        if ty == "bool" {
            bools.insert(name.clone(), ());
            block.push_str(&format!("int {name}_b {};\n", text(arr)));
        } else {
            block.push_str(&format!("{ty} {name} {};\n", text(arr)));
        }
    }
    // Last, so the program's own uniforms have the same offsets drawn as
    // points or not.
    if points {
        block.push_str("vec2 pointViewport_;\n");
    }
    let mut tex_decl = String::new();
    let mut textures = Vec::new();
    let mut binding = 1u32;
    for (name, ty, n) in &samplers {
        let (pre, dim, shadow) = sampler(ty).unwrap();
        let samp = if shadow { "samplerShadow" } else { "sampler" };
        let elems: Vec<Option<usize>> = match n {
            Some(n) => (0..*n).map(Some).collect(),
            None => vec![None],
        };
        for k in elems {
            let (ident, gl_name) = match k {
                Some(k) => (format!("{name}_{k}"), format!("{name}[{k}]")),
                None => (name.clone(), name.clone()),
            };
            tex_decl.push_str(&format!("layout(set=0,binding={binding}) uniform {pre}texture{dim} {ident}_t;\n"));
            tex_decl.push_str(&format!("layout(set=0,binding={}) uniform {samp} {ident}_s;\n", binding + 1));
            textures.push(TextureInfo { name: gl_name, ty: ty.clone(), texture_binding: binding, sampler_binding: binding + 1 });
            binding += 2;
        }
    }

    // Attributes: locations in order; a matrix takes one per column.
    let mut attributes = Vec::new();
    let mut attr_decl = String::new();
    let mut attr_renames: Vec<(String, Vec<T>)> = Vec::new();
    let mut loc = 0u32;
    for (_, ty, name, arr) in &v.inputs {
        if !arr.is_empty() {
            return Err(format!("attribute `{name}` is an array"));
        }
        attributes.push(AttributeInfo { name: name.clone(), ty: ty.clone(), location: loc });
        let n = columns(ty);
        if n > 1 {
            for c in 0..n {
                attr_decl.push_str(&format!("layout(location={}) in vec{n} {name}_c{c};\n", loc + c as u32));
            }
            let cols: Vec<String> = (0..n).map(|c| format!("{name}_c{c}")).collect();
            attr_renames.push((name.clone(), lex(&format!("{ty}({})", cols.join(",")))));
            loc += n as u32;
        } else {
            attr_decl.push_str(&format!("layout(location={loc}) in {ty} {name};\n"));
            loc += 1;
        }
    }
    // Varyings: matched by name.
    let mut varyings: BTreeMap<String, u32> = BTreeMap::new();
    let mut next = 0u32;
    let mut vary = |name: &str| -> u32 {
        *varyings.entry(name.to_string()).or_insert_with(|| {
            let l = next;
            next += 1;
            l
        })
    };
    let mut vout = String::new();
    for (q, ty, name, arr) in &v.outputs {
        let q = if is_int(ty) { "flat" } else { q.as_str() };
        vout.push_str(&format!("layout(location={}) {q} out {ty} {name} {};\n", vary(name), text(arr)));
    }
    let mut fin = String::new();
    for (q, ty, name, arr) in &f.inputs {
        // Never written by the vertex shader: undefined in WebGL, and Direct3D 12 refuses the
        // pipeline. A plain variable, which is zero.
        if !v.outputs.iter().any(|o| &o.2 == name) {
            fin.push_str(&format!("{ty} {name} {};\n", text(arr)));
            continue;
        }
        let q = if is_int(ty) { "flat" } else { q.as_str() };
        fin.push_str(&format!("layout(location={}) {q} in {ty} {name} {};\n", vary(name), text(arr)));
    }
    let mut fout = String::new();
    for (k, (_, ty, name, arr)) in f.outputs.iter().enumerate() {
        fout.push_str(&format!("layout(location={k}) out {ty} {name} {};\n", text(arr)));
    }
    let point_coord = next;

    let mut out = Vec::new();
    for (stage, st) in [(ShaderStage::Vertex, &mut v), (ShaderStage::Fragment, &mut f)] {
        let mut takes = HashMap::new();
        split_sampler_params(&mut st.body, &mut takes);
        let mut code: Vec<T> = st.body.concat();
        for (name, ty, n) in &samplers {
            if n.is_some() {
                replace_sampler_array(&mut code, name, ty)?;
            } else {
                replace_ident(&mut code, name, &lex(&format!("{ty}({name}_t,{name}_s)")));
            }
        }
        for b in bools.keys() {
            replace_ident(&mut code, b, &lex(&format!("({b}_b != 0)")));
        }
        let mut code = split_sampler_args(code, &takes);
        replace_ident(&mut code, "gl_VertexID", &lex("int(gl_VertexIndex)"));
        replace_ident(&mut code, "gl_InstanceID", &lex("int(gl_InstanceIndex)"));

        let mut src = String::from("#version 450\n");
        for (name, s) in &structs {
            // The block's structs: those this stage does not declare itself go first.
            if !st.structs.iter().any(|x| &x.0 == name) {
                src.push_str(&text(s));
            }
        }
        for (_, s) in &st.structs {
            src.push_str(&text(s));
        }
        if !block.is_empty() {
            src.push_str(&format!("layout(set=0,binding=0,std430) readonly buffer U {{\n{block}}};\n"));
        }
        src.push_str(&tex_decl);
        let mut tail = String::new();
        if stage == ShaderStage::Vertex {
            src.push_str(&attr_decl);
            src.push_str(&vout);
            for (name, with) in &attr_renames {
                replace_ident(&mut code, name, with);
            }
            replace_ident(&mut code, "main", &lex("main_webgl_"));
            if points {
                replace_ident(&mut code, "gl_PointSize", &lex("pointSize_"));
                src.push_str("float pointSize_ = 1.0;\n");
                src.push_str(POINT_CORNERS);
                src.push_str(&format!("\nlayout(location={point_coord}) out vec2 pointCoord_;\n"));
                tail.push_str(
                    "void main() { main_webgl_();\n\
                     vec2 c = pointCorner_[gl_VertexIndex % 6];\n\
                     gl_Position.xy += c * pointSize_ / pointViewport_ * gl_Position.w;\n\
                     pointCoord_ = vec2(c.x, -c.y) * 0.5 + 0.5;\n",
                );
            } else {
                replace_ident(&mut code, "gl_PointSize", &lex("pointSize_"));
                src.push_str("float pointSize_ = 1.0;\n");
                tail.push_str("void main() { main_webgl_();\n");
            }
            tail.push_str("gl_Position.y = -gl_Position.y;\ngl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;\n}\n");
        } else {
            src.push_str(&fin);
            src.push_str(&fout);
            for k in &st.kept {
                src.push_str(&text(k));
            }
            if !points {
                // Not drawn as points: WebGL leaves gl_PointCoord undefined.
                replace_ident(&mut code, "gl_PointCoord", &lex("vec2(0.5)"));
            } else if code.iter().any(|t| is(t, "gl_PointCoord")) {
                src.push_str(&format!("layout(location={point_coord}) in vec2 pointCoord_;\n"));
                replace_ident(&mut code, "gl_PointCoord", &lex("pointCoord_"));
            }
        }
        if code.iter().any(|t| is(t, "modf")) {
            src.push_str(&modf());
        }
        src.push_str(&text(&code));
        src.push_str(&tail);

        let module = glsl::Frontend::default()
            .parse(&glsl::Options::from(stage), &src)
            .map_err(|e| format!("{} shader: {}", if stage == ShaderStage::Vertex { "vertex" } else { "fragment" }, e.emit_to_string(&src)))?;
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .map_err(|e| format!("{} shader: {}", if stage == ShaderStage::Vertex { "vertex" } else { "fragment" }, e.emit_to_string(&src)))?;
        let wgsl = naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty())
            .map_err(|e| format!("WGSL: {e}"))?;
        out.push((wgsl, module));
    }

    let mut reflection = Reflection { attributes, textures, ..Default::default() };
    // The block's layout, from whichever stage has it (both are the same).
    for (_, module) in &out {
        if let Some((_, g)) = module.global_variables.iter().find(|(_, g)| matches!(g.space, naga::AddressSpace::Storage { .. }) && g.binding.as_ref().map_or(false, |b| b.binding == 0)) {
            let mut list = Vec::new();
            flatten(module, g.ty, String::new(), 0, &bools, &mut list);
            let mut layouter = naga::proc::Layouter::default();
            let _ = layouter.update(module.to_ctx());
            reflection.uniform_size = layouter[g.ty].size;
            reflection.point_viewport_offset = list.iter().find(|u| u.name.starts_with("pointViewport_")).map(|u| u.offset);
            reflection.uniforms = list.into_iter().filter(|u| !u.name.starts_with("pointViewport_")).collect();
            break;
        }
    }
    let mut out = out.into_iter();
    Ok(Translated { vertex: out.next().unwrap().0, fragment: out.next().unwrap().0, reflection })
}

#[cfg(test)]
mod tests {
    use super::*;

    const VS: &str = "#version 300 es
precision highp float;
#define attribute in
#define varying out
uniform mat4 modelViewMatrix;
uniform mat4 projectionMatrix;
uniform bool flipped;
uniform float weights[3];
attribute vec3 position;
attribute mat4 instanceMatrix;
varying vec2 vUv;
varying float vW;
void main() {
  vUv = position.xy;
  vW = weights[1];
  gl_PointSize = 4.0;
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, flipped ? -1.0 : 1.0);
}";
    const FS: &str = "#version 300 es
precision mediump float;
precision mediump sampler2DArray;
#define varying in
layout(location = 0) out highp vec4 pc_fragColor;
#define gl_FragColor pc_fragColor
struct Light { vec3 color; float power; };
uniform Light lights[2];
uniform sampler2D map;
uniform sampler2DShadow shadows[2];
varying vec2 vUv;
varying float vW;
float shade(sampler2DShadow s, vec3 c) { return texture(s, c); }
void main() {
  float sh = shade(shadows[0], vec3(vUv, 0.5)) + shade(shadows[1], vec3(vUv, 0.5));
  gl_FragColor = texture(map, vUv) * vec4(lights[1].color * lights[0].power * sh * vW, 1.0);
}";

    #[test]
    fn translates_a_program() {
        let t = translate(VS, FS, false).unwrap();
        assert!(t.vertex.contains("@vertex"), "{}", t.vertex);
        assert!(t.fragment.contains("@fragment"), "{}", t.fragment);
        let names: Vec<&str> = t.reflection.uniforms.iter().map(|u| u.name.as_str()).collect();
        assert_eq!(names, ["modelViewMatrix", "projectionMatrix", "flipped", "weights[0]", "lights[0].color", "lights[0].power", "lights[1].color", "lights[1].power"]);
        let flipped = &t.reflection.uniforms[2];
        assert_eq!((flipped.ty.as_str(), flipped.offset), ("bool", 128));
        let w = &t.reflection.uniforms[3];
        assert_eq!((w.count, w.stride), (3, 4));
        assert_eq!(t.reflection.uniforms[0].column_stride, 16);
        let a: Vec<(&str, u32)> = t.reflection.attributes.iter().map(|a| (a.name.as_str(), a.location)).collect();
        assert_eq!(a, [("position", 0), ("instanceMatrix", 1)]);
        let tex: Vec<(&str, u32, u32)> = t.reflection.textures.iter().map(|x| (x.name.as_str(), x.texture_binding, x.sampler_binding)).collect();
        assert_eq!(tex, [("map", 1, 2), ("shadows[0]", 3, 4), ("shadows[1]", 5, 6)]);
        assert!(t.reflection.uniform_size > 0);
    }

    #[test]
    fn translates_points() {
        let fs = FS.replace("texture(map, vUv)", "texture(map, gl_PointCoord)");
        let t = translate(VS, &fs, true).unwrap();
        assert!(t.vertex.contains("pointViewport"), "{}", t.vertex);
        assert!(!t.reflection.uniforms.iter().any(|u| u.name.starts_with("pointViewport_")));
        // The program's uniforms are where they are without points; the viewport comes after them.
        let plain = translate(VS, &fs, false).unwrap();
        let offsets = |t: &Translated| t.reflection.uniforms.iter().map(|u| (u.name.clone(), u.offset)).collect::<Vec<_>>();
        assert_eq!(offsets(&t), offsets(&plain));
        assert!(t.reflection.point_viewport_offset.unwrap() >= plain.reflection.uniform_size);
        assert!(plain.reflection.point_viewport_offset.is_none());
    }

    #[test]
    fn translates_modf() {
        let fs = FS.replace("float sh =", "float whole; vec2 w2; float part = modf(vW, whole) + modf(vUv, w2).x + whole + w2.y; float sh = part +");
        translate(VS, &fs, false).unwrap();
    }

    #[test]
    fn a_varying_the_vertex_shader_does_not_write_is_no_input() {
        let fs = FS.replace("varying float vW;", "varying float vW;\nvarying vec3 vUnwritten;").replace("float sh =", "float sh = vUnwritten.x +");
        let t = translate(VS, &fs, false).unwrap();
        assert_eq!(t.fragment.matches("@location").count(), 3, "vUv, vW and the color: {}", t.fragment);
    }

    #[test]
    fn reports_errors() {
        let e = translate(VS, "#version 300 es\nvoid main() { undefinedCall(); }", false).unwrap_err();
        assert!(e.starts_with("fragment shader:"), "{e}");
        let e = translate(VS, &FS.replace("shadows[0]", "shadows[int(vW)]"), false).unwrap_err();
        assert!(e.contains("constant index"), "{e}");
    }

    /// Every program in a JSON capture (`[{vs, fs}]`), when
    /// `WEBGL_CAPTURE` names one.
    #[test]
    fn translates_a_capture() {
        let Ok(path) = std::env::var("WEBGL_CAPTURE") else { return };
        #[derive(serde::Deserialize)]
        struct P {
            vs: String,
            fs: String,
        }
        let list: Vec<P> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut failed = Vec::new();
        for (i, p) in list.iter().enumerate() {
            let points = p.vs.contains("gl_PointSize");
            for pts in [false, points] {
                if let Err(e) = translate(&p.vs, &p.fs, pts) {
                    failed.push(format!("{i} (points {pts}): {}", e.lines().take(6).collect::<Vec<_>>().join(" | ")));
                }
            }
        }
        assert!(failed.is_empty(), "{} of {} failed:\n{}", failed.len(), list.len(), failed.join("\n"));
    }
}
