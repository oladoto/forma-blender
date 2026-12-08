//! Candidate A (Forma-Pipe): In-distribution declarative/pipeline modeling dialect.
//!
//! Grammar overview:
//!   stmt  := ID '=' expr | expr
//!   expr  := pipe_item ('|' pipe_item)*
//!   item  := call | ID | scalar_expr | tuple | list
//!   call  := ID '(' [arg (',' arg)*] ')'
//!   arg   := [ID '='] expr

use forma_core::boolean::BoolOp;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::f64::consts::PI;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Pipe,
    Plus,
    Minus,
    Star,
    Slash,
    Newline,
    Eof,
}

fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut line = 1usize;
    let mut depth = 0i32;

    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == '\\' && i + 1 < chars.len() && chars[i + 1] == '\n' {
            i += 2;
            line += 1;
            continue;
        }
        if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '\n' {
            line += 1;
            i += 1;
            if depth == 0 {
                // Peek ahead: if next non-space/comment char is '|', skip newline (multi-line pipeline!)
                let mut k = i;
                while k < chars.len() {
                    if chars[k] == ' ' || chars[k] == '\t' || chars[k] == '\r' || chars[k] == '\n' {
                        k += 1;
                    } else if chars[k] == '#' {
                        while k < chars.len() && chars[k] != '\n' {
                            k += 1;
                        }
                    } else {
                        break;
                    }
                }
                if k < chars.len() && chars[k] == '|' {
                    continue;
                }
                out.push((Tok::Newline, line));
            }
            continue;
        }
        match c {
            '(' => { depth += 1; out.push((Tok::LParen, line)); i += 1; }
            ')' => { depth -= 1; out.push((Tok::RParen, line)); i += 1; }
            '[' => { depth += 1; out.push((Tok::LBracket, line)); i += 1; }
            ']' => { depth -= 1; out.push((Tok::RBracket, line)); i += 1; }
            ',' => { out.push((Tok::Comma, line)); i += 1; }
            '=' => { out.push((Tok::Eq, line)); i += 1; }
            '|' => { out.push((Tok::Pipe, line)); i += 1; }
            '+' => { out.push((Tok::Plus, line)); i += 1; }
            '-' => { out.push((Tok::Minus, line)); i += 1; }
            '*' => { out.push((Tok::Star, line)); i += 1; }
            '/' => { out.push((Tok::Slash, line)); i += 1; }
            ';' => { out.push((Tok::Newline, line)); i += 1; }
            '"' | '\'' => {
                let q = c;
                i += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != q {
                    s.push(chars[i]);
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(format!("line {line}: unterminated string literal"));
                }
                i += 1;
                out.push((Tok::Str(s), line));
            }
            c if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) => {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E'
                        || ((chars[i] == '+' || chars[i] == '-')
                            && i > start
                            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
                {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let v: f64 = s.parse().map_err(|_| format!("line {line}: invalid number '{s}'"))?;
                out.push((Tok::Num(v), line));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                out.push((Tok::Ident(s), line));
            }
            _ => return Err(format!("line {line}: unexpected character '{c}'")),
        }
    }
    out.push((Tok::Eof, line));
    Ok(out)
}

#[derive(Debug, Clone)]
enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Mesh(PolyMesh),
}

/// Resolve `pivot=` for rot/scale: `origin` (default), `center` (bbox centre), `base` (bbox bottom
/// centre) or an explicit `(x,y,z)`.
fn pivot_point(mesh: &PolyMesh, kw: &std::collections::HashMap<String, Val>, ctx: &str) -> Result<Vec3, String> {
    let Some(v) = kw.get("pivot").or_else(|| kw.get("about")) else {
        return Ok(Vec3::ZERO);
    };
    let bb = mesh.aabb();
    match v {
        Val::Str(s) => match s.as_str() {
            "origin" => Ok(Vec3::ZERO),
            "center" | "centre" if bb.is_valid() => Ok(bb.center()),
            "base" | "bottom" if bb.is_valid() => {
                let c = bb.center();
                Ok(Vec3::new(c.x, c.y, bb.min.z))
            }
            "center" | "centre" | "base" | "bottom" => Ok(Vec3::ZERO),
            other => Err(format!("{ctx}: pivot '{other}' (use origin|center|base|(x,y,z))")),
        },
        other => other.as_vec3(ctx),
    }
}

impl Val {
    fn as_num(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Val::Num(n) => Ok(*n),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => Err(format!("{ctx}: expected bool")),
        }
    }
    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Val::Str(s) => Ok(s.as_str()),
            _ => Err(format!("{ctx}: expected string")),
        }
    }
    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => Err(format!("{ctx}: expected 3-tuple (x, y, z)")),
        }
    }
    fn as_vec3_list(&self, ctx: &str) -> Result<Vec<Vec3>, String> {
        match self {
            Val::List(v) if v.len() == 3 && matches!(v[0], Val::Num(_)) => {
                Ok(vec![self.as_vec3(ctx)?])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_vec3(ctx)?);
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected (x,y,z) or [(x,y,z), ...]")),
        }
    }
    fn as_vec2_list(&self, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return Err(format!("{ctx}: expected list of (a, b) pairs")),
                    }
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected list of (a, b) pairs")),
        }
    }
    fn as_mesh(&self, ctx: &str) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok(m.clone()),
            _ => Err(format!("{ctx}: expected mesh")),
        }
    }
}

const MAX_PARSE_DEPTH: usize = 64;
const MAX_STATEMENTS: usize = 256;
const MAX_BATCH_POINTS: usize = 64;

fn check_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{ctx}: non-finite numeric result ({v})"))
    }
}

struct Parser<'a> {
    toks: Vec<(Tok, usize)>,
    pos: usize,
    depth: usize,
    stmts: usize,
    scene: &'a mut Scene,
    vars: HashMap<String, Val>,
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return Err(format!("line {}: expression nesting exceeds limit ({MAX_PARSE_DEPTH})", self.line()));
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].0
    }
    fn line(&self) -> usize {
        self.toks[self.pos].1
    }
    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].0.clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek() == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!("line {}: expected {:?}, got {:?}", self.line(), expected, self.peek()))
        }
    }

    fn run(&mut self) -> Result<(), String> {
        while !matches!(self.peek(), Tok::Eof) {
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            self.stmts += 1;
            if self.stmts > MAX_STATEMENTS {
                return Err(format!("script exceeds maximum statement limit ({MAX_STATEMENTS})"));
            }
            self.parse_stmt()?;
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
        }
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<(), String> {
        // Check `ID = expr`
        if let Tok::Ident(name) = self.peek().clone() {
            if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                self.bump(); // ident
                self.bump(); // '='
                let val = self.parse_pipe()?;
                if let Val::Mesh(ref m) = val {
                    self.scene.set_part(name.clone(), m.clone()).map_err(|e| e.to_string())?;
                }
                self.vars.insert(name, val);
                return Ok(());
            }
        }
        let val = self.parse_pipe()?;
        // If a standalone expression evaluates to a mesh and scene has no parts yet, keep it as "result"
        if let Val::Mesh(m) = val {
            if self.scene.part_names().is_empty() {
                self.scene.set_part("result", m).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn parse_pipe(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = (|| {
            let mut cur = self.parse_add()?;
            while matches!(self.peek(), Tok::Pipe) {
                self.bump();
                let line = self.line();
                let op_name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => return Err(format!("line {line}: expected op name after '|', got {other:?}")),
                };
                let (pos_args, kw_args) = self.parse_call_args()?;
                let base = cur.as_mesh(&format!("line {line}: pipe into '{op_name}'"))?;
                let next_mesh = self.apply_pipe_op(base, &op_name, pos_args, kw_args, line)?;
                cur = Val::Mesh(next_mesh);
            }
            Ok(cur)
        })();
        self.leave();
        res
    }

    fn parse_add(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            let op = self.bump();
            let rhs = self.parse_mul()?;
            let a = lhs.as_num("arithmetic")?;
            let b = rhs.as_num("arithmetic")?;
            let r = if op == Tok::Plus { a + b } else { a - b };
            lhs = Val::Num(check_finite(r, "arithmetic")?);
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(self.peek(), Tok::Star | Tok::Slash) {
            let op = self.bump();
            let rhs = self.parse_unary()?;
            let a = lhs.as_num("arithmetic")?;
            let b = rhs.as_num("arithmetic")?;
            let r = if op == Tok::Star { a * b } else { a / b };
            lhs = Val::Num(check_finite(r, "arithmetic")?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            self.bump();
            let v = self.parse_unary()?;
            Ok(Val::Num(-v.as_num("unary '-'")?))
        } else if matches!(self.peek(), Tok::Plus) {
            self.bump();
            self.parse_unary()
        } else {
            self.parse_atom()
        };
        self.leave();
        res
    }

    fn parse_atom(&mut self) -> Result<Val, String> {
        let line = self.line();
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
                if matches!(self.peek(), Tok::RParen) {
                    self.bump();
                    return Ok(Val::List(Vec::new()));
                }
                let first = self.parse_pipe()?;
                if matches!(self.peek(), Tok::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        if matches!(self.peek(), Tok::RParen) {
                            break;
                        }
                        items.push(self.parse_pipe()?);
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Val::List(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_pipe()?);
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Val::List(items))
            }
            Tok::Ident(id) => {
                if matches!(self.peek(), Tok::LParen) {
                    let (pos_args, kw_args) = self.parse_call_args()?;
                    return self.eval_call(&id, pos_args, kw_args, line);
                }
                match id.as_str() {
                    "true" | "True" => Ok(Val::Bool(true)),
                    "false" | "False" => Ok(Val::Bool(false)),
                    "pi" | "PI" => Ok(Val::Num(PI)),
                    _ => {
                        if let Some(v) = self.vars.get(&id) {
                            Ok(v.clone())
                        } else if let Ok(m) = self.scene.get_part(&id) {
                            Ok(Val::Mesh((**m).clone()))
                        } else if matches!(
                            id.as_str(),
                            "vertical"
                                | "horizontal"
                                | "top_rim"
                                | "bottom_rim"
                                | "outer_rim"
                                | "rim"
                                | "sharp"
                                | "boundary"
                                | "all"
                                | "top"
                                | "bottom"
                                | "front"
                                | "back"
                                | "left"
                                | "right"
                                | "sides"
                                | "side"
                                | "x"
                                | "y"
                                | "z"
                                | "min"
                                | "center"
                                | "centre"
                                | "base"
                                | "origin"
                                | "mid"
                                | "max"
                        ) {
                            Ok(Val::Str(id))
                        } else {
                            Err(format!("line {line}: unknown identifier '{id}'"))
                        }
                    }
                }
            }
            other => Err(format!("line {line}: unexpected token {other:?}")),
        }
    }

    fn parse_call_args(&mut self) -> Result<(Vec<Val>, HashMap<String, Val>), String> {
        self.expect(&Tok::LParen)?;
        let mut pos_args = Vec::new();
        let mut kw_args = HashMap::new();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            if let Tok::Ident(k) = self.peek().clone() {
                if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                    self.bump();
                    self.bump();
                    let v = self.parse_pipe()?;
                    kw_args.insert(k, v);
                } else {
                    pos_args.push(self.parse_pipe()?);
                }
            } else {
                pos_args.push(self.parse_pipe()?);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok((pos_args, kw_args))
    }

    fn eval_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}: {name}()");
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for &k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(&ctx);
                }
            }
            if idx < pos.len() {
                pos[idx].as_num(&ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };

        // Math helpers & spatial inspection queries
        match name {
            "sqrt" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sqrt(), "sqrt")?)),
            "sin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sin(), "sin")?)),
            "cos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.cos(), "cos")?)),
            "asin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.asin(), "asin")?)),
            "acos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.acos(), "acos")?)),
            "abs" => return Ok(Val::Num(get_num(0, "x", None)?.abs())),
            "deg" => return Ok(Val::Num(get_num(0, "x", None)?.to_degrees())),
            "rad" => return Ok(Val::Num(get_num(0, "x", None)?.to_radians())),
            "bezier" => {
                let ctrl = kw.get("points").or_else(|| kw.get("pts")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let segs = get_num_any(1, &["segs", "segments"], Some(24.0))? as usize;
                let pts = forma_core::curves::eval_bezier_3d(&ctrl, segs).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "nurbs" | "bspline" => {
                let ctrl = kw.get("points").or_else(|| kw.get("pts")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?.as_vec3_list(&ctx)?;
                let degree = get_num_any(1, &["degree", "deg"], Some(3.0))? as usize;
                let segs = get_num_any(2, &["segs", "segments"], Some(32.0))? as usize;
                let weights: Option<Vec<f64>> = kw.get("weights").map(|v| match v {
                    Val::List(items) => items.iter().map(|it| it.as_num(&ctx)).collect::<Result<Vec<_>, _>>(),
                    _ => Err(format!("{ctx}: weights must be list of numbers")),
                }).transpose()?;
                let pts = forma_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(pts.into_iter().map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])).collect()));
            }
            "clearance" => {
                let ma = pos.first().or_else(|| kw.get("a")).ok_or(format!("{ctx}: missing part a"))?.as_mesh(&ctx)?;
                let mb = pos.get(1).or_else(|| kw.get("b")).ok_or(format!("{ctx}: missing part b"))?.as_mesh(&ctx)?;
                let rep = forma_core::spatial::clearance(&ma, &mb);
                self.scene.push_note(rep.summary("a", "b"));
                return Ok(Val::Num(rep.min_distance));
            }
            "critique" => {
                let m = pos.first().or_else(|| kw.get("part")).ok_or(format!("{ctx}: missing part"))?.as_mesh(&ctx)?;
                let notes = forma_core::critique::critique(&m);
                let loose = notes.iter().filter(|n| !n.starts_with("OK")).count();
                for n in notes {
                    self.scene.push_note(format!("critique: {n}"));
                }
                return Ok(Val::Num(loose as f64));
            }
            "section" => {
                let m = pos.first().or_else(|| kw.get("part")).ok_or(format!("{ctx}: missing part"))?.as_mesh(&ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let rep = forma_core::spatial::section_z(&m, z);
                self.scene.push_note(rep.summary("part"));
                return Ok(Val::Num(rep.area));
            }
            "checkpoint" => {
                let tag = pos.first().or_else(|| kw.get("name")).ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                let tag = pos.first().or_else(|| kw.get("name")).ok_or(format!("{ctx}: missing tag"))?.as_str(&ctx)?;
                self.scene.rollback(tag).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "undo" => {
                self.scene.undo().map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            "del" | "remove" => {
                let target = pos.first().or_else(|| kw.get("name")).ok_or(format!("{ctx}: missing part name"))?.as_str(&ctx)?;
                self.scene.remove_part(target).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Bool(true));
            }
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), bevel(nut, top_rim, 0.1)
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "bevel" | "shell"
            | "extrude" | "inset" | "subsurf" | "subdiv" | "move" | "translate" | "rot"
            | "rotate" | "scale" | "align_z0" | "align" | "on" | "place_on" | "mirror"
            | "pattern_linear" | "pattern_radial" | "array" | "radial"
            | "mat" | "material" | "color" | "gradient" => {
                if pos.is_empty() {
                    return Err(format!("{ctx}: requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let base = rest.remove(0).as_mesh(&ctx)?;
                let out = self.apply_pipe_op(base, name, rest, kw, line)?;
                return Ok(Val::Mesh(out));
            }
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut mesh = match name {
            "box" => {
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                forma_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                let segs = get_num_any(2, &["segs", "segments", "sides"], Some(32.0))? as usize;
                let mut m = forma_core::primitives::make_cylinder(r, h, segs, op_id);
                let axis = kw
                    .get("axis")
                    .or_else(|| pos.get(3))
                    .and_then(|v| v.as_str(&ctx).ok())
                    .unwrap_or("z");
                match axis.to_lowercase().as_str() {
                    "x" => m.rotate_deg(0.0, 90.0, 0.0),
                    "y" => m.rotate_deg(90.0, 0.0, 0.0),
                    _ => {}
                }
                m
            }
            "cone" | "frustum" => {
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                let segs = get_num_any(3, &["segs", "segments"], Some(32.0))? as usize;
                let mut m = forma_core::primitives::make_cone(r0, r1, h, segs, op_id);
                if let Some(ax) = kw.get("axis").and_then(|v| v.as_str(&ctx).ok()) {
                    match ax.to_lowercase().as_str() {
                        "x" => m.rotate_deg(0.0, 90.0, 0.0),
                        "y" => m.rotate_deg(90.0, 0.0, 0.0),
                        _ => {}
                    }
                }
                m
            }
            "sphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let segs = get_num_any(1, &["segs", "segments"], Some(32.0))? as usize;
                forma_core::primitives::make_sphere(r, segs, (segs / 2).max(12), op_id)
            }
            "torus" => {
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                let segs = get_num_any(2, &["segs", "segments"], Some(32.0))? as usize;
                forma_core::primitives::make_torus(maj, min, segs, (segs / 2).max(12), op_id)
            }
            "revolve" => {
                let prof_val = kw
                    .get("profile")
                    .or_else(|| kw.get("points"))
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing profile list"))?;
                let prof = prof_val.as_vec2_list(&ctx)?;
                let segs = get_num_any(1, &["segs", "segments"], Some(32.0))? as usize;
                forma_core::primitives::make_revolve(&prof, segs, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "arc_tube" => {
                let center = if let Some(v) = kw.get("center").or_else(|| kw.get("at")).or_else(|| pos.first()) {
                    v.as_vec3(&ctx)?
                } else {
                    Vec3::ZERO
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))? as usize;
                forma_core::primitives::make_arc_tube(center, rx, rz, start, end, r, segs, 12, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "tube" => {
                let pts = kw
                    .get("points")
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec3_list(&ctx)?;
                let r = get_num_any(1, &["r", "radius"], Some(0.08))?;
                let segs = get_num_any(2, &["segs", "segments"], Some(12.0))? as usize;
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::primitives::make_tube(&pts, r, segs, closed, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "extrude2d" => {
                let pts = kw
                    .get("points")
                    .or_else(|| kw.get("pts"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec2_list(&ctx)?;
                let z0 = get_num(1, "z0", Some(0.0))?;
                let z1 = get_num(2, "z1", Some(1.0))?;
                if let Some(holes_v) = kw.get("holes") {
                    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();
                    if let Val::List(items) = holes_v {
                        for h in items {
                            holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                    forma_core::curves::make_extrude_2d_with_holes(&pts, &holes, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    forma_core::primitives::make_extrude_2d(&pts, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "pipe" | "hollow_cyl" => {
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs = get_num_any(3, &["segs", "segments"], Some(32.0))? as usize;
                let mut m = forma_core::primitives::make_pipe(r_out, r_in, h, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let axis = kw
                    .get("axis")
                    .or_else(|| pos.get(4))
                    .and_then(|v| v.as_str(&ctx).ok())
                    .unwrap_or("z");
                match axis.to_lowercase().as_str() {
                    "x" => m.rotate_deg(0.0, 90.0, 0.0),
                    "y" => m.rotate_deg(90.0, 0.0, 0.0),
                    _ => {}
                }
                m
            }
            "loft" => {
                let secs_val = kw
                    .get("sections")
                    .or_else(|| kw.get("profiles"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing sections [(z, [(x,y),...]), ...]"))?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(&ctx)?;
                                let poly = pair[1].as_vec2_list(&ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return Err(format!("{ctx}: each loft section must be (z, [(x,y), ...])"));
                    }
                } else {
                    return Err(format!("{ctx}: sections must be a list"));
                }
                let segs = get_num_any(1, &["segs", "segments"], Some(24.0))? as usize;
                forma_core::primitives::make_loft(&sections, segs, op_id).map_err(|e| format!("{ctx}: {e}"))?
            }
            "thread" | "helix" => {
                let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r"], None)?;
                let r_maj = get_num_any(1, &["r_major", "r_maj", "r_out"], Some(r_min * 1.15))?;
                let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                let turns = get_num_any(3, &["turns", "n"], Some(4.0))?;
                let segs = get_num_any(4, &["segs", "segments"], Some(28.0))? as usize;
                forma_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sweep" => {
                let prof = kw
                    .get("profile")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing 2D profile"))?
                    .as_vec2_list(&ctx)?;
                let path = kw
                    .get("path")
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing 3D path"))?
                    .as_vec3_list(&ctx)?;
                let closed = kw.get("closed").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                let scale_end = kw.get("scale_end").or_else(|| kw.get("taper")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                let twist_deg = kw.get("twist").or_else(|| kw.get("twist_deg")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                if (scale_end - 1.0).abs() > 1e-6 || twist_deg.abs() > 1e-6 {
                    forma_core::curves::make_sweep_advanced(&prof, &path, scale_end, twist_deg, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    forma_core::primitives::make_sweep(&prof, &path, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "text3d" | "text" => {
                let txt = kw
                    .get("text")
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing text string"))?
                    .as_str(&ctx)?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                forma_core::primitives::make_text_3d(txt, h, d, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "load" | "import" => {
                let path_or_key = kw
                    .get("path")
                    .or_else(|| kw.get("file"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing path/asset string"))?
                    .as_str(&ctx)?;
                self.scene
                    .load_asset_mesh(path_or_key)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            _ => return Err(format!("{ctx}: unknown function '{name}'")),
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = kw.get("rot").or_else(|| kw.get("rotate")) {
            let rv = rot.as_vec3(&ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
        }
        if name != "arc_tube" {
            if let Some(at) = kw.get("at").or_else(|| kw.get("center")) {
                let pts = at.as_vec3_list(&ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                }
                if pts.len() == 1 {
                    mesh.translate(pts[0]);
                } else if pts.len() > 1 {
                    let base = mesh;
                    let mut combined = PolyMesh::new();
                    for p in pts {
                        let mut inst = base.clone();
                        inst.translate(p);
                        if combined.faces.is_empty() {
                            combined = inst;
                        } else if combined.aabb().overlaps(&inst.aabb(), 1e-5) {
                            combined = forma_core::boolean::boolean_op(&combined, &inst, BoolOp::Union, None, op_id)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                        } else {
                            combined.append_mesh(&inst);
                        }
                    }
                    mesh = combined;
                }
            }
        }
        if let Some(z0v) = kw.get("z0") {
            let z0 = z0v.as_num(&ctx)?;
            let bb = mesh.aabb();
            if bb.is_valid() {
                mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
            }
        }
        Ok(Val::Mesh(mesh))
    }

    fn apply_pipe_op(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let ctx = format!("line {line}: | {op_name}()");
        let op_id = self.scene.next_op();
        match op_name {
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" => {
                let kind = match op_name {
                    "add" | "union" => BoolOp::Union,
                    "intersect" => BoolOp::Intersect,
                    _ => BoolOp::Difference,
                };
                let other_mesh = pos.first().or_else(|| kw.get("other")).ok_or(format!("{ctx}: missing operand"))?.as_mesh(&ctx)?;
                let has_vcols = |m: &PolyMesh| m.faces.iter().any(|f| !f.vcols.is_empty());
                let had_vcols = has_vcols(&mesh) || has_vcols(&other_mesh);
                let placements = if let Some(at) = kw.get("at") {
                    let pts = at.as_vec3_list(&ctx)?;
                    if pts.len() > MAX_BATCH_POINTS {
                        return Err(format!("{ctx}: at=[...] count {} exceeds limit ({MAX_BATCH_POINTS})", pts.len()));
                    }
                    pts
                } else {
                    vec![Vec3::ZERO]
                };
                if placements.len() > 1 {
                    let tools: Vec<PolyMesh> = placements
                        .into_iter()
                        .map(|p| {
                            let mut inst = other_mesh.clone();
                            if p.len_sq() > 1e-12 {
                                inst.translate(p);
                            }
                            inst
                        })
                        .collect();
                    mesh = forma_core::boolean::boolean_batch(&mesh, &tools, kind, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                } else if let Some(&p) = placements.first() {
                    let mut inst = other_mesh;
                    if p.len_sq() > 1e-12 {
                        inst.translate(p);
                    }
                    mesh = forma_core::boolean::boolean_op(&mesh, &inst, kind, None, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
                if had_vcols && mesh.faces.iter().any(|f| f.vcols.len() != f.verts.len()) {
                    self.scene.push_note(format!("{op_name}: gradient vertex colors are dropped by booleans; apply `gradient` after the last add/cut/intersect"));
                }
                Ok(mesh)
            }
            "bevel" => {
                let sel_s = kw.get("edges").or_else(|| pos.first()).ok_or(format!("{ctx}: missing edges selector"))?.as_str(&ctx)?;
                let sel = EdgeSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let w = kw
                    .get("w")
                    .or_else(|| kw.get("width"))
                    .or_else(|| kw.get("r"))
                    .or_else(|| kw.get("radius"))
                    .or_else(|| pos.get(1))
                    .ok_or(format!("{ctx}: missing width"))?
                    .as_num(&ctx)?;
                let segs = kw.get("segs").or_else(|| kw.get("segments")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as usize;
                forma_core::ops::bevel_edges(&mesh, &sel, w, segs, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "shell" => {
                let t = kw
                    .get("t")
                    .or_else(|| kw.get("thickness"))
                    .or_else(|| kw.get("wall"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let open_top = kw.get("open_top").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::shell_solid(&mesh, t, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "extrude" => {
                let sel_s = kw.get("faces").or_else(|| pos.first()).ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let dist = kw.get("dist").or_else(|| kw.get("d")).or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing dist"))?.as_num(&ctx)?;
                forma_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "inset" => {
                let sel_s = kw.get("faces").or_else(|| pos.first()).ok_or(format!("{ctx}: missing faces selector"))?.as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let amt = kw.get("amt").or_else(|| kw.get("amount")).or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing amount"))?.as_num(&ctx)?;
                let depth = kw.get("depth").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "subsurf" | "subdiv" => {
                let lv = kw
                    .get("levels")
                    .or_else(|| kw.get("level"))
                    .or_else(|| kw.get("n"))
                    .or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0) as usize;
                let crease_deg = if let Some(cv) = kw.get("crease").or_else(|| pos.get(1)) {
                    match cv {
                        Val::Bool(true) => Some(55.0),
                        Val::Bool(false) => None,
                        Val::Num(deg) if *deg > 0.0 => Some(*deg),
                        _ => None,
                    }
                } else {
                    None
                };
                let (out, done) = forma_core::ops::subsurf_budgeted(&mesh, lv, crease_deg, op_id);
                if done < lv.min(4) {
                    self.scene.push_note(format!("subsurf: ran {done} of {} levels (face budget {}); use fewer levels or a coarser base", lv.min(4), forma_core::ops::SUBSURF_MAX_FACES));
                }
                Ok(out)
            }
            "move" | "translate" => {
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                        pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" => {
                let rx = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let ry = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let rz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let pv = pivot_point(&mesh, &kw, &ctx)?;
                mesh.translate(-pv);
                mesh.rotate_deg(rx, ry, rz);
                mesh.translate(pv);
                Ok(mesh)
            }
            "scale" => {
                let sx = pos.first().ok_or(format!("{ctx}: missing scale"))?.as_num(&ctx)?;
                let sy = pos.get(1).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sx);
                let sz = pos.get(2).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(sy);
                let pv = pivot_point(&mesh, &kw, &ctx)?;
                mesh.translate(-pv);
                mesh.scale(Vec3::new(sx, sy, sz));
                mesh.translate(pv);
                Ok(mesh)
            }
            "align_z0" => {
                let z = pos.first().map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                let ax = kw.get("axis").or_else(|| pos.first()).ok_or(format!("{ctx}: missing axis"))?.as_str(&ctx)?.chars().next().unwrap_or('z');
                let mode = kw.get("mode").or_else(|| pos.get(1)).map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("min");
                let val = kw.get("val").or_else(|| kw.get("to")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::spatial::align_mesh(&mut mesh, ax, mode, val).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                let base = pos.first().or_else(|| kw.get("base")).ok_or(format!("{ctx}: missing base part"))?.as_mesh(&ctx)?;
                let gap = kw.get("gap").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "mat" | "material" => {
                let mname = kw.get("name").or_else(|| pos.first()).map(|v| v.as_str(&ctx)).transpose()?.unwrap_or("mat").to_string();
                let col_v = if let Some(cv) = kw.get("color").or_else(|| pos.get(1)) {
                    cv.as_vec3(&ctx)?
                } else {
                    Vec3::new(0.78, 0.80, 0.84)
                };
                let metallic = kw.get("metallic").or_else(|| kw.get("m")).or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.1) as f32;
                let roughness = kw.get("roughness").or_else(|| kw.get("r")).or_else(|| pos.get(3)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5) as f32;
                let tag_filter = kw.get("faces").or_else(|| kw.get("tag")).map(|v| v.as_str(&ctx)).transpose()?;
                let alpha = kw.get("alpha").or_else(|| kw.get("opacity")).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0) as f32;
                let mat = forma_core::Material {
                    name: mname,
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32, alpha.clamp(0.0, 1.0)],
                    metallic: metallic.clamp(0.0, 1.0),
                    roughness: roughness.clamp(0.0, 1.0),
                };
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "gradient" => {
                // gradient(from=(r,g,b), to=(r,g,b), axis=z, steps=24, variants=0, jitter=0.06, alpha=1)
                let c0 = kw.get("from").or_else(|| pos.first()).ok_or(format!("{ctx}: missing from color"))?.as_vec3(&ctx)?;
                let c1 = kw.get("to").or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing to color"))?.as_vec3(&ctx)?;
                let ax = kw.get("axis").map(|v| v.as_str(&ctx)).transpose()?.and_then(|s| s.chars().next()).unwrap_or('z');
                let ai = match ax { 'x' => 0, 'y' => 1, _ => 2 };
                let steps = kw.get("steps").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(24.0).clamp(2.0, 64.0) as usize;
                let variants = kw.get("variants").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0).clamp(0.0, 4.0) as u64;
                let jitter = kw.get("jitter").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.06) as f32;
                let alpha = kw.get("alpha").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0).clamp(0.0, 1.0) as f32;
                let metallic = kw.get("metallic").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.1).clamp(0.0, 1.0) as f32;
                let roughness = kw.get("roughness").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5).clamp(0.0, 1.0) as f32;
                let comp = |v: Vec3| [v.x, v.y, v.z][ai];
                let (lo, hi) = mesh.verts.iter().fold((f64::MAX, f64::MIN), |(l, h), v| (l.min(comp(*v)), h.max(comp(*v))));
                let span = (hi - lo).max(1e-9);
                if kw.get("steps").is_none() {
                    // smooth: per-corner vertex colors (COLOR_0 / Blender color attribute) on one white material
                    mesh.assign_material(
                        forma_core::Material { name: "gradient".into(), color: [1.0, 1.0, 1.0, alpha], metallic, roughness },
                        None,
                    );
                    let verts = mesh.verts.clone();
                    for f in &mut mesh.faces {
                        let var = if variants > 1 { (f.lineage.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) % variants } else { 0 };
                        let off = if variants > 1 { (var as f32 / (variants - 1) as f32 * 2.0 - 1.0) * jitter } else { 0.0 };
                        f.vcols = f.verts.iter().map(|&vi| {
                            let tt = ((comp(verts[vi]) - lo) / span).clamp(0.0, 1.0);
                            let ch = |a: f64, b: f64| ((a + (b - a) * tt) as f32 + off).clamp(0.0, 1.0);
                            [ch(c0.x, c1.x), ch(c0.y, c1.y), ch(c0.z, c1.z)]
                        }).collect();
                    }
                    return Ok(mesh);
                }
                if mesh.materials.is_empty() {
                    mesh.materials.push(forma_core::Material::default());
                }
                let mut slots: std::collections::HashMap<(usize, u64), u16> = Default::default();
                for fi in 0..mesh.faces.len() {
                    let t = ((comp(mesh.face_centroid(fi)) - lo) / span).clamp(0.0, 1.0);
                    let band = (t * (steps - 1) as f64).round() as usize;
                    // variants: deterministic per-face shade offset in {-1..1}*jitter, hashed from lineage
                    let var = if variants > 0 { mesh.faces[fi].lineage.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40 } else { 0 } % (variants.max(1));
                    let id = match slots.get(&(band, var)) {
                        Some(&id) => id,
                        None => {
                            let tt = band as f64 / (steps - 1) as f64;
                            let off = if variants > 1 { (var as f32 / (variants - 1) as f32 * 2.0 - 1.0) * jitter } else { 0.0 };
                            let ch = |a: f64, b: f64| ((a + (b - a) * tt) as f32 + off).clamp(0.0, 1.0);
                            let mat = forma_core::Material {
                                name: format!("grad_{band}_{var}"),
                                color: [ch(c0.x, c1.x), ch(c0.y, c1.y), ch(c0.z, c1.z), alpha],
                                metallic,
                                roughness,
                            };
                            let id = mesh.add_material(mat);
                            slots.insert((band, var), id);
                            id
                        }
                    };
                    mesh.faces[fi].mat_id = id;
                }
                Ok(mesh)
            }
            "color" => {
                let col_v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first().ok_or(format!("{ctx}: missing r"))?.as_num(&ctx)?,
                        pos.get(1).ok_or(format!("{ctx}: missing g"))?.as_num(&ctx)?,
                        pos.get(2).ok_or(format!("{ctx}: missing b"))?.as_num(&ctx)?,
                    )
                };
                let mat = forma_core::Material {
                    name: format!("rgb_{:.2}_{:.2}_{:.2}", col_v.x, col_v.y, col_v.z),
                    color: [col_v.x as f32, col_v.y as f32, col_v.z as f32, 1.0],
                    metallic: 0.1,
                    roughness: 0.5,
                };
                mesh.assign_material(mat, None);
                Ok(mesh)
            }
            "mirror" => {
                let ax = pos.first().or_else(|| kw.get("axis")).ok_or(format!("{ctx}: missing axis"))?.as_str(&ctx)?.chars().next().unwrap_or('x');
                let u = kw.get("union").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                forma_core::ops::mirror_mesh(&mesh, ax, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_linear" | "array" => {
                let cnt = kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.first()).ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)? as usize;
                let step = kw.get("step").or_else(|| pos.get(1)).ok_or(format!("{ctx}: missing step (dx,dy,dz)"))?.as_vec3(&ctx)?;
                let u = kw.get("union").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::ops::array_linear(&mesh, cnt, step, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_radial" | "radial" => {
                let cnt = kw.get("count").or_else(|| kw.get("n")).or_else(|| pos.first()).ok_or(format!("{ctx}: missing count"))?.as_num(&ctx)? as usize;
                let u = kw.get("union").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::ops::array_radial(&mesh, cnt, u, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "decimate" | "lod" => {
                let ratio = kw.get("ratio").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                let target_faces = kw.get("faces").or_else(|| kw.get("target_faces")).map(|v| v.as_num(&ctx)).transpose()?.map(|x| x.max(4.0) as usize);
                forma_core::ops::decimate_mesh(&mesh, ratio, target_faces, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth" => {
                let angle = kw.get("angle").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(35.0);
                let weighted = kw.get("weighted").or_else(|| pos.get(1)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(true);
                mesh.smooth_angle_deg = Some(angle.clamp(0.0, 180.0));
                mesh.weighted_normals = weighted;
                Ok(mesh)
            }
            "flat" => {
                mesh.smooth_angle_deg = None;
                mesh.weighted_normals = false;
                Ok(mesh)
            }
            "solidify" => {
                let t = kw.get("t").or_else(|| kw.get("thickness")).or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?.as_num(&ctx)?;
                let offset = kw.get("offset").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(-1.0);
                let open_top = kw.get("open_top").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            "deform" => {
                let mode = kw.get("mode").or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing deform mode (bend|twist|taper|curve|lattice)"))?.as_str(&ctx)?;
                let axis = kw.get("axis").or_else(|| pos.get(1))
                    .and_then(|v| v.as_str(&ctx).ok()).and_then(|s| s.chars().next()).unwrap_or('z');
                match mode.to_lowercase().as_str() {
                    "curve" => {
                        let path = kw.get("path").or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('curve') missing path=[(x,y,z),...]"))?.as_vec3_list(&ctx)?;
                        forma_core::deform::deform_curve(&mesh, &path, axis, op_id).map_err(|e| format!("{ctx}: {e}"))
                    }
                    "lattice" => {
                        let pts = kw.get("corners").or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('lattice') missing 8 corner points"))?.as_vec3_list(&ctx)?;
                        if pts.len() != 8 {
                            return Err(format!("{ctx}: deform('lattice') requires exactly 8 corner points, got {}", pts.len()));
                        }
                        let corners: [Vec3; 8] = pts.try_into().unwrap();
                        forma_core::deform::deform_lattice(&mesh, &corners, op_id).map_err(|e| format!("{ctx}: {e}"))
                    }
                    _ => {
                        let angle = kw.get("angle").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0);
                        let factor = kw.get("factor").or_else(|| pos.get(2)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                        let subdivs = kw.get("subdivs").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0) as usize;
                        forma_core::deform::deform_simple(&mesh, mode, axis, angle, factor, subdivs, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))
                    }
                }
            }
            "unwrap" | "uv" => {
                let angle = kw.get("angle").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(45.0);
                let margin = kw.get("margin").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.01) as f32;
                let stats = forma_core::uv::unwrap_lscm(&mut mesh, angle, margin).map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts, stats.utilization * 100.0, stats.mean_stretch, stats.inverted_tris
                ));
                Ok(mesh)
            }
            "remesh" => {
                let vs = kw.get("voxel_size").or_else(|| kw.get("size")).or_else(|| pos.first())
                    .map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                forma_core::remesh::remesh_voxel(&mesh, vs, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            // Game physics proxy: `collider("box")` = bounding box, `collider(faces=48)` = decimated hull-ish proxy.
            "collider" => {
                let kind = kw.get("kind").or_else(|| pos.first()).map(|v| v.as_str(&ctx).map(str::to_string)).transpose()?;
                if kind.as_deref() == Some("box") {
                    let bb = mesh.aabb();
                    let s = bb.size();
                    let mut b = forma_core::primitives::make_box(s.x, s.y, s.z, op_id);
                    b.translate(bb.center());
                    Ok(b)
                } else {
                    let faces = kw.get("faces").map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(64.0).max(8.0) as usize;
                    forma_core::ops::decimate_mesh(&mesh, 0.0, Some(faces), op_id).map_err(|e| format!("{ctx}: {e}"))
                }
            }
            "relax" => {
                let iters = kw.get("iters").or_else(|| pos.first()).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(5.0).clamp(0.0, 200.0) as usize;
                let factor = kw.get("factor").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.5);
                Ok(forma_core::remesh::relax(&mesh, iters, factor))
            }
            "bisect" => {
                let n = kw.get("normal").or_else(|| pos.first())
                    .map(|v| v.as_vec3(&ctx)).transpose()?.unwrap_or(Vec3::Z);
                let offset = kw.get("offset").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(0.0);
                let clear_inner = kw.get("clear_inner").or_else(|| pos.get(2)).map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                forma_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id).map_err(|e| format!("{ctx}: {e}"))
            }
            _ => Err(format!("{ctx}: unknown pipeline op '{op_name}'")),
        }
    }
}

pub fn eval_pipe(scene: &mut Scene, src: &str) -> Result<(), String> {
    let toks = tokenize(src)?;
    let mut p = Parser {
        toks,
        pos: 0,
        depth: 0,
        stmts: 0,
        scene,
        vars: HashMap::new(),
    };
    p.run()
}
