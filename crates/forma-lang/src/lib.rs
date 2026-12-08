//! forma-lang: Dual notation parsers/evaluators for empirical LLM ablation.
//!
//! - Candidate A (`pipeline` / Forma-Pipe): In-distribution declarative/pipeline dialect
//!   (`name = prim(...) | op(...)`) with named keyword arguments and semantic selectors.
//! - Candidate B (`compact` / Forma-DSL): Compact EBNF-specified positional line-oriented DSL
//!   (`box f 4 2 .4` / `sub f cyl .5 1 @ ...`).

pub mod compact;
pub mod pipeline;
pub mod recipes;

use forma_core::{Observation, Scene};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    Pipe,
    Compact,
}

impl Dialect {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "pipe" | "forma-pipe" | "a" | "default" => Ok(Self::Pipe),
            "compact" | "dsl" | "forma-dsl" | "b" => Ok(Self::Compact),
            _ => Err(format!("unknown dialect '{s}' (use 'pipe' or 'compact')")),
        }
    }
}

/// Evaluate a script in the chosen dialect against a Scene, returning a compact Observation.
/// On any error, the Scene is automatically rolled back to its pre-eval state (transactional!).
pub fn eval_script(scene: &mut Scene, dialect: Dialect, src: &str) -> Result<Observation, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let prev = {
        let mut map = BTreeMap::new();
        for name in scene.part_names() {
            if let Ok(m) = scene.get_part(&name) {
                map.insert(name, forma_core::MeshInvariants::compute(m));
            }
        }
        map
    };
    scene.take_notes();
    scene.push_undo();
    let res = match dialect {
        Dialect::Pipe => pipeline::eval_pipe(scene, src),
        Dialect::Compact => compact::eval_compact(scene, src),
    };
    match res {
        Ok(()) => {
            #[cfg(not(target_arch = "wasm32"))]
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let ms = 0.0;
            Ok(scene.observe(ms, Some(&prev)))
        }
        Err(err) => {
            let _ = scene.undo();
            Err(err)
        }
    }
}

/// Formal GBNF grammar for zero-syntax-error constrained decoding (llama.cpp / XGrammar / vLLM).
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/forma_pipe.gbnf");

/// Concise system prompt spec for Candidate A (Forma-Pipe), ~355 o200k tokens.
/// Keeps core MCP schema strictly <800 tokens; advanced Tier-1 domains load on-demand via `spec_topic`.
pub const SPEC_PIPE: &str = r#"Forma-Pipe (Z-up meters, watertight 3D):
`name = expr | op | op` (multi-line `|`, math `+ - * / sqrt sin cos pi`, last assigned part exports).
Primitives (`at=(x,y,z)` or `[(x,y,z),...]`; `z0=Z` sets bottom):
- `box(sx,sy,sz, at=, z0=)` | `cyl(r,h, segs=32, axis=z, at=, z0=)` (`segs=6`: verts k*60deg)
- `cone(r0,r1,h)` | `sphere(r)` | `torus(R,r)` | `revolve([(r,z),...], segs=32)` (auto-closes r=0)
- `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | `tube([(x,y,z),...], r=0.08)`
- `extrude2d([(x,y),...], z0, z1, holes=)` | `pipe(ro,ri,h)` | `loft([(z,[(x,y),...]),...])` | `thread(r0,r1,pitch,turns)`
Ops (`|` or `op(m,...)`; `add`/`cut` take `at=(x,y,z)` or `[...]`):
- `add(b, at=)` | `cut(b, at=)` | `intersect(b)` | `mirror(x|y|z)` | `shell(t, open_top=true)` | `subsurf(levels=1, crease=false)`
- `bevel(edges, w, segs=1)` (vertical|top_rim|bottom_rim|outer_rim|sharp|all) | `extrude(faces, d)` | `inset(faces, amt, depth=0)`
- `move(x,y,z)` | `rot(rx,ry,rz, pivot=)` | `scale(sx,sy,sz, pivot=)` (pivot: origin(default)|center|base|(x,y,z)) | `align(x|y|z, min|center|max, val)` | `on(base)` | `align_z0(z)`
- `mat(name, color=(r,g,b), metallic=0.1, roughness=0.5, alpha=1)` (alpha<1 = glass/transparent; parts keep their own mat when joined with `add`) | `color(r,g,b)` | `gradient(from,to, axis=z, steps=24, variants=0)` (color ramp along an axis; variants>1 adds per-face shade variation) | `clearance(a,b)` | `section(p,z)` | `collider("box"|faces=64)` (physics proxy) | `critique(p)` (loose pieces/floating/aspect)
More: `inspect(topic="deform|curves|uv|remesh|scene|blender|recipes")`"#;

/// Progressive on-demand Tier-1 domain specs (paid 0 tokens unless requested!).
pub fn spec_topic(topic: &str) -> Result<String, String> {
    let t = topic.trim().to_lowercase();
    if t == "recipes" {
        return Ok(recipes::index());
    }
    if let Some(n) = t.strip_prefix("recipe:") {
        return recipes::get(n.trim()).map(str::to_string).ok_or_else(|| format!("unknown recipe '{n}'; see inspect(topic=\"recipes\")"));
    }
    let r: Result<&'static str, String> = match t.as_str() {
        "deform" => Ok(
            "Forma-Pipe // Deform & Solidify:\n\
             - `solidify(t, offset=-1.0, open_top=false)` — true vertex-normal offset shell (safe on concave/curved shapes)\n\
             - `deform(\"bend\"|\"twist\"|\"taper\", axis=x|y|z, angle=45, factor=0.5, subdivs=0)` — auto-subdivides & deforms\n\
             - `deform(\"curve\", path=[(x,y,z),...], axis=x|y|z)` — parallel-transport curve warp (accepts `bezier()`/`nurbs()`)\n\
             - `deform(\"lattice\", corners=[8 Vec3 points])` — trilinear 3D FFD cage"
        ),
        "curves" => Ok(
            "Forma-Pipe // Curves & Sketch Holes:\n\
             - `bezier([(x,y,z),...], segs=24)` -> returns 3D path list for `tube()`, `sweep()`, `deform(\"curve\")`\n\
             - `nurbs([(x,y,z),...], degree=3, segs=32, weights=)` -> clamped Cox-de Boor NURBS 3D path\n\
             - `extrude2d(outer, z0, z1, holes=[[(x,y),...], ...])` -> watertight extrusion with inner holes (no booleans)\n\
             - `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` -> tapered/twisted 3D rail sweep"
        ),
        "uv" | "normals" => Ok(
            "Forma-Pipe // Smooth Normals & LSCM UVs:\n\
             - `smooth(angle=35, weighted=true)` / `flat()` — auto-smooth & area/angle-weighted normals in GLB\n\
             - `unwrap(angle=45, margin=0.01)` — pure-Rust LSCM conformal UV unwrap + MaxRects atlas pack into [0,1]^2\n\
             - `decimate(ratio=0.5, faces=)` — Link-Condition QEM LOD reduction keeping WT=ok NM=0"
        ),
        "remesh" => Ok(
            "Forma-Pipe // Remesh, Bisect & Import:\n\
             - `remesh(voxel_size=0.08)` — pure-Rust Surface Nets voxel remesh (heals dirty/multi-shell meshes to watertight)\n\
             - `relax(iters=5, factor=0.5)` — Taubin smoothing (no shrink, keeps watertight); use after `remesh` for organic shapes\n\
             - `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)` — exact watertight half-space plane cut + planar cap\n\
             - `load(\"path.glb|obj|stl\")` — import external 3D asset (or uploaded key in forma-server)"
        ),
        "scene" => Ok(
            "Forma-Pipe // Multi-Object glTF Scene Graph:\n\
             - Pass `scene: true` to MCP `export` or `--scene` to `forma eval --out scene.glb` to export all named parts as separate glTF 2.0 nodes with shared Arc<PolyMesh> instancing."
        ),
        "blender" | "export" => Ok(
            "Forma-Pipe // Blender interop & export:
             - Export `.glb` (Blender imports natively, PBR + alpha), `.obj`, `.stl`, `.3mf`, `.step`
             - Export `.py` = standalone bpy script (`blender -b -P x.py`): mesh + Principled materials incl. alpha, no Blender needed to generate it
             - Export `.blend` runs Blender if on PATH/BLENDER_BIN, else writes `<name>.blend.py` instead
             - Blender -> Forma: Boolean=`add|cut|intersect` | Bevel=`bevel` | Subdivision=`subsurf` | Solidify=`solidify` | Mirror=`mirror` | Array=`pattern_linear|pattern_radial` | Simple Deform=`deform` | Decimate=`decimate` | Remesh=`remesh` | Shade Smooth=`smooth` | Set Origin=`rot/scale(pivot=)` | Material=`mat(alpha=)`"
        ),
        other => Err(format!("unknown spec topic '{other}' (valid: deform, curves, uv, remesh, scene, blender, recipes)")),
    };
    r.map(str::to_string)
}

/// Concise system prompt spec + EBNF for Candidate B (Forma-DSL), ~330 o200k tokens.
pub const SPEC_COMPACT: &str = r#"Forma-DSL (Z-up meters, watertight 3D line DSL; last modified part exports):
EBNF:
  stmt := 'new' ID prim | ('add'|'sub'|'int') ID (ID|prim) ['@' x y z (',' x y z)*] | mod | tx
  prim := 'box' sx sy sz [opts] | 'cyl' r h [segs] [ax] [opts] | 'cone' r0 r1 h [segs] [ax] [opts]
        | 'sph' r [opts] | 'tor' R r [opts] | 'rev' segs r0,z0 r1,z1 ...
        | 'arc' cx cy cz rx rz a0 a1 r [segs] | 'tube' r x0,y0,z0 ... | 'ext2' z0 z1 x0,y0 ...
  opts := ('@' x y z | 'z0' z | 'ax' x|y|z | 'rot' rx ry rz)*
  mod  := 'bev' ID vertical|top_rim|bottom_rim|outer_rim|sharp|all w [segs]
        | 'shl' ID t [open|closed] | 'ext' ID top|bottom|sides d | 'ins' ID top|bottom a [d]
        | 'subdiv' ID n | 'mov'|'rot'|'scl' ID a b c | 'z0' ID z | 'mir' ID x|y|z
  tx   := 'ckpt' ID | 'rb' ID | 'undo'
Notes: centered unless `@ x y z` or `z0 z`. `cyl` 6 segs vertices at k*60deg. `rev` auto-closes to r=0. `arc` is XZ ellipse (deg)."#;
