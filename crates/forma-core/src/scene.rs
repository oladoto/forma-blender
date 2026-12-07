//! Transactional multi-part modeling scene with O(1) copy-on-write snapshots,
//! automatic topological invariant checks, and a compact (~100-token) LLM observation channel.

use crate::boolean::{boolean_op, BoolOp};
use crate::export::export_mesh;
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::ops;
use crate::primitives;
use crate::selector::{EdgeSelector, FaceSelector};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("unknown part '{0}' (existing parts: {1})")]
    UnknownPart(String, String),
    #[error("unknown checkpoint '{0}'")]
    UnknownCheckpoint(String),
    #[error("nothing to undo")]
    NothingToUndo,
    #[error("scene has no parts to export")]
    EmptyScene,
    #[error("operation failed: {0}")]
    OpFailed(String),
    #[error("invariant violation on '{part}': {reason} (auto-rolled back)")]
    InvariantViolation { part: String, reason: String },
}

#[derive(Debug, Clone)]
struct SceneSnapshot {
    parts: BTreeMap<String, Arc<PolyMesh>>,
    op_counter: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub ok: bool,
    pub elapsed_ms: f64,
    pub parts: BTreeMap<String, MeshInvariants>,
    pub diff: String,
    pub warnings: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Scene {
    parts: BTreeMap<String, Arc<PolyMesh>>,
    last_modified: Option<String>,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
    op_counter: u32,
    pub strict_manifold: bool,
    pub allow_fs_import: bool,
    pub max_faces_per_part: usize,
    pub assets: BTreeMap<String, Vec<u8>>,
    pub query_notes: Vec<String>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            last_modified: None,
            snapshots: BTreeMap::new(),
            undo_stack: Vec::new(),
            op_counter: 0,
            strict_manifold: false,
            allow_fs_import: true,
            max_faces_per_part: 200_000,
            assets: BTreeMap::new(),
            query_notes: Vec::new(),
        }
    }

    /// Attach an in-memory binary asset (e.g. `.glb`, `.obj`, `.stl`) for zero-disk `load("name")` in servers/WASM.
    pub fn insert_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        if self.assets.len() >= 32 {
            if let Some(first) = self.assets.keys().next().cloned() {
                self.assets.remove(&first);
            }
        }
        self.assets.insert(name.into(), bytes);
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk.
    pub fn load_asset_mesh(&self, path_or_key: &str) -> Result<PolyMesh, String> {
        if let Some(bytes) = self.assets.get(path_or_key) {
            let ext = Path::new(path_or_key)
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("glb");
            return crate::import::import_mesh_bytes(bytes, ext);
        }
        if !self.allow_fs_import {
            return Err(format!(
                "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
            ));
        }
        crate::import::import_mesh(Path::new(path_or_key))
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.query_notes.push(note.into());
    }

    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.query_notes)
    }

    pub fn clearance(&self, a: &str, b: &str) -> Result<crate::spatial::ClearanceReport, SceneError> {
        let ma = self.get_part(a)?;
        let mb = self.get_part(b)?;
        Ok(crate::spatial::clearance(ma, mb))
    }

    pub fn section_z(&self, part: &str, z: f64) -> Result<crate::spatial::SectionReport, SceneError> {
        let m = self.get_part(part)?;
        Ok(crate::spatial::section_z(m, z))
    }

    pub fn render_preview(&self, path: &Path, part_opt: Option<&str>, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    pub fn export_blueprint_svg(&self, path: &Path, part_opt: Option<&str>) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        let title = part_opt.or_else(|| self.last_part_name()).unwrap_or("forma_part");
        crate::render::write_blueprint_svg(&mesh, title, path).map_err(SceneError::OpFailed)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing).
    pub fn export_scene_glb_bytes(&self, yup: bool) -> Result<Vec<u8>, SceneError> {
        let nodes: Vec<(&str, &Arc<PolyMesh>, [f64; 3])> = self
            .parts
            .iter()
            .map(|(name, mesh)| (name.as_str(), mesh, [0.0, 0.0, 0.0]))
            .collect();
        crate::export::write_scene_glb_bytes(&nodes, yup).map_err(SceneError::OpFailed)
    }

    pub fn part_names(&self) -> Vec<String> {
        self.parts.keys().cloned().collect()
    }

    fn part_list_str(&self) -> String {
        if self.parts.is_empty() {
            "none".into()
        } else {
            self.part_names().join(", ")
        }
    }

    pub fn get_part(&self, name: &str) -> Result<&Arc<PolyMesh>, SceneError> {
        self.parts
            .get(name)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    pub fn push_undo(&mut self) {
        self.undo_stack.push(SceneSnapshot {
            parts: self.parts.clone(),
            op_counter: self.op_counter,
        });
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
    }

    pub fn checkpoint(&mut self, name: &str) {
        if !self.snapshots.contains_key(name) && self.snapshots.len() >= 64 {
            if let Some(oldest) = self.snapshots.keys().next().cloned() {
                self.snapshots.remove(&oldest);
            }
        }
        self.snapshots.insert(
            name.to_string(),
            SceneSnapshot {
                parts: self.parts.clone(),
                op_counter: self.op_counter,
            },
        );
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), SceneError> {
        let snap = self
            .snapshots
            .get(name)
            .cloned()
            .ok_or_else(|| SceneError::UnknownCheckpoint(name.to_string()))?;
        self.push_undo();
        self.parts = snap.parts;
        self.op_counter = snap.op_counter;
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), SceneError> {
        let snap = self.undo_stack.pop().ok_or(SceneError::NothingToUndo)?;
        self.parts = snap.parts;
        self.op_counter = snap.op_counter;
        Ok(())
    }

    pub fn next_op(&mut self) -> u32 {
        self.op_counter += 1;
        self.op_counter
    }

    pub fn set_part(&mut self, name: impl Into<String>, mut mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        let name = name.into();
        if self.max_faces_per_part > 0 && mesh.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has {} faces, exceeding safety budget ({})",
                mesh.faces.len(),
                self.max_faces_per_part
            )));
        }
        mesh.ensure_outward_winding();
        let inv = MeshInvariants::compute(&mesh);
        // an empty result (e.g. A - A) is valid, not a manifold violation
        if self.strict_manifold && !mesh.faces.is_empty() && (!inv.watertight || inv.non_manifold_edges > 0) {
            return Err(SceneError::InvariantViolation {
                part: name,
                reason: format!(
                    "non-manifold result (WT={}, NM={}, B={})",
                    inv.watertight, inv.non_manifold_edges, inv.boundary_edges
                ),
            });
        }
        self.last_modified = Some(name.clone());
        self.parts.insert(name, Arc::new(mesh));
        Ok(inv)
    }

    pub fn last_part_name(&self) -> Option<&str> {
        self.last_modified.as_deref().filter(|n| self.parts.contains_key(*n))
    }

    pub fn remove_part(&mut self, name: &str) -> Result<(), SceneError> {
        self.parts
            .remove(name)
            .map(|_| ())
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    // --- High-level modeling commands ---

    pub fn add_box(&mut self, name: &str, sx: f64, sy: f64, sz: f64, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_box(sx, sy, sz, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cyl(&mut self, name: &str, r: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_cylinder(r, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cone(&mut self, name: &str, r_bot: f64, r_top: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_cone(r_bot, r_top, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_sphere(&mut self, name: &str, r: f64, u: usize, v: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_sphere(r, u, v, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_torus(&mut self, name: &str, major: f64, minor: f64, maj_s: usize, min_s: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_torus(major, minor, maj_s, min_s, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_revolve(&mut self, name: &str, profile: &[(f64, f64)], segs: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_revolve(profile, segs, op).map_err(SceneError::OpFailed)?;
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_arc_tube(
        &mut self,
        name: &str,
        center: Vec3,
        rx: f64,
        rz: f64,
        start_deg: f64,
        end_deg: f64,
        tube_r: f64,
        arc_segs: usize,
        ring_segs: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_arc_tube(center, rx, rz, start_deg, end_deg, tube_r, arc_segs, ring_segs, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_tube(&mut self, name: &str, pts: &[Vec3], r: f64, ring_segs: usize, closed: bool) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_tube(pts, r, ring_segs, closed, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_extrude_2d(&mut self, name: &str, pts: &[(f64, f64)], z0: f64, z1: f64) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_extrude_2d(pts, z0, z1, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn boolean_parts(&mut self, target: &str, other: &str, op_kind: BoolOp, keep_other: bool) -> Result<MeshInvariants, SceneError> {
        let a = Arc::clone(self.get_part(target)?);
        let b = Arc::clone(self.get_part(other)?);
        let op = self.next_op();
        let res = boolean_op(&a, &b, op_kind, Some(other), op).map_err(SceneError::OpFailed)?;
        let inv = self.set_part(target, res)?;
        if !keep_other && target != other {
            self.parts.remove(other);
        }
        Ok(inv)
    }

    pub fn extrude(&mut self, target: &str, sel: &FaceSelector, dist: f64, dir: Option<Vec3>) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::extrude_faces(&m, sel, dist, dir, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn inset(&mut self, target: &str, sel: &FaceSelector, amount: f64, depth: f64) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::inset_faces(&m, sel, amount, depth, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn bevel(&mut self, target: &str, sel: &EdgeSelector, width: f64, segments: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::bevel_edges(&m, sel, width, segments, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn subsurf(&mut self, target: &str, levels: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::subsurf_catmull_clark(&m, levels, op);
        self.set_part(target, res)
    }

    pub fn shell(&mut self, target: &str, thickness: f64, open_top: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::shell_solid(&m, thickness, open_top, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn transform(&mut self, target: &str, translate: Vec3, rotate_deg: Vec3, scale: Vec3) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            m.scale(scale);
        }
        if rotate_deg.len_sq() > 1e-12 {
            m.rotate_deg(rotate_deg.x, rotate_deg.y, rotate_deg.z);
        }
        if translate.len_sq() > 1e-12 {
            m.translate(translate);
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` resting on `z = z_val` (min_z aligned).
    pub fn align_bottom_z(&mut self, target: &str, z_val: f64) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        let bb = m.aabb();
        if bb.is_valid() {
            m.translate(Vec3::new(0.0, 0.0, z_val - bb.min.z));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` directly on top of `base` (flush in Z).
    pub fn place_on(&mut self, target: &str, base: &str) -> Result<MeshInvariants, SceneError> {
        let base_bb = self.get_part(base)?.aabb();
        self.align_bottom_z(target, base_bb.max.z)
    }

    pub fn mirror(&mut self, target: &str, axis: char, union_with_orig: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::mirror_mesh(&m, axis, union_with_orig, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_linear(&mut self, target: &str, count: usize, step: Vec3, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_linear(&m, count, step, union_all, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_radial(&mut self, target: &str, count: usize, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_radial(&m, count, union_all, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    /// Return the requested part, or the last modified part (avoiding exporting leaked temp operands).
    pub fn merged_mesh(&self, part_opt: Option<&str>) -> Result<PolyMesh, SceneError> {
        if let Some(p) = part_opt {
            return Ok((**self.get_part(p)?).clone());
        }
        if let Some(last) = self.last_part_name() {
            return Ok((**self.parts.get(last).unwrap()).clone());
        }
        if self.parts.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut iter = self.parts.values();
        let mut out = (**iter.next().unwrap()).clone();
        for p in iter {
            out.append_mesh(p);
        }
        Ok(out)
    }

    pub fn export(&self, path: &Path, part_opt: Option<&str>) -> Result<MeshInvariants, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        export_mesh(&mesh, path).map_err(SceneError::OpFailed)?;
        Ok(MeshInvariants::compute(&mesh))
    }

    /// Build a compact (~80-150 token) spatial & topological observation of the scene.
    pub fn observe(&self, elapsed_ms: f64, prev: Option<&BTreeMap<String, MeshInvariants>>) -> Observation {
        let mut invs = BTreeMap::new();
        let mut warnings = Vec::new();
        let mut lines = Vec::new();
        lines.push(format!("OK [{elapsed_ms:.2}ms] parts={}", self.parts.len()));

        let mut all_manifold = true;
        for (name, mesh) in &self.parts {
            let inv = MeshInvariants::compute(mesh);
            if !inv.watertight || inv.non_manifold_edges > 0 || inv.nan_verts > 0 {
                all_manifold = false;
                warnings.push(format!(
                    "part '{name}' non-manifold (WT={} NM={} B={})",
                    inv.watertight, inv.non_manifold_edges, inv.boundary_edges
                ));
            }
            if inv.degenerate_faces > 0 {
                warnings.push(format!("part '{name}' has {} micro-sliver faces", inv.degenerate_faces));
            }
            lines.push(inv.summary_line(name));
            invs.insert(name.clone(), inv);
        }

        let mut diff_parts = Vec::new();
        if let Some(prev_map) = prev {
            for (name, cur) in &invs {
                if let Some(old) = prev_map.get(name) {
                    let dv = cur.volume - old.volume;
                    let df = cur.faces as i64 - old.faces as i64;
                    if dv.abs() > 1e-6 * old.volume.abs().max(1e-12) || df != 0 {
                        diff_parts.push(format!("{name}: vol {dv:+.3e} -> {} | F {df:+}", crate::invariants::fmt_vol(cur.volume)));
                    }
                } else {
                    diff_parts.push(format!("+{name} (vol={})", crate::invariants::fmt_vol(cur.volume)));
                }
            }
            for old_name in prev_map.keys() {
                if !invs.contains_key(old_name) {
                    diff_parts.push(format!("-{old_name}"));
                }
            }
        }
        let diff = diff_parts.join("; ");
        if !diff.is_empty() {
            lines.push(format!("diff: {diff}"));
        }
        if !warnings.is_empty() {
            lines.push(format!("WARN: {}", warnings.join(" | ")));
        }
        for note in &self.query_notes {
            lines.push(format!("query: {note}"));
        }

        Observation {
            ok: all_manifold,
            elapsed_ms,
            parts: invs,
            diff,
            warnings,
            text: lines.join("\n"),
        }
    }
}
