//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};

pub type LineageId = u64;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub name: String,
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.1,
            roughness: 0.55,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Face {
    pub verts: SmallVec<[usize; 4]>,
    pub lineage: LineageId,
    pub tags: SmallVec<[String; 2]>,
    pub op_id: u32,
    #[serde(default)]
    pub mat_id: u16,
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    /// Optional per-corner RGB vertex colors (same length as `verts` when set); lost by topology-rebuilding ops, so apply last.
    #[serde(default)]
    pub vcols: Vec<[f32; 3]>,
}

impl Face {
    pub fn new(verts: impl Into<SmallVec<[usize; 4]>>, lineage: LineageId, op_id: u32) -> Self {
        Self {
            verts: verts.into(),
            lineage,
            tags: SmallVec::new(),
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            vcols: Vec::new(),
        }
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
        self
    }

    pub fn add_tag(&mut self, tag: impl Into<String>) {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

/// Canonical undirected edge key (min_v, max_v).
#[inline]
pub fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// Adjacency index computed on demand for O(1) topological queries.
#[derive(Debug, Clone)]
pub struct EdgeAdjacency {
    /// Undirected edge -> list of incident face indices.
    pub edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>>,
    /// Directed half-edge (u, v) -> count of faces using it in that direction.
    pub directed_counts: HashMap<(usize, usize), usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyMesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub smooth_angle_deg: Option<f64>,
    #[serde(default)]
    pub weighted_normals: bool,
    pub(crate) next_lineage: LineageId,
}

impl Default for PolyMesh {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyMesh {
    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            smooth_angle_deg: None,
            weighted_normals: false,
            next_lineage: 1,
        }
    }

    /// Compute per-face-corner shading normals respecting `smooth_angle_deg` and `weighted_normals`.
    /// When `smooth_angle_deg` is `None`, returns exact flat face normals (100% backward compatible).
    pub fn compute_corner_normals(&self) -> Vec<Vec<Vec3>> {
        let nf = self.faces.len();
        let face_n: Vec<Vec3> = (0..nf).map(|fi| self.face_normal(fi)).collect();
        let Some(angle_deg) = self.smooth_angle_deg else {
            return (0..nf)
                .map(|fi| vec![face_n[fi]; self.faces[fi].verts.len()])
                .collect();
        };

        let cos_thresh = angle_deg.clamp(0.0, 180.0).to_radians().cos();
        let face_area: Vec<f64> = if self.weighted_normals {
            (0..nf).map(|fi| self.face_area(fi).max(1e-12)).collect()
        } else {
            vec![1.0; nf]
        };

        let mut v_faces: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.verts.len()];
        for (fi, f) in self.faces.iter().enumerate() {
            for (ci, &vi) in f.verts.iter().enumerate() {
                if vi < v_faces.len() {
                    v_faces[vi].push((fi, ci));
                }
            }
        }

        let mut out = Vec::with_capacity(nf);
        for (fi, f) in self.faces.iter().enumerate() {
            let fn0 = face_n[fi];
            let mut cn = Vec::with_capacity(f.verts.len());
            for &vi in &f.verts {
                let mut acc = Vec3::ZERO;
                if vi < v_faces.len() {
                    for &(nfi, nci) in &v_faces[vi] {
                        let fn1 = face_n[nfi];
                        if fn0.dot(fn1) >= cos_thresh - 1e-6 {
                            let mut w = face_area[nfi];
                            // Multiply by corner opening angle at vertex vi for exact angle+area weighting
                            let nf_verts = &self.faces[nfi].verts;
                            let k = nf_verts.len();
                            if k >= 3 {
                                let p = self.verts[nf_verts[nci]];
                                let prev = self.verts[nf_verts[(nci + k - 1) % k]];
                                let next = self.verts[nf_verts[(nci + 1) % k]];
                                let e1 = (prev - p).normalized();
                                let e2 = (next - p).normalized();
                                let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
                                w *= ang;
                            }
                            acc += fn1 * w;
                        }
                    }
                }
                let n = if acc.len_sq() > 1e-14 { acc.normalized() } else { fn0 };
                cn.push(n);
            }
            out.push(cn);
        }
        out
    }

    /// Triangulate face `fi` returning local corner index triples `[ci0, ci1, ci2]` into `faces[fi].verts`.
    pub fn triangulate_face_corners(&self, fi: usize) -> Vec<[usize; 3]> {
        let f = &self.faces[fi];
        let n = f.verts.len();
        if n < 3 {
            return Vec::new();
        }
        if n == 3 {
            return vec![[0, 1, 2]];
        }
        let mut idx_map: HashMap<usize, usize> = HashMap::with_capacity(n);
        for (ci, &vi) in f.verts.iter().enumerate() {
            idx_map.entry(vi).or_insert(ci);
        }
        self.triangulate_face(fi)
            .into_iter()
            .filter_map(|[a, b, c]| {
                Some([*idx_map.get(&a)?, *idx_map.get(&b)?, *idx_map.get(&c)?])
            })
            .collect()
    }

    /// Register a PBR material on this mesh (deduplicating by name/params) and return its material slot index.
    pub fn add_material(&mut self, mat: Material) -> u16 {
        if let Some(pos) = self.materials.iter().position(|m| m == &mat) {
            return pos as u16;
        }
        let idx = self.materials.len() as u16;
        self.materials.push(mat);
        idx
    }

    /// Assign a PBR material to all faces (or only faces matching `tag_filter` if `Some`).
    pub fn assign_material(&mut self, mat: Material, tag_filter: Option<&str>) {
        // Ensure slot 0 exists if we're assigning a subset of faces so untagged faces keep default
        if tag_filter.is_some() && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let id = self.add_material(mat);
        for f in &mut self.faces {
            if tag_filter.map_or(true, |t| f.has_tag(t)) {
                f.mat_id = id;
            }
        }
    }

    pub fn alloc_lineage(&mut self) -> LineageId {
        let id = self.next_lineage;
        self.next_lineage += 1;
        id
    }

    pub fn add_vert(&mut self, p: Vec3) -> usize {
        let idx = self.verts.len();
        self.verts.push(p);
        idx
    }

    pub fn add_face(&mut self, verts: impl Into<SmallVec<[usize; 4]>>, op_id: u32, tag: Option<&str>) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.add_tag(t);
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn add_face_with_tags(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        lineage: Option<LineageId>,
        tags: &[String],
    ) -> usize {
        let lid = lineage.unwrap_or_else(|| self.alloc_lineage());
        let mut f = Face::new(verts, lid, op_id);
        for t in tags {
            f.add_tag(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn tag_all_faces(&mut self, tag: &str) {
        for f in &mut self.faces {
            f.add_tag(tag);
        }
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.include(v);
        }
        bb
    }

    /// Newell's method for robust polygon normal.
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        let mut norm = Vec3::ZERO;
        for i in 0..n {
            let a = self.verts[fv[i]];
            let b = self.verts[fv[(i + 1) % n]];
            norm.x += (a.y - b.y) * (a.z + b.z);
            norm.y += (a.z - b.z) * (a.x + b.x);
            norm.z += (a.x - b.x) * (a.y + b.y);
        }
        norm.normalized()
    }

    pub fn face_area(&self, fi: usize) -> f64 {
        let fv = &self.faces[fi].verts;
        if fv.len() < 3 {
            return 0.0;
        }
        let mut area_vec = Vec3::ZERO;
        let v0 = self.verts[fv[0]];
        for i in 1..(fv.len() - 1) {
            let e1 = self.verts[fv[i]] - v0;
            let e2 = self.verts[fv[i + 1]] - v0;
            area_vec = area_vec + e1.cross(e2);
        }
        0.5 * area_vec.len()
    }

    pub fn face_centroid(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        if fv.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in fv {
            sum = sum + self.verts[vi];
        }
        sum / (fv.len() as f64)
    }

    pub fn build_adjacency(&self) -> EdgeAdjacency {
        let mut edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
        let mut directed_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
                *directed_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        EdgeAdjacency {
            edge_faces,
            directed_counts,
        }
    }

    /// Dihedral angle (in radians, 0 = coplanar, pi/2 = 90deg corner) between two incident faces.
    pub fn dihedral_angle(&self, f0: usize, f1: usize) -> f64 {
        let n0 = self.face_normal(f0);
        let n1 = self.face_normal(f1);
        let d = n0.dot(n1).clamp(-1.0, 1.0);
        d.acos()
    }

    /// Triangulate a single face using fan (for convex) or ear-clipping (for concave n-gons).
    pub fn triangulate_face(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([fv[0], fv[1], fv[2]]);
            return out;
        }
        if n == 4 {
            // Split along shorter diagonal to avoid sliver triangles on quads
            let d02 = (self.verts[fv[0]] - self.verts[fv[2]]).len_sq();
            let d13 = (self.verts[fv[1]] - self.verts[fv[3]]).len_sq();
            if d02 <= d13 {
                out.push([fv[0], fv[1], fv[2]]);
                out.push([fv[0], fv[2], fv[3]]);
            } else {
                out.push([fv[1], fv[2], fv[3]]);
                out.push([fv[1], fv[3], fv[0]]);
            }
            return out;
        }

        // General ear-clipping projected onto face normal plane
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];

        let proj = |vi: usize| -> (f64, f64) {
            let d = self.verts[vi] - origin;
            (d.dot(u_axis), d.dot(v_axis))
        };

        let mut poly: Vec<usize> = fv.iter().copied().collect();
        let mut guard = poly.len() * poly.len() + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = proj(prev);
                let b = proj(curr);
                let c = proj(next);
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let mut any_inside = false;
                for j in 0..m {
                    let vj = poly[j];
                    if vj == prev || vj == curr || vj == next {
                        continue;
                    }
                    if point_in_tri_2d(proj(vj), a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                // Fallback fan if polygon is slightly non-planar
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    pub fn triangulated(&self) -> PolyMesh {
        let mut out = PolyMesh::new();
        out.verts = self.verts.clone();
        out.next_lineage = self.next_lineage;
        for (fi, f) in self.faces.iter().enumerate() {
            for tri in self.triangulate_face(fi) {
                let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                nf.tags = f.tags.clone();
                out.faces.push(nf);
            }
        }
        out
    }

    pub fn translate(&mut self, delta: Vec3) {
        for v in &mut self.verts {
            *v = *v + delta;
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for v in &mut self.verts {
            v.x *= s.x;
            v.y *= s.y;
            v.z *= s.z;
        }
        // Flip winding if odd number of negative scale axes
        if s.x * s.y * s.z < 0.0 {
            self.flip_winding();
        }
    }

    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        for v in &mut self.verts {
            *v = v.rotate_euler_xyz_deg(rx, ry, rz);
        }
    }

    pub fn flip_winding(&mut self) {
        for f in &mut self.faces {
            f.verts.reverse();
        }
    }

    pub fn signed_volume(&self) -> f64 {
        let mut vol6 = 0.0;
        for fi in 0..self.faces.len() {
            for [a, b, c] in self.triangulate_face(fi) {
                let va = self.verts[a];
                let vb = self.verts[b];
                let vc = self.verts[c];
                vol6 += va.dot(vb.cross(vc));
            }
        }
        vol6 / 6.0
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        if self.signed_volume() < 0.0 {
            self.flip_winding();
            true
        } else {
            false
        }
    }

    /// Weld duplicate vertices within `tol` using a deterministic O(N log N) X-sorted spatial sweep
    /// (zero HashMaps, zero per-cell heap allocations), drop degenerate faces, and compact vertices.
    pub fn weld_and_clean(&mut self, tol: f64) {
        let nv = self.verts.len();
        if nv == 0 {
            return;
        }
        let tol_sq = tol * tol;
        let mut order: Vec<usize> = (0..nv).collect();
        let verts = &self.verts;
        order.sort_unstable_by(|&a, &b| {
            verts[a]
                .x
                .total_cmp(&verts[b].x)
                .then_with(|| verts[a].y.total_cmp(&verts[b].y))
                .then_with(|| verts[a].z.total_cmp(&verts[b].z))
                .then_with(|| a.cmp(&b))
        });

        let mut remap: Vec<usize> = vec![0; nv];
        let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
        // `new_verts` is emitted in non-decreasing X order, so scanning backwards stops as soon as `p.x - q.x > tol`.
        for &orig_i in &order {
            let p = verts[orig_i];
            let mut found = None;
            let mut k = new_verts.len();
            while k > 0 {
                k -= 1;
                let q = new_verts[k];
                if p.x - q.x > tol {
                    break;
                }
                if (p - q).len_sq() <= tol_sq {
                    found = Some(k);
                    break;
                }
            }
            if let Some(ni) = found {
                remap[orig_i] = ni;
            } else {
                let ni = new_verts.len();
                new_verts.push(p);
                remap[orig_i] = ni;
            }
        }

        self.verts = new_verts;
        let mut clean_faces: Vec<Face> = Vec::with_capacity(self.faces.len());
        for mut f in self.faces.drain(..) {
            let mut dedup: SmallVec<[usize; 4]> = SmallVec::new();
            for &vi in &f.verts {
                let nvi = remap[vi];
                if dedup.last().copied() != Some(nvi) {
                    dedup.push(nvi);
                }
            }
            if dedup.len() > 1 && dedup.first() == dedup.last() {
                dedup.pop();
            }
            if dedup.len() < 3 {
                continue;
            }
            f.verts = dedup;
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..(f.verts.len() - 1) {
                area2 = area2 + (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            if area2.len_sq() > 1e-24 {
                clean_faces.push(f);
            }
        }
        self.faces = clean_faces;
        self.compact_unused_verts();
    }

    pub fn compact_unused_verts(&mut self) {
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < used.len() {
                    used[vi] = true;
                }
            }
        }
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut new_verts = Vec::with_capacity(self.verts.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_verts.len();
                new_verts.push(self.verts[i]);
            }
        }
        self.verts = new_verts;
        for f in &mut self.faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }
    }

    /// Merge another mesh's geometry and materials into self (disjoint append, no boolean).
    pub fn append_mesh(&mut self, other: &PolyMesh) {
        let offset = self.verts.len();
        self.verts.extend_from_slice(&other.verts);
        let mat_remap: Vec<u16> = if other.materials.is_empty() {
            Vec::new()
        } else {
            if self.materials.is_empty() && !self.faces.is_empty() {
                self.materials.push(Material::default());
            }
            other.materials.iter().map(|m| self.add_material(m.clone())).collect()
        };
        for f in &other.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += offset;
            }
            if !mat_remap.is_empty() {
                nf.mat_id = mat_remap.get(nf.mat_id as usize).copied().unwrap_or(0);
            }
            nf.lineage = self.alloc_lineage();
            self.faces.push(nf);
        }
    }

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        let mut map = BTreeMap::new();
        for f in &self.faces {
            for t in &f.tags {
                *map.entry(t.clone()).or_insert(0) += 1;
            }
        }
        map
    }
}

fn point_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let s1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let s2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let s3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    s1 >= -1e-12 && s2 >= -1e-12 && s3 >= -1e-12
}
