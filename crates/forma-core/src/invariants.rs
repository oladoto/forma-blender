//! Automatic post-operation topological & geometric invariant checker.

use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[inline]
fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        parent[rb as usize] = ra;
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInvariants {
    pub verts: usize,
    pub edges: usize,
    pub faces: usize,
    pub tris: usize,
    pub euler: i64,
    pub genus: i64,
    pub watertight: bool,
    pub consistent_winding: bool,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub components: usize,
    pub signed_volume: f64,
    pub volume: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub tags: BTreeMap<String, usize>,
}

/// Volume for agents: fixed 3 decimals normally, scientific when small (metre-scale models would print 0.000).
pub fn fmt_vol(v: f64) -> String {
    if v == 0.0 || v.abs() >= 0.01 { format!("{v:.3}") } else { format!("{v:.3e}") }
}

/// Length: 2 decimals normally, 4 for sub-0.1 magnitudes.
pub fn fmt_len(v: f64) -> String {
    if v == 0.0 || v.abs() >= 0.1 { format!("{v:.2}") } else { format!("{v:.4}") }
}

impl MeshInvariants {
    /// Sort-based, zero-HashMap invariant computation with Union-Find component counting.
    pub fn compute(mesh: &PolyMesh) -> Self {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        let mut nan_verts = 0usize;
        let mut bb = Aabb::empty();
        for &v in &mesh.verts {
            if !v.is_finite() {
                nan_verts += 1;
            }
            bb.include(v);
        }

        // Single-pass half-edge collection, face area/tri count, and signed volume!
        let mut half_edges: Vec<(u32, u32, u32, i8)> = Vec::with_capacity(faces * 4);
        let mut degenerate_faces = 0usize;
        let mut tris = 0usize;
        let mut vol6 = 0.0f64;

        for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            if n >= 3 {
                tris += n - 2;
                let v0 = mesh.verts[fv[0]];
                let mut area_vec = Vec3::ZERO;
                if n == 3 {
                    let v1 = mesh.verts[fv[1]];
                    let v2 = mesh.verts[fv[2]];
                    area_vec = (v1 - v0).cross(v2 - v0);
                    vol6 += v0.dot(v1.cross(v2));
                } else {
                    for k in 1..(n - 1) {
                        let e1 = mesh.verts[fv[k]] - v0;
                        let e2 = mesh.verts[fv[k + 1]] - v0;
                        area_vec = area_vec + e1.cross(e2);
                    }
                    for [a, b, c] in mesh.triangulate_face(fi) {
                        vol6 += mesh.verts[a].dot(mesh.verts[b].cross(mesh.verts[c]));
                    }
                }
                if 0.5 * area_vec.len() < 1e-12 {
                    degenerate_faces += 1;
                }
            } else {
                degenerate_faces += 1;
            }
            let fi32 = fi as u32;
            for i in 0..n {
                let u = fv[i];
                let v = fv[(i + 1) % n];
                if u == v {
                    continue;
                }
                if u < v {
                    half_edges.push((u as u32, v as u32, fi32, 1));
                } else {
                    half_edges.push((v as u32, u as u32, fi32, -1));
                }
            }
        }

        half_edges.sort_unstable_by_key(|&(u, v, _, _)| ((u as u64) << 32) | (v as u64));

        let mut parent: Vec<u32> = (0..faces as u32).collect();
        let mut edges = 0usize;
        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut consistent_winding = true;

        let mut i = 0;
        let m = half_edges.len();
        while i < m {
            let u = half_edges[i].0;
            let v = half_edges[i].1;
            let f0 = half_edges[i].2;
            let mut j = i + 1;
            let mut dir_sum = half_edges[i].3 as i32;
            while j < m && half_edges[j].0 == u && half_edges[j].1 == v {
                dir_sum += half_edges[j].3 as i32;
                dsu_union(&mut parent, f0, half_edges[j].2);
                j += 1;
            }
            edges += 1;
            let run = j - i;
            if run == 1 {
                boundary_edges += 1;
            } else if run == 2 {
                if dir_sum != 0 {
                    consistent_winding = false;
                }
            } else {
                non_manifold_edges += 1;
                consistent_winding = false;
            }
            i = j;
        }

        let mut components = 0usize;
        for fi in 0..faces as u32 {
            if dsu_find(&mut parent, fi) == fi {
                components += 1;
            }
        }

        let euler = (verts as i64) - (edges as i64) + (faces as i64);
        let signed_volume = vol6 / 6.0;
        let watertight = faces > 0 && boundary_edges == 0 && non_manifold_edges == 0 && nan_verts == 0;
        let genus = if watertight {
            ((2 * (components as i64) - euler) / 2).max(0)
        } else {
            0
        };
        let (bmin, bmax, sz) = if bb.is_valid() {
            (bb.min.to_array(), bb.max.to_array(), bb.size().to_array())
        } else {
            (Vec3::ZERO.to_array(), Vec3::ZERO.to_array(), Vec3::ZERO.to_array())
        };

        Self {
            verts,
            edges,
            faces,
            tris,
            euler,
            genus,
            watertight,
            consistent_winding,
            non_manifold_edges,
            boundary_edges,
            degenerate_faces,
            nan_verts,
            components,
            signed_volume,
            volume: signed_volume.abs(),
            bbox_min: bmin,
            bbox_max: bmax,
            size: sz,
            tags: mesh.tag_histogram(),
        }
    }

    pub fn is_valid_solid(&self) -> bool {
        self.watertight && self.consistent_winding && self.nan_verts == 0 && self.signed_volume > 0.0
    }

    pub fn summary_line(&self, name: &str) -> String {
        let wt = if self.faces == 0 {
            "EMPTY"
        } else if self.watertight && self.consistent_winding {
            "ok"
        } else {
            "BAD"
        };
        let l = fmt_len;
        let mut s = format!(
            "- {name}: V={} F={} WT={wt} NM={} B={} g={} vol={} bbox=[{},{},{}]..[{},{},{}] size=[{},{},{}]",
            self.verts,
            self.faces,
            self.non_manifold_edges,
            self.boundary_edges,
            self.genus,
            fmt_vol(self.volume),
            l(self.bbox_min[0]), l(self.bbox_min[1]), l(self.bbox_min[2]),
            l(self.bbox_max[0]), l(self.bbox_max[1]), l(self.bbox_max[2]),
            l(self.size[0]), l(self.size[1]), l(self.size[2]),
        );
        if !self.tags.is_empty() {
            let tag_str: Vec<String> = self
                .tags
                .iter()
                .take(8)
                .map(|(k, v)| format!("{k}({v})"))
                .collect();
            s.push_str(&format!("\n  tags: {}", tag_str.join(" ")));
        }
        s
    }
}
