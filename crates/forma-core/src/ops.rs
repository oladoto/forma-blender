//! Watertight topological & geometric modeling operations operating via semantic selectors.
//! Includes: extrude, inset, bevel (exact circular/chamfer fillets + general polyhedral bevel),
//! Catmull-Clark subdivision, shell/hollow, mirror, linear/radial/grid arrays, and relational placement.

use crate::boolean::{boolean_op, BoolOp};
use crate::math::Vec3;
use crate::mesh::{edge_key, Face, LineageId, PolyMesh};
use crate::primitives::make_extrude_2d;
use crate::selector::{EdgeSelector, FaceSelector};
use smallvec::{smallvec, SmallVec};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Extrude selected faces along their average normal (or explicit offset vector),
/// replacing the selected patch with clean side walls and an extruded cap.
pub fn extrude_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    dist: f64,
    dir: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let selected: HashSet<usize> = sel.select(mesh).into_iter().collect();
    if selected.is_empty() {
        return Err("extrude: face selector matched 0 faces".into());
    }
    let avg_normal = if let Some(d) = dir {
        d.normalized()
    } else {
        let mut s = Vec3::ZERO;
        for &fi in &selected {
            s = s + mesh.face_normal(fi);
        }
        s.normalized()
    };
    if avg_normal.len_sq() < 1e-12 {
        return Err("extrude: selected faces have zero average normal".into());
    }
    let offset = avg_normal * dist;

    let mut out = mesh.clone();
    // Collect boundary directed edges of the selected region
    let mut sel_dir_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut sel_verts: HashSet<usize> = HashSet::new();
    for &fi in &selected {
        let fv = &mesh.faces[fi].verts;
        let n = fv.len();
        for i in 0..n {
            sel_verts.insert(fv[i]);
            sel_dir_edges.insert((fv[i], fv[(i + 1) % n]));
        }
    }

    // Duplicate vertices belonging to the selected patch
    let mut dup_map: HashMap<usize, usize> = HashMap::new();
    let mut sorted_verts: Vec<usize> = sel_verts.into_iter().collect();
    sorted_verts.sort_unstable();
    for v in sorted_verts {
        let nv = out.add_vert(mesh.verts[v] + offset);
        dup_map.insert(v, nv);
    }

    // Move selected faces onto duplicated vertices (preserving tags + adding "cap")
    for &fi in &selected {
        for vi in &mut out.faces[fi].verts {
            *vi = dup_map[vi];
        }
        out.faces[fi].add_tag("cap");
        out.faces[fi].op_id = op_id;
    }

    // Stitch boundary edges of the selected region with quad walls
    let mut wall_edges: Vec<(usize, usize)> = sel_dir_edges
        .iter()
        .copied()
        .filter(|&(u, v)| !sel_dir_edges.contains(&(v, u)))
        .collect();
    wall_edges.sort_unstable();
    for (u, v) in wall_edges {
        let nu = dup_map[&u];
        let nv = dup_map[&v];
        out.add_face(smallvec![u, v, nv, nu], op_id, Some("wall"));
    }

    out.ensure_outward_winding();
    Ok(out)
}

/// Inset each selected face toward its centroid by `amount` (metric distance clamped safely),
/// optionally offsetting the inner face along its normal by `depth`.
pub fn inset_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    amount: f64,
    depth: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let selected: Vec<usize> = sel.select(mesh);
    if selected.is_empty() {
        return Err("inset: face selector matched 0 faces".into());
    }
    let sel_set: HashSet<usize> = selected.iter().copied().collect();
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();

    for (fi, f) in mesh.faces.iter().enumerate() {
        if !sel_set.contains(&fi) {
            out.faces.push(f.clone());
            continue;
        }
        let c = mesh.face_centroid(fi);
        let nrm = mesh.face_normal(fi);
        let n = f.verts.len();
        // Compute max safe inset fraction from min centroid-to-vertex distance
        let min_r = f
            .verts
            .iter()
            .map(|&vi| (mesh.verts[vi] - c).len())
            .fold(f64::INFINITY, f64::min);
        let frac = if min_r > 1e-6 {
            (amount / min_r).clamp(0.02, 0.92)
        } else {
            0.2
        };

        let mut inner_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(n);
        for &vi in &f.verts {
            let p = mesh.verts[vi];
            let np = p.lerp(c, frac) + nrm * depth;
            inner_verts.push(out.add_vert(np));
        }
        // Rim quads
        for i in 0..n {
            let j = (i + 1) % n;
            out.add_face(
                smallvec![f.verts[i], f.verts[j], inner_verts[j], inner_verts[i]],
                op_id,
                Some("rim"),
            );
        }
        // Inner face
        let mut inner_tags = f.tags.clone();
        if !inner_tags.iter().any(|t| t == "inner") {
            inner_tags.push("inner".into());
        }
        out.add_face_with_tags(inner_verts, op_id, Some(f.lineage), &inner_tags);
    }
    out.ensure_outward_winding();
    Ok(out)
}

/// Exact polyhedral edge bevel supporting:
/// - Vertical edges on box/prismatic solids (exact circular corner fillet with `segments`)
/// - Top / bottom / outer rim edges on boxes, prisms, and cylinders (exact chamfer/fillet profile)
/// - General sharp-edge bevels on arbitrary convex/manifold polyhedra.
pub fn bevel_edges(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if width <= 1e-7 {
        return Ok(mesh.clone());
    }
    let segments = segments.clamp(1, 8);
    let edges = sel.select(mesh);
    if edges.is_empty() {
        return Err("bevel: edge selector matched 0 edges".into());
    }

    // Specialized exact path 1: Vertical edges of a Z-prism/box (e.g. beveled_enclosure)
    if matches!(sel, EdgeSelector::Vertical) {
        if let Some(filleted) = try_bevel_vertical_prism(mesh, width, segments, op_id) {
            return Ok(filleted);
        }
    }

    // Specialized exact path 2: TopRim / BottomRim / OuterRim on a Z-prism/box/cylinder
    if matches!(
        sel,
        EdgeSelector::TopRim | EdgeSelector::BottomRim | EdgeSelector::OuterRim
    ) {
        let do_top = matches!(sel, EdgeSelector::TopRim | EdgeSelector::OuterRim);
        let do_bot = matches!(sel, EdgeSelector::BottomRim | EdgeSelector::OuterRim);
        if let Some(beveled) = try_bevel_z_rims(mesh, width, segments, do_top, do_bot, op_id) {
            return Ok(beveled);
        }
    }

    // General path: chamfer/bevel arbitrary selected edges via vertex-split & corner bridging
    bevel_general_polyhedron(mesh, &edges, width, op_id)
}

/// Exact 2D corner-fillet + Z-extrusion for vertical edges of an axis-aligned Z-prism/box.
fn try_bevel_vertical_prism(
    mesh: &PolyMesh,
    radius: f64,
    segments: usize,
    op_id: u32,
) -> Option<PolyMesh> {
    let bb = mesh.aabb();
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    if z1 - z0 < 1e-6 {
        return None;
    }
    // Find top face polygon
    let top_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z > 0.99 && (mesh.face_centroid(fi).z - z1).abs() < 1e-3)
        .collect();
    if top_faces.len() != 1 {
        return None;
    }
    let fv = &mesh.faces[top_faces[0]].verts;
    if fv.len() < 3 {
        return None;
    }
    let poly: Vec<(f64, f64)> = fv.iter().map(|&vi| (mesh.verts[vi].x, mesh.verts[vi].y)).collect();
    let n = poly.len();
    let mut rounded: Vec<(f64, f64)> = Vec::with_capacity(n * (segments + 1));

    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (prev.0 - curr.0, prev.1 - curr.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = e1.0.hypot(e1.1);
        let l2 = e2.0.hypot(e2.1);
        if l1 < 1e-6 || l2 < 1e-6 {
            return None;
        }
        let u1 = (e1.0 / l1, e1.1 / l1);
        let u2 = (e2.0 / l2, e2.1 / l2);
        let d = radius.min(l1 * 0.45).min(l2 * 0.45);
        let p_start = (curr.0 + u1.0 * d, curr.1 + u1.1 * d);
        let p_end = (curr.0 + u2.0 * d, curr.1 + u2.1 * d);

        if segments == 1 {
            rounded.push(p_start);
            rounded.push(p_end);
        } else {
            // Circular fillet tangent to both edges at p_start and p_end
            let dot = (u1.0 * u2.0 + u1.1 * u2.1).clamp(-0.999, 0.999);
            let half_angle = dot.acos() * 0.5;
            let tan_half = half_angle.tan();
            let arc_r = d * tan_half;
            // Bisector direction pointing inward
            let bis = (u1.0 + u2.0, u1.1 + u2.1);
            let bl = bis.0.hypot(bis.1);
            if bl < 1e-6 {
                rounded.push(p_start);
                rounded.push(p_end);
                continue;
            }
            let dist_c = d / half_angle.cos();
            let center = (curr.0 + (bis.0 / bl) * dist_c, curr.1 + (bis.1 / bl) * dist_c);
            let a0 = (p_start.1 - center.1).atan2(p_start.0 - center.0);
            let mut a1 = (p_end.1 - center.1).atan2(p_end.0 - center.0);
            let mut da = a1 - a0;
            while da > PI {
                da -= 2.0 * PI;
            }
            while da < -PI {
                da += 2.0 * PI;
            }
            a1 = a0 + da;
            for s in 0..=segments {
                let t = (s as f64) / (segments as f64);
                let a = a0 + (a1 - a0) * t;
                rounded.push((center.0 + arc_r * a.cos(), center.1 + arc_r * a.sin()));
            }
        }
    }
    let mut res = make_extrude_2d(&rounded, z0, z1, op_id).ok()?;
    res.tag_all_faces("bevel");
    Some(res)
}

/// Extract ordered horizontal rings `(poly_xy, z)` from bottom face to top face on a Z-prism
/// (including prisms that already have a top or bottom bevel!). Returns `None` if mesh is not a layered Z-prism.
fn extract_z_prism_rings(mesh: &PolyMesh, bot_fi: usize, top_fi: usize) -> Option<Vec<(Vec<(f64, f64)>, f64)>> {
    let bot_raw = &mesh.faces[bot_fi].verts;
    let top_raw = &mesh.faces[top_fi].verts;
    let n = bot_raw.len();
    if n < 3 || top_raw.len() != n {
        return None;
    }
    // Bottom face normal points -Z, so reversing gives CCW order looking from +Z
    let mut cur_ring: Vec<usize> = bot_raw.iter().rev().copied().collect();
    let mut visited_faces = vec![false; mesh.faces.len()];
    visited_faces[bot_fi] = true;
    visited_faces[top_fi] = true;

    // Build fast edge -> incident faces lookup
    let adj = mesh.build_adjacency();
    let mut rings: Vec<(Vec<(f64, f64)>, f64)> = Vec::new();
    let ring_to_xy_z = |ring: &[usize]| -> Option<(Vec<(f64, f64)>, f64)> {
        let z = mesh.verts[ring[0]].z;
        let mut pts = Vec::with_capacity(ring.len());
        for &vi in ring {
            let p = mesh.verts[vi];
            if (p.z - z).abs() > 1e-3 {
                return None;
            }
            pts.push((p.x, p.y));
        }
        Some((pts, z))
    };
    rings.push(ring_to_xy_z(&cur_ring)?);

    let top_set: HashSet<usize> = top_raw.iter().copied().collect();
    for _step in 0..64 {
        if cur_ring.iter().all(|v| top_set.contains(v)) {
            break;
        }
        let mut next_ring = vec![usize::MAX; n];
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            let inc = adj.edge_faces.get(&edge_key(u, v))?;
            let quad_fi = *inc.iter().find(|&&fi| !visited_faces[fi])?;
            let qv = &mesh.faces[quad_fi].verts;
            if qv.len() != 4 {
                return None;
            }
            // Find the edge opposite to (u, v) in quad `qv`
            let pos_u = qv.iter().position(|&x| x == u)?;
            let pos_v = qv.iter().position(|&x| x == v)?;
            let (u_up, v_up) = if (pos_u + 1) % 4 == pos_v {
                (qv[(pos_u + 3) % 4], qv[(pos_v + 1) % 4])
            } else if (pos_v + 1) % 4 == pos_u {
                (qv[(pos_u + 1) % 4], qv[(pos_v + 3) % 4])
            } else {
                return None;
            };
            if next_ring[j] != usize::MAX && next_ring[j] != u_up {
                return None;
            }
            next_ring[j] = u_up;
            let nj = (j + 1) % n;
            if next_ring[nj] != usize::MAX && next_ring[nj] != v_up {
                return None;
            }
            next_ring[nj] = v_up;
        }
        if next_ring.iter().any(|&x| x == usize::MAX) {
            return None;
        }
        // Mark strip quads visited
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            if let Some(inc) = adj.edge_faces.get(&edge_key(u, v)) {
                for &fi in inc {
                    visited_faces[fi] = true;
                }
            }
        }
        rings.push(ring_to_xy_z(&next_ring)?);
        cur_ring = next_ring;
    }
    if rings.len() < 2 || !cur_ring.iter().all(|v| top_set.contains(v)) {
        return None;
    }
    Some(rings)
}

fn inset_ccw_poly(poly: &[(f64, f64)], inset_d: f64) -> Vec<(f64, f64)> {
    if inset_d <= 1e-9 {
        return poly.to_vec();
    }
    let n = poly.len();
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = e1.0.hypot(e1.1).max(1e-9);
        let l2 = e2.0.hypot(e2.1).max(1e-9);
        // Inward normals for CCW polygon: (-ey, ex)
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            let mx = (n1.0 + n2.0) / denom;
            let my = (n1.1 + n2.1) / denom;
            out.push((curr.0 + mx * inset_d, curr.1 + my * inset_d));
        } else {
            let dx = cx - curr.0;
            let dy = cy - curr.1;
            let dl = dx.hypot(dy).max(1e-9);
            out.push((curr.0 + dx / dl * inset_d, curr.1 + dy / dl * inset_d));
        }
    }
    out
}

/// Exact top and/or bottom perimeter bevel on a Z-prism (box, hex prism, cylinder, etc.).
/// Preserves any existing bevel on the opposite rim so chained `bevel(top_rim) | bevel(bottom_rim)`
/// produces exact, non-shrinking geometry identical to `bevel(outer_rim)`.
fn try_bevel_z_rims(
    mesh: &PolyMesh,
    width: f64,
    segments: usize,
    do_top: bool,
    do_bot: bool,
    op_id: u32,
) -> Option<PolyMesh> {
    let bb = mesh.aabb();
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    let h = z1 - z0;
    if h < 1e-6 {
        return None;
    }
    let top_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z > 0.99 && (mesh.face_centroid(fi).z - z1).abs() < 1e-3)
        .collect();
    let bot_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z < -0.99 && (mesh.face_centroid(fi).z - z0).abs() < 1e-3)
        .collect();
    if top_faces.len() != 1 || bot_faces.len() != 1 {
        return None;
    }

    let existing = extract_z_prism_rings(mesh, bot_faces[0], top_faces[0])?;
    let n = existing[0].0.len();
    let k = existing.len();

    // Helper: check if two consecutive rings have identical XY (i.e. a vertical side wall)
    let is_same_xy = |a: &[(f64, f64)], b: &[(f64, f64)]| -> bool {
        a.iter().zip(b.iter()).all(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1) < 1e-4)
    };

    // Build final ring stack `(poly_xy, z, tag_from_prev)` preserving untouched ends!
    let mut final_rings: Vec<(Vec<(f64, f64)>, f64, &str)> = Vec::new();

    // Determine vertical span available at bottom & top
    let bot_avail = existing[1].1 - existing[0].1;
    let top_avail = existing[k - 1].1 - existing[k - 2].1;
    let bot_is_vert = is_same_xy(&existing[0].0, &existing[1].0);
    let top_is_vert = is_same_xy(&existing[k - 2].0, &existing[k - 1].0);

    // If k == 2 and both ends requested, share available height symmetrically
    let (w_bot, w_top) = if k == 2 && do_top && do_bot {
        let w = width.min(h * 0.45);
        (w, w)
    } else {
        let wb = width.min(bot_avail * 0.9);
        let wt = width.min(top_avail * 0.9);
        (wb, wt)
    };

    // Bottom end
    if do_bot && bot_is_vert && w_bot > 1e-7 {
        let base_poly = &existing[0].0;
        for s in 0..=segments {
            let t = (s as f64) / (segments as f64); // 0 = bottom cap inner, 1 = side start
            let (ins, dz) = if segments == 1 {
                (w_bot * (1.0 - t), w_bot * t)
            } else {
                let a = t * PI * 0.5;
                (w_bot * (1.0 - a.sin()), w_bot * (1.0 - a.cos()))
            };
            final_rings.push((inset_ccw_poly(base_poly, ins), z0 + dz, "bevel"));
        }
    } else {
        final_rings.push((existing[0].0.clone(), existing[0].1, "side"));
    }

    // Middle untouched rings (preserving any existing bevel on top or bottom!)
    for idx in 1..(k - 1) {
        let tag = if is_same_xy(&existing[idx - 1].0, &existing[idx].0) {
            "side"
        } else {
            "bevel"
        };
        final_rings.push((existing[idx].0.clone(), existing[idx].1, tag));
    }

    // Top end
    if do_top && top_is_vert && w_top > 1e-7 {
        let top_poly = &existing[k - 1].0;
        for s in 0..=segments {
            let t = (s as f64) / (segments as f64); // 0 = side end, 1 = top cap inner
            let (ins, dz) = if segments == 1 {
                (w_top * t, w_top * (1.0 - t))
            } else {
                let a = t * PI * 0.5;
                (w_top * (1.0 - a.cos()), w_top * (1.0 - a.sin()))
            };
            let tag = if s == 0 { "side" } else { "bevel" };
            final_rings.push((inset_ccw_poly(top_poly, ins), z1 - dz, tag));
        }
    } else {
        let tag = if is_same_xy(&existing[k - 2].0, &existing[k - 1].0) {
            "side"
        } else {
            "bevel"
        };
        final_rings.push((existing[k - 1].0.clone(), existing[k - 1].1, tag));
    }

    // Deduplicate consecutive rings at virtually identical Z & XY
    let mut clean_rings: Vec<(Vec<(f64, f64)>, f64, &str)> = Vec::with_capacity(final_rings.len());
    for r in final_rings {
        if let Some(prev) = clean_rings.last() {
            if (prev.1 - r.1).abs() < 1e-7 && is_same_xy(&prev.0, &r.0) {
                continue;
            }
        }
        clean_rings.push(r);
    }

    let mut m = PolyMesh::new();
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(clean_rings.len());
    for (p2, z, _) in &clean_rings {
        let mut ring = Vec::with_capacity(n);
        for &(x, y) in p2 {
            ring.push(m.add_vert(Vec3::new(x, y, *z)));
        }
        rings.push(ring);
    }

    // Bottom cap
    let bot_rev: SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    // Side & bevel quad strips
    for i in 0..(rings.len() - 1) {
        let tag = clean_rings[i + 1].2;
        for j in 0..n {
            let nj = (j + 1) % n;
            m.add_face(
                smallvec![rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]],
                op_id,
                Some(tag),
            );
        }
    }
    // Top cap
    let top_f: SmallVec<[usize; 4]> = rings.last().unwrap().iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Some(m)
}

/// General polyhedral chamfer for arbitrary selected edges via per-face corner shrinking.
fn bevel_general_polyhedron(
    mesh: &PolyMesh,
    selected_edges: &[(usize, usize)],
    width: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let sel_set: HashSet<(usize, usize)> = selected_edges.iter().copied().collect();
    let mut out = PolyMesh::new();
    let mut face_corner_map: HashMap<(usize, usize), usize> = HashMap::new(); // (fi, orig_v) -> new_v

    // Shrink corners of faces adjacent to selected edges
    let mut affected_verts: HashSet<usize> = HashSet::new();
    for &(u, v) in &sel_set {
        affected_verts.insert(u);
        affected_verts.insert(v);
    }

    let mut unaffected_map: HashMap<usize, usize> = HashMap::new();
    for (vi, &p) in mesh.verts.iter().enumerate() {
        if !affected_verts.contains(&vi) {
            unaffected_map.insert(vi, out.add_vert(p));
        }
    }

    for (fi, f) in mesh.faces.iter().enumerate() {
        let c = mesh.face_centroid(fi);
        let n = f.verts.len();
        let mut new_fv: SmallVec<[usize; 4]> = SmallVec::with_capacity(n);
        for i in 0..n {
            let v = f.verts[i];
            if !affected_verts.contains(&v) {
                new_fv.push(unaffected_map[&v]);
                continue;
            }
            let prev = f.verts[(i + n - 1) % n];
            let next = f.verts[(i + 1) % n];
            let e_prev_sel = sel_set.contains(&edge_key(prev, v));
            let e_next_sel = sel_set.contains(&edge_key(v, next));
            let p = mesh.verts[v];
            let np = if e_prev_sel || e_next_sel {
                let d_prev = (mesh.verts[prev] - p).normalized();
                let d_next = (mesh.verts[next] - p).normalized();
                let l_prev = (mesh.verts[prev] - p).len();
                let l_next = (mesh.verts[next] - p).len();
                let mut shift = Vec3::ZERO;
                if e_prev_sel {
                    shift = shift + d_prev * width.min(l_prev * 0.35);
                }
                if e_next_sel {
                    shift = shift + d_next * width.min(l_next * 0.35);
                }
                if shift.len_sq() < 1e-12 {
                    p.lerp(c, 0.1)
                } else {
                    p + shift
                }
            } else {
                p.lerp(c, (width / (p - c).len().max(1e-6)).min(0.35))
            };
            let nvi = out.add_vert(np);
            face_corner_map.insert((fi, v), nvi);
            new_fv.push(nvi);
        }
        out.add_face_with_tags(new_fv, op_id, Some(f.lineage), &f.tags);
    }

    // Bridge bevel quads across every edge touching affected vertices
    let adj = mesh.build_adjacency();
    for (&(u, v), inc_faces) in &adj.edge_faces {
        if inc_faces.len() != 2 {
            continue;
        }
        if !affected_verts.contains(&u) && !affected_verts.contains(&v) {
            continue;
        }
        let f0 = inc_faces[0];
        let f1 = inc_faces[1];
        // Determine orientation of (u, v) in f0
        let fv0 = &mesh.faces[f0].verts;
        let mut forward = false;
        for i in 0..fv0.len() {
            if fv0[i] == u && fv0[(i + 1) % fv0.len()] == v {
                forward = true;
                break;
            }
        }
        let (a, b) = if forward { (u, v) } else { (v, u) };
        let a0 = face_corner_map.get(&(f0, a)).copied().or_else(|| unaffected_map.get(&a).copied());
        let b0 = face_corner_map.get(&(f0, b)).copied().or_else(|| unaffected_map.get(&b).copied());
        let b1 = face_corner_map.get(&(f1, b)).copied().or_else(|| unaffected_map.get(&b).copied());
        let a1 = face_corner_map.get(&(f1, a)).copied().or_else(|| unaffected_map.get(&a).copied());
        if let (Some(a0), Some(b0), Some(b1), Some(a1)) = (a0, b0, b1, a1) {
            let mut quad: SmallVec<[usize; 4]> = SmallVec::new();
            for x in [a0, a1, b1, b0] {
                if quad.last().copied() != Some(x) {
                    quad.push(x);
                }
            }
            if quad.len() > 1 && quad.first() == quad.last() {
                quad.pop();
            }
            if quad.len() >= 3 {
                out.add_face(quad, op_id, Some("bevel"));
            }
        }
    }

    // Fill vertex corner patches for every affected vertex
    let mut v_to_faces: HashMap<usize, Vec<usize>> = HashMap::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for &vi in &f.verts {
            if affected_verts.contains(&vi) {
                v_to_faces.entry(vi).or_default().push(fi);
            }
        }
    }
    for (v, inc) in v_to_faces {
        if inc.len() < 3 {
            continue;
        }
        // Order incident corners angularly around average vertex normal
        let mut vn = Vec3::ZERO;
        for &fi in &inc {
            vn = vn + mesh.face_normal(fi);
        }
        let vn = vn.normalized();
        let u_ax = if vn.x.abs() < 0.9 {
            vn.cross(Vec3::X).normalized()
        } else {
            vn.cross(Vec3::Y).normalized()
        };
        let v_ax = vn.cross(u_ax).normalized();
        let center = mesh.verts[v];
        let mut corners: Vec<(f64, usize)> = inc
            .iter()
            .filter_map(|&fi| {
                let nvi = face_corner_map.get(&(fi, v)).copied()?;
                let d = out.verts[nvi] - center;
                Some((d.dot(v_ax).atan2(d.dot(u_ax)), nvi))
            })
            .collect();
        corners.sort_by(|a, b| a.0.total_cmp(&b.0));
        let poly: SmallVec<[usize; 4]> = corners.into_iter().map(|(_, vi)| vi).collect();
        if poly.len() >= 3 {
            out.add_face(poly, op_id, Some("bevel_corner"));
        }
    }

    out.weld_and_clean(1e-6);
    out.ensure_outward_winding();
    Ok(out)
}

/// Upper bound on faces a single subdivision step may produce (stays under the scene face budget so agents get a note instead of an error).
pub const SUBSURF_MAX_FACES: usize = 150_000;

/// Exact Catmull-Clark subdivision (`levels` iterations) on closed manifold polyhedral meshes.
pub fn subsurf_catmull_clark(mesh: &PolyMesh, levels: usize, op_id: u32) -> PolyMesh {
    subsurf_catmull_clark_creased(mesh, levels, None, op_id)
}

/// Crease-aware Catmull-Clark subdivision: when `crease_deg` is `Some(deg)` (e.g. `Some(55.0)`),
/// edges with dihedral angle >= `deg` act as sharp Hoppe/DeRose semi-sharp creases (preventing
/// rim/dimension shrinkage on bowls, housings, and mechanical solids).
pub fn subsurf_catmull_clark_creased(
    mesh: &PolyMesh,
    levels: usize,
    crease_deg: Option<f64>,
    op_id: u32,
) -> PolyMesh {
    subsurf_budgeted(mesh, levels, crease_deg, op_id).0
}

/// Like `subsurf_catmull_clark_creased` but also returns how many subdivision steps actually ran.
pub fn subsurf_budgeted(mesh: &PolyMesh, levels: usize, crease_deg: Option<f64>, op_id: u32) -> (PolyMesh, usize) {
    let cos_thresh = crease_deg.map(|d| d.to_radians().cos());
    let mut curr = mesh.clone();
    let mut done = 0;
    for _ in 0..levels.min(4) {
        // One step yields one quad per face corner; stop before the output exceeds the budget.
        let next_faces: usize = curr.faces.iter().map(|f| f.verts.len()).sum();
        if next_faces > SUBSURF_MAX_FACES {
            break;
        }
        curr = catmull_clark_step(&curr, cos_thresh, op_id);
        done += 1;
    }
    (curr, done)
}

/// Zero-HashMap, sort-based Catmull-Clark subdivision step (with optional sharp-crease preservation).
fn catmull_clark_step(mesh: &PolyMesh, crease_cos: Option<f64>, op_id: u32) -> PolyMesh {
    let n_verts = mesh.verts.len();
    let n_faces = mesh.faces.len();

    let face_normals: Vec<Vec3> = if crease_cos.is_some() {
        (0..n_faces).map(|fi| mesh.face_normal(fi)).collect()
    } else {
        Vec::new()
    };

    // 1. Face points & vertex-face accumulation in a single pass
    let mut face_pts: Vec<Vec3> = Vec::with_capacity(n_faces);
    let mut v_face_sum = vec![Vec3::ZERO; n_verts];
    let mut v_face_cnt = vec![0u32; n_verts];
    let mut half_edges: Vec<(u64, u32)> = Vec::with_capacity(n_faces * 4);

    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        let mut sum = Vec3::ZERO;
        for &vi in &f.verts {
            sum = sum + mesh.verts[vi];
        }
        let fp = if k > 0 { sum / (k as f64) } else { Vec3::ZERO };
        face_pts.push(fp);
        for i in 0..k {
            let vi = f.verts[i];
            let vj = f.verts[(i + 1) % k];
            v_face_sum[vi] = v_face_sum[vi] + fp;
            v_face_cnt[vi] += 1;
            if vi != vj {
                let (u, v) = if vi < vj { (vi, vj) } else { (vj, vi) };
                half_edges.push((((u as u64) << 32) | (v as u64), fi as u32));
            }
        }
    }

    // 2. Sort half-edges to find unique edges, edge points, and vertex-edge averages (zero HashMaps!)
    half_edges.sort_unstable_by_key(|&(k, _)| k);

    let mut v_edge_sum = vec![Vec3::ZERO; n_verts];
    let mut v_edge_cnt = vec![0u32; n_verts];
    let mut v_bnd_sum = vec![Vec3::ZERO; n_verts];
    let mut v_bnd_cnt = vec![0u32; n_verts];

    let mut edge_keys: Vec<u64> = Vec::with_capacity(half_edges.len() / 2 + 1);
    let mut edge_pts: Vec<Vec3> = Vec::with_capacity(half_edges.len() / 2 + 1);

    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let key = half_edges[i].0;
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let mut j = i + 1;
        while j < m && half_edges[j].0 == key {
            j += 1;
        }
        let run = j - i;
        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        let is_sharp_crease = if run == 2 {
            if let Some(ct) = crease_cos {
                let f0 = half_edges[i].1 as usize;
                let f1 = half_edges[i + 1].1 as usize;
                face_normals[f0].dot(face_normals[f1]) < ct
            } else {
                false
            }
        } else {
            true
        };
        let ep = if run == 2 && !is_sharp_crease {
            (mesh.verts[u] + mesh.verts[v] + face_pts[half_edges[i].1 as usize] + face_pts[half_edges[i + 1].1 as usize]) * 0.25
        } else {
            mid
        };
        edge_keys.push(key);
        edge_pts.push(ep);

        v_edge_sum[u] = v_edge_sum[u] + mid;
        v_edge_cnt[u] += 1;
        v_edge_sum[v] = v_edge_sum[v] + mid;
        v_edge_cnt[v] += 1;
        if run == 1 || is_sharp_crease {
            v_bnd_sum[u] = v_bnd_sum[u] + mid;
            v_bnd_cnt[u] += 1;
            v_bnd_sum[v] = v_bnd_sum[v] + mid;
            v_bnd_cnt[v] += 1;
        }
        i = j;
    }

    let n_edges = edge_keys.len();
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.verts.reserve(n_verts + n_faces + n_edges);
    out.faces.reserve(n_faces * 4);

    // 3. Updated original vertices at indices 0..n_verts (DeRose crease/corner rules!)
    for vi in 0..n_verts {
        let p = mesh.verts[vi];
        let np = if v_bnd_cnt[vi] >= 3 {
            // Sharp corner (3+ crease edges meet): pin exact vertex position!
            p
        } else if v_bnd_cnt[vi] > 0 {
            // Smooth crease curve: (6*P + v_prev + v_next)/8 = 0.5*P + 0.5*avg(midpoints)
            let r = v_bnd_sum[vi] / (v_bnd_cnt[vi] as f64);
            (r + p) * 0.5
        } else if v_face_cnt[vi] > 0 && v_edge_cnt[vi] == v_face_cnt[vi] {
            let n = v_face_cnt[vi] as f64;
            let f_avg = v_face_sum[vi] / n;
            let r_avg = v_edge_sum[vi] / n;
            (f_avg + r_avg * 2.0 + p * (n - 3.0)) / n
        } else {
            p
        };
        out.verts.push(np);
    }

    // 4. Face points at n_verts..n_verts+n_faces
    let face_pt_base = out.verts.len();
    out.verts.extend_from_slice(&face_pts);

    // 5. Edge points at edge_pt_base..edge_pt_base+n_edges (already sorted by edge_key!)
    let edge_pt_base = out.verts.len();
    out.verts.extend_from_slice(&edge_pts);

    // 6. Emit one quad per face corner using O(log E) binary search in sorted `edge_keys`
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fp_idx = face_pt_base + fi;
        let k = f.verts.len();
        for ci in 0..k {
            let v_curr = f.verts[ci];
            let v_next = f.verts[(ci + 1) % k];
            let v_prev = f.verts[(ci + k - 1) % k];
            let k_next = if v_curr < v_next {
                ((v_curr as u64) << 32) | (v_next as u64)
            } else {
                ((v_next as u64) << 32) | (v_curr as u64)
            };
            let k_prev = if v_prev < v_curr {
                ((v_prev as u64) << 32) | (v_curr as u64)
            } else {
                ((v_curr as u64) << 32) | (v_prev as u64)
            };
            if v_curr == v_next || v_prev == v_curr {
                continue;
            }
            let Ok(idx_next) = edge_keys.binary_search(&k_next) else { continue };
            let Ok(idx_prev) = edge_keys.binary_search(&k_prev) else { continue };
            let e_next = edge_pt_base + idx_next;
            let e_prev = edge_pt_base + idx_prev;
            let mut nf = Face::new(smallvec![v_curr, e_next, fp_idx, e_prev], f.lineage, op_id);
            nf.tags = f.tags.clone();
            nf.mat_id = f.mat_id;
            out.faces.push(nf);
        }
    }
    out
}

/// Hollow a closed solid with wall thickness `t`, optionally opening the top face
/// (ideal for enclosures, cups, housings).
pub fn shell_solid(
    mesh: &PolyMesh,
    thickness: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if thickness <= 1e-6 {
        return Err("shell thickness must be positive".into());
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let c = bb.center();
    let sx = (sz.x - 2.0 * thickness).max(1e-4) / sz.x.max(1e-6);
    let sy = (sz.y - 2.0 * thickness).max(1e-4) / sz.y.max(1e-6);
    if sx <= 0.01 || sy <= 0.01 {
        return Err("shell thickness exceeds part dimensions".into());
    }
    let mut inner = mesh.clone();
    if open_top {
        // Keep floor thickness = `thickness` at bottom, extend cavity above top to cut open cleanly
        let z_floor = bb.min.z + thickness;
        let z_top_ext = bb.max.z + thickness.max(0.1);
        for v in &mut inner.verts {
            v.x = c.x + (v.x - c.x) * sx;
            v.y = c.y + (v.y - c.y) * sy;
            let tz = ((v.z - bb.min.z) / sz.z.max(1e-6)).clamp(0.0, 1.0);
            v.z = z_floor + tz * (z_top_ext - z_floor);
        }
    } else {
        let sz_s = (sz.z - 2.0 * thickness).max(1e-4) / sz.z.max(1e-6);
        for v in &mut inner.verts {
            v.x = c.x + (v.x - c.x) * sx;
            v.y = c.y + (v.y - c.y) * sy;
            v.z = c.z + (v.z - c.z) * sz_s;
        }
    }
    boolean_op(mesh, &inner, BoolOp::Difference, Some("cavity"), op_id)
}

/// Mirror a mesh across the X=0, Y=0, or Z=0 plane, optionally unioning with the original.
pub fn mirror_mesh(mesh: &PolyMesh, axis: char, union_with_orig: bool, op_id: u32) -> Result<PolyMesh, String> {
    let mut m = mesh.clone();
    match axis.to_ascii_lowercase() {
        'x' => m.scale(Vec3::new(-1.0, 1.0, 1.0)),
        'y' => m.scale(Vec3::new(1.0, -1.0, 1.0)),
        'z' => m.scale(Vec3::new(1.0, 1.0, -1.0)),
        _ => return Err(format!("invalid mirror axis '{axis}' (use x, y, z)")),
    }
    if union_with_orig {
        boolean_op(mesh, &m, BoolOp::Union, Some("mirror"), op_id)
    } else {
        Ok(m)
    }
}

/// Repeat a mesh linearly (or union all instances).
pub fn array_linear(
    mesh: &PolyMesh,
    count: usize,
    step: Vec3,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("array count must be >= 1".into());
    }
    let max_cnt = if union_all { 32 } else { 64 };
    if count > max_cnt {
        return Err(format!("array count {count} exceeds limit ({max_cnt})"));
    }
    let mut acc = mesh.clone();
    for i in 1..count {
        let mut inst = mesh.clone();
        inst.translate(step * (i as f64));
        if union_all {
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
        } else {
            acc.append_mesh(&inst);
        }
    }
    Ok(acc)
}

/// Repeat a mesh radially around the Z axis.
pub fn array_radial(
    mesh: &PolyMesh,
    count: usize,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("radial array count must be >= 1".into());
    }
    let max_cnt = if union_all { 32 } else { 64 };
    if count > max_cnt {
        return Err(format!("radial array count {count} exceeds limit ({max_cnt})"));
    }
    let mut acc = mesh.clone();
    for i in 1..count {
        let mut inst = mesh.clone();
        inst.rotate_deg(0.0, 0.0, 360.0 * (i as f64) / (count as f64));
        if union_all {
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
        } else {
            acc.append_mesh(&inst);
        }
    }
    Ok(acc)
}

/// Topology-preserving Quadric Error Metric (QEM) mesh decimation with Edelsbrunner Link-Condition.
/// Reduces face count toward `target_ratio` (in `(0.05..=1.0]`) or `target_faces` while keeping
/// watertight manifold solids watertight (`NM=0`) and preventing normal flips.
pub fn decimate_mesh(
    mesh: &PolyMesh,
    target_ratio: f64,
    target_faces: Option<usize>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    use std::cmp::Ordering;
    use std::collections::{BinaryHeap, HashSet};

    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("decimate: empty mesh".into());
    }
    let ratio = target_ratio.clamp(0.05, 1.0);
    // Triangulate into working mesh
    let mut verts: Vec<Vec3> = mesh.verts.clone();
    let mut tris: Vec<([usize; 3], u16, SmallVec<[String; 2]>, LineageId, u32)> = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for tri in mesh.triangulate_face(fi) {
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                tris.push((tri, f.mat_id, f.tags.clone(), f.lineage, f.op_id));
            }
        }
    }
    let orig_tris = tris.len();
    let goal = target_faces
        .map(|tf| tf.max(4))
        .unwrap_or_else(|| ((orig_tris as f64) * ratio).round().max(4.0) as usize);
    if orig_tris <= goal {
        return Ok(mesh.clone());
    }

    // Per-vertex 4x4 symmetric Quadric Error Matrix stored as 10 upper-triangular floats
    #[derive(Clone, Copy, Default)]
    struct Quadric([f64; 10]);
    impl Quadric {
        fn add_plane(&mut self, a: f64, b: f64, c: f64, d: f64) {
            self.0[0] += a * a; self.0[1] += a * b; self.0[2] += a * c; self.0[3] += a * d;
            self.0[4] += b * b; self.0[5] += b * c; self.0[6] += b * d;
            self.0[7] += c * c; self.0[8] += c * d;
            self.0[9] += d * d;
        }
        fn add(&self, o: &Quadric) -> Quadric {
            let mut r = Quadric::default();
            for i in 0..10 { r.0[i] = self.0[i] + o.0[i]; }
            r
        }
        fn eval(&self, p: Vec3) -> f64 {
            let (x, y, z) = (p.x, p.y, p.z);
            let q = &self.0;
            (q[0]*x*x + 2.0*q[1]*x*y + 2.0*q[2]*x*z + 2.0*q[3]*x
             + q[4]*y*y + 2.0*q[5]*y*z + 2.0*q[6]*y
             + q[7]*z*z + 2.0*q[8]*z + q[9]).max(0.0)
        }
    }

    let mut quadrics = vec![Quadric::default(); verts.len()];
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    let mut alive_tri = vec![true; tris.len()];
    let mut alive_vert = vec![true; verts.len()];

    for (ti, (t, _, _, _, _)) in tris.iter().enumerate() {
        let p0 = verts[t[0]];
        let p1 = verts[t[1]];
        let p2 = verts[t[2]];
        let cr = (p1 - p0).cross(p2 - p0);
        let area2 = cr.len();
        if area2 > 1e-12 {
            let n = cr / area2;
            let w_sqrt = (area2 * 0.5).sqrt().max(1e-4);
            let d = -n.dot(p0);
            for &vi in t {
                quadrics[vi].add_plane(n.x * w_sqrt, n.y * w_sqrt, n.z * w_sqrt, d * w_sqrt);
            }
        }
        for &vi in t {
            v_tris[vi].push(ti);
        }
    }

    #[derive(Clone, Copy)]
    struct EdgeItem {
        cost: f64,
        u: usize,
        v: usize,
        ver_u: u32,
        ver_v: u32,
        best_pt: Vec3,
    }
    impl PartialEq for EdgeItem {
        fn eq(&self, other: &Self) -> bool { self.cost == other.cost && self.u == other.u && self.v == other.v }
    }
    impl Eq for EdgeItem {}
    impl PartialOrd for EdgeItem {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
    }
    impl Ord for EdgeItem {
        fn cmp(&self, other: &Self) -> Ordering {
            other.cost.total_cmp(&self.cost).then_with(|| self.u.cmp(&other.u)).then_with(|| self.v.cmp(&other.v))
        }
    }

    let qem_aabb_pad: f64 = 0.25;
    let qem_det_eps: f64 = 1e-8;
    let eval_edge = |u: usize, v: usize, verts: &[Vec3], quadrics: &[Quadric]| -> (f64, Vec3) {
        let q = quadrics[u].add(&quadrics[v]);
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let mut best = (q.eval(pm), pm);
        let eu = q.eval(pu);
        if eu < best.0 { best = (eu, pu); }
        let ev = q.eval(pv);
        if ev < best.0 { best = (ev, pv); }

        // Exact Garland-Heckbert 3x3 symmetric QEM optimal point: A * x = -b
        let a00 = q.0[0]; let a01 = q.0[1]; let a02 = q.0[2]; let b0 = -q.0[3];
        let a11 = q.0[4]; let a12 = q.0[5]; let b1 = -q.0[6];
        let a22 = q.0[7]; let b2 = -q.0[8];
        let c00 = a11 * a22 - a12 * a12;
        let c01 = a02 * a12 - a01 * a22;
        let c02 = a01 * a12 - a02 * a11;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if det.abs() > qem_det_eps {
            let inv_d = 1.0 / det;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = a01 * a02 - a00 * a12;
            let c22 = a00 * a11 - a01 * a01;
            let opt = Vec3::new(
                (c00 * b0 + c01 * b1 + c02 * b2) * inv_d,
                (c01 * b0 + c11 * b1 + c12 * b2) * inv_d,
                (c02 * b0 + c12 * b1 + c22 * b2) * inv_d,
            );
            let elen = (pu - pv).len() * qem_aabb_pad;
            let mn = Vec3::new(pu.x.min(pv.x) - elen, pu.y.min(pv.y) - elen, pu.z.min(pv.z) - elen);
            let mx = Vec3::new(pu.x.max(pv.x) + elen, pu.y.max(pv.y) + elen, pu.z.max(pv.z) + elen);
            if opt.x.is_finite() && opt.y.is_finite() && opt.z.is_finite()
                && opt.x >= mn.x && opt.x <= mx.x
                && opt.y >= mn.y && opt.y <= mx.y
                && opt.z >= mn.z && opt.z <= mx.z
            {
                let eo = q.eval(opt);
                if eo < best.0 {
                    best = (eo, opt);
                }
            }
        }
        let len_pen = (pu - pv).len_sq() * 1e-10;
        (best.0 + len_pen, best.1)
    };

    let mut vert_ver = vec![0u32; verts.len()];
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::with_capacity(tris.len() * 2);
    let mut heap: BinaryHeap<EdgeItem> = BinaryHeap::with_capacity(tris.len() * 2);

    for (t, _, _, _, _) in &tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let e = if a < b { (a, b) } else { (b, a) };
            if seen_edges.insert(e) {
                let (cost, best_pt) = eval_edge(e.0, e.1, &verts, &quadrics);
                heap.push(EdgeItem { cost, u: e.0, v: e.1, ver_u: 0, ver_v: 0, best_pt });
            }
        }
    }

    let mut live_count = orig_tris;
    let mut nbrs_u: Vec<usize> = Vec::with_capacity(16);
    let mut nbrs_v: Vec<usize> = Vec::with_capacity(16);

    while live_count > goal {
        let Some(item) = heap.pop() else { break };
        let (u, v) = (item.u, item.v);
        if !alive_vert[u] || !alive_vert[v] || vert_ver[u] != item.ver_u || vert_ver[v] != item.ver_v {
            continue;
        }

        // Gather neighbors of u and v across live incident triangles
        nbrs_u.clear();
        nbrs_v.clear();
        let mut shared_tris = 0usize;
        for &ti in &v_tris[u] {
            if !alive_tri[ti] { continue; }
            let t = tris[ti].0;
            let has_v = t[0] == v || t[1] == v || t[2] == v;
            if has_v { shared_tris += 1; }
            for &w in &t {
                if w != u && !nbrs_u.contains(&w) { nbrs_u.push(w); }
            }
        }
        if shared_tris != 2 {
            // Skip boundary or non-2-manifold edges to guarantee closed manifold preservation
            continue;
        }
        for &ti in &v_tris[v] {
            if !alive_tri[ti] { continue; }
            for &w in &tris[ti].0 {
                if w != v && !nbrs_v.contains(&w) { nbrs_v.push(w); }
            }
        }

        // Edelsbrunner Link-Condition: lk(u) ∩ lk(v) must equal the 2 opposite vertices of shared tris
        let common = nbrs_u.iter().filter(|w| **w != v && nbrs_v.contains(w)).count();
        if common != 2 {
            continue;
        }

        // Normal-flip & degeneracy check on all surviving incident triangles
        let new_p = item.best_pt;
        let mut bad = false;
        for &ti in v_tris[u].iter().chain(v_tris[v].iter()) {
            if !alive_tri[ti] { continue; }
            let t = tris[ti].0;
            if (t[0] == u || t[1] == u || t[2] == u) && (t[0] == v || t[1] == v || t[2] == v) {
                continue; // collapsed triangle
            }
            let old_n = (verts[t[1]] - verts[t[0]]).cross(verts[t[2]] - verts[t[0]]);
            let old_l = old_n.len();
            if old_l < 1e-12 { continue; }
            let p0 = if t[0] == u || t[0] == v { new_p } else { verts[t[0]] };
            let p1 = if t[1] == u || t[1] == v { new_p } else { verts[t[1]] };
            let p2 = if t[2] == u || t[2] == v { new_p } else { verts[t[2]] };
            let new_n = (p1 - p0).cross(p2 - p0);
            let new_l = new_n.len();
            if new_l < 1e-12 || (old_n.dot(new_n) / (old_l * new_l)) < 0.25 {
                bad = true;
                break;
            }
        }
        if bad {
            continue;
        }

        // Perform collapse: merge v into u at new_p
        verts[u] = new_p;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        alive_vert[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        let moved = std::mem::take(&mut v_tris[v]);
        for ti in moved {
            if !alive_tri[ti] { continue; }
            let t = &mut tris[ti].0;
            if t[0] == u || t[1] == u || t[2] == u {
                alive_tri[ti] = false;
                live_count = live_count.saturating_sub(1);
            } else {
                for slot in t.iter_mut() {
                    if *slot == v { *slot = u; }
                }
                v_tris[u].push(ti);
            }
        }
        v_tris[u].retain(|&ti| alive_tri[ti]);

        // Re-score incident edges of u
        let mut uniq_n: Vec<usize> = Vec::with_capacity(16);
        for &ti in &v_tris[u] {
            for &w in &tris[ti].0 {
                if w != u && alive_vert[w] && !uniq_n.contains(&w) {
                    uniq_n.push(w);
                }
            }
        }
        for w in uniq_n {
            let (a, b) = if u < w { (u, w) } else { (w, u) };
            let (cost, best_pt) = eval_edge(a, b, &verts, &quadrics);
            heap.push(EdgeItem { cost, u: a, v: b, ver_u: vert_ver[a], ver_v: vert_ver[b], best_pt });
        }
    }

    // Compact live vertices and triangles into output PolyMesh
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.next_lineage = mesh.next_lineage;
    let mut remap: Vec<Option<usize>> = vec![None; verts.len()];
    for (ti, (t, mat_id, tags, lineage, src_op)) in tris.into_iter().enumerate() {
        if !alive_tri[ti] { continue; }
        let mut nv = SmallVec::<[usize; 4]>::new();
        for vi in t {
            let mapped = match remap[vi] {
                Some(id) => id,
                None => {
                    let id = out.add_vert(verts[vi]);
                    remap[vi] = Some(id);
                    id
                }
            };
            nv.push(mapped);
        }
        // keep the source face lineage/op so selectors and `diff` still trace back after LOD reduction
        let _ = op_id;
        let mut f = crate::mesh::Face::new(nv, lineage, src_op);
        f.mat_id = mat_id;
        f.tags = tags;
        out.faces.push(f);
    }
    out.ensure_outward_winding();
    Ok(out)
}
