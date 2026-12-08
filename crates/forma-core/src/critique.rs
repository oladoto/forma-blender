//! Cheap geometric sanity checks an agent can run instead of a render:
//! loose pieces, floating geometry, extreme proportions, odd scale.

use crate::mesh::PolyMesh;

/// Face-connected pieces as (face count, bbox min, bbox max), largest first.
pub fn components(mesh: &PolyMesh) -> Vec<(usize, [f64; 3], [f64; 3])> {
    let n = mesh.verts.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    // Boolean seams can leave coincident but unwelded vertices; treat equal positions as one.
    let mut seen = std::collections::HashMap::new();
    for (i, v) in mesh.verts.iter().enumerate() {
        let key = ((v.x * 1e6).round() as i64, (v.y * 1e6).round() as i64, (v.z * 1e6).round() as i64);
        let j = *seen.entry(key).or_insert(i);
        if j != i {
            let (a, b) = (find(&mut parent, i), find(&mut parent, j));
            parent[a] = b;
        }
    }
    for f in &mesh.faces {
        let first = f.verts[0];
        for &v in &f.verts[1..] {
            let (a, b) = (find(&mut parent, first), find(&mut parent, v));
            parent[a] = b;
        }
    }
    let mut counts: std::collections::HashMap<usize, (usize, [f64; 3], [f64; 3])> = std::collections::HashMap::new();
    for f in &mesh.faces {
        let e = counts.entry(find(&mut parent, f.verts[0])).or_insert((0, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3]));
        e.0 += 1;
        for &v in f.verts.iter() {
            let p = mesh.verts[v];
            for (k, x) in [p.x, p.y, p.z].into_iter().enumerate() {
                e.1[k] = e.1[k].min(x);
                e.2[k] = e.2[k].max(x);
            }
        }
    }
    let mut c: Vec<_> = counts.into_values().collect();
    c.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    c
}

pub fn critique(mesh: &PolyMesh) -> Vec<String> {
    let mut out = Vec::new();
    if mesh.faces.is_empty() {
        return vec!["EMPTY: part has no faces (a cut/intersect removed everything?)".into()];
    }
    let comp = components(mesh);
    if comp.len() > 1 {
        out.push(format!(
            "LOOSE: {} disconnected pieces; pieces that should touch must overlap by a few mm so `add` fuses them. Smaller ones: {}",
            comp.len(),
            comp[1..comp.len().min(5)]
                .iter()
                .map(|(n, lo, hi)| format!("{n} faces at [{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]", lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    let bb = mesh.aabb();
    let s = bb.size();
    let dims = [s.x, s.y, s.z];
    let (mx, mn) = (dims.iter().cloned().fold(0.0, f64::max), dims.iter().cloned().fold(f64::INFINITY, f64::min));
    if mx > 1000.0 || mx < 1e-3 {
        out.push(format!("SCALE: largest dimension {mx:.4} m; units are meters"));
    }
    if mn > 0.0 && mx / mn > 100.0 {
        out.push(format!("ASPECT: {:.0}:1 slab/needle; check dimensions", mx / mn));
    }
    if bb.min.z > 0.01 * mx.max(1e-9) + 1e-6 {
        out.push(format!("FLOATING: lowest point z={:.3}; use z0=0 or `align_z0(0)` if it should rest on the ground", bb.min.z));
    }
    if out.is_empty() {
        out.push("OK: single piece, grounded, sane proportions".into());
    }
    out
}
