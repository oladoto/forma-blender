//! Fast native exporters: Binary glTF 2.0 (.glb), Wavefront (.obj), Binary (.stl),
//! and optional stock-Blender .blend bridge.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Compute deterministic triplanar box UV coordinates for vertex `p` on a face with normal `n`.
#[inline]
fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

/// Serialize a PolyMesh to binary glTF 2.0 (.glb) bytes in memory (zero disk I/O).
pub fn write_glb_bytes(mesh: &PolyMesh, yup: bool) -> Result<Vec<u8>, String> {
    let conv = |p: Vec3| -> [f32; 3] {
        if yup {
            [p.x as f32, p.z as f32, (-p.y) as f32]
        } else {
            p.to_f32_array()
        }
    };

    let has_mats = !mesh.materials.is_empty();
    let num_groups = if has_mats { mesh.materials.len() } else { 1 };
    let est_tris = mesh.faces.len() * 2;
    let corner_normals = mesh.compute_corner_normals();
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(est_tris * 3);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(est_tris * 3);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(est_tris * 3);
    let has_vcols = mesh.faces.iter().any(|f| f.vcols.len() == f.verts.len());
    let mut cols: Vec<[f32; 3]> = Vec::new();
    let mut group_indices: Vec<Vec<u32>> = (0..num_groups).map(|_| Vec::new()).collect();
    if num_groups == 1 {
        group_indices[0].reserve(est_tris * 3);
    }

    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];

    let use_weld = true; // key includes normal+uv+color, so welding never merges visibly different corners
    let mut vert_cache: std::collections::HashMap<([i32; 3], [i32; 3], [i32; 2], [i32; 3]), u32> = if use_weld {
        std::collections::HashMap::with_capacity(mesh.verts.len() * 2)
    } else {
        std::collections::HashMap::new()
    };

    for (fi, f) in mesh.faces.iter().enumerate() {
        let raw_n = mesh.face_normal(fi);
        let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
        let idxs = &mut group_indices[gid];
        let has_face_uvs = f.uvs.len() == f.verts.len();
        let cn = &corner_normals[fi];

        for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
            for ci in [ca, cb, cc] {
                let vi = f.verts[ci];
                let v = mesh.verts[vi];
                let p = conv(v);
                let n = conv(cn[ci]);
                let uv = if has_face_uvs { f.uvs[ci] } else { triplanar_uv(v, raw_n) };
                let col = if f.vcols.len() == f.verts.len() { f.vcols[ci] } else { [1.0; 3] };
                for k in 0..3 {
                    bmin[k] = bmin[k].min(p[k]);
                    bmax[k] = bmax[k].max(p[k]);
                }
                if use_weld {
                    let key = (
                        [(p[0] * 1e5).round() as i32, (p[1] * 1e5).round() as i32, (p[2] * 1e5).round() as i32],
                        [(n[0] * 1e4).round() as i32, (n[1] * 1e4).round() as i32, (n[2] * 1e4).round() as i32],
                        [(uv[0] * 1e5).round() as i32, (uv[1] * 1e5).round() as i32],
                        [(col[0] * 1e3).round() as i32, (col[1] * 1e3).round() as i32, (col[2] * 1e3).round() as i32],
                    );
                    let idx = *vert_cache.entry(key).or_insert_with(|| {
                        let id = positions.len() as u32;
                        positions.push(p);
                        normals.push(n);
                        uvs.push(uv);
                        if has_vcols { cols.push(col); }
                        id
                    });
                    idxs.push(idx);
                } else {
                    let id = positions.len() as u32;
                    positions.push(p);
                    normals.push(n);
                    uvs.push(uv);
                    if has_vcols { cols.push(col); }
                    idxs.push(id);
                }
            }
        }
    }

    if positions.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }

    // Build BIN chunk: positions | normals | uvs | indices_group_0 | indices_group_1 ...
    let pos_bytes_len = positions.len() * 12;
    let nrm_bytes_len = normals.len() * 12;
    let uv_bytes_len = uvs.len() * 8;
    let total_idx_count: usize = group_indices.iter().map(|g| g.len()).sum();
    let mut bin = Vec::with_capacity(pos_bytes_len + nrm_bytes_len + uv_bytes_len + total_idx_count * 4 + 8);
    for p in &positions {
        bin.extend_from_slice(&p[0].to_le_bytes());
        bin.extend_from_slice(&p[1].to_le_bytes());
        bin.extend_from_slice(&p[2].to_le_bytes());
    }
    let nrm_offset = bin.len();
    for n in &normals {
        bin.extend_from_slice(&n[0].to_le_bytes());
        bin.extend_from_slice(&n[1].to_le_bytes());
        bin.extend_from_slice(&n[2].to_le_bytes());
    }
    let uv_offset = bin.len();
    for uv in &uvs {
        bin.extend_from_slice(&uv[0].to_le_bytes());
        bin.extend_from_slice(&uv[1].to_le_bytes());
    }

    let col_offset = bin.len();
    for cc in &cols {
        for k in 0..3 { bin.extend_from_slice(&cc[k].to_le_bytes()); }
    }

    // Emit index slices for each non-empty material group
    let mut idx_views: Vec<(usize, usize, usize, usize)> = Vec::new(); // (gid, byte_offset, byte_len, count)
    for (gid, idxs) in group_indices.iter().enumerate() {
        if idxs.is_empty() {
            continue;
        }
        let off = bin.len();
        for &i in idxs {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        idx_views.push((gid, off, idxs.len() * 4, idxs.len()));
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    // Direct JSON serialization (zero serde_json::Value DOM allocation)
    let mut prims_json = String::new();
    let mut bviews_json = format!(
        r#"{{"buffer":0,"byteOffset":0,"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}},{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#,
        pos_bytes_len, nrm_offset, nrm_bytes_len, uv_offset, uv_bytes_len
    );
    let mut accs_json = format!(
        r#"{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC2"}}"#,
        positions.len(),
        bmin[0], bmin[1], bmin[2],
        bmax[0], bmax[1], bmax[2],
        normals.len(),
        uvs.len(),
    );

    let col_attr = if has_vcols { format!(",\"COLOR_0\":{}", 3 + idx_views.len()) } else { String::new() };
    for (k, &(gid, off, blen, cnt)) in idx_views.iter().enumerate() {
        let bv_idx = 3 + k;
        let acc_idx = 3 + k;
        bviews_json.push_str(&format!(
            r#",{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34963}}"#,
            off, blen
        ));
        accs_json.push_str(&format!(
            r#",{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            bv_idx, cnt
        ));
        if k > 0 {
            prims_json.push(',');
        }
        if has_mats {
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2{}}},"indices":{},"material":{},"mode":4}}"#,
                col_attr, acc_idx, gid
            ));
        } else {
            prims_json.push_str(&format!(
                r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2{}}},"indices":{},"mode":4}}"#,
                col_attr, acc_idx
            ));
        }
    }

    if has_vcols {
        bviews_json.push_str(&format!(r#",{{"buffer":0,"byteOffset":{},"byteLength":{},"target":34962}}"#, col_offset, cols.len() * 12));
        accs_json.push_str(&format!(r#",{{"bufferView":{},"componentType":5126,"count":{},"type":"VEC3"}}"#, 3 + idx_views.len(), cols.len()));
    }

    let mats_json = if has_mats {
        let mut s = String::from(r#","materials":["#);
        for (i, mat) in mesh.materials.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let escaped = mat.name.replace('\\', "\\\\").replace('"', "\\\"");
            s.push_str(&format!(
                r#"{{"name":"{}","pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}],"metallicFactor":{},"roughnessFactor":{}}}{}}}"#,
                escaped,
                mat.color[0], mat.color[1], mat.color[2], mat.color[3],
                mat.metallic, mat.roughness,
                if mat.color[3] < 1.0 { r#","alphaMode":"BLEND""# } else { "" }
            ));
        }
        s.push(']');
        s
    } else {
        String::new()
    };

    let mut json_bytes = format!(
        r#"{{"asset":{{"version":"2.0","generator":"forma-core 0.2"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"forma_mesh"}}],"meshes":[{{"name":"forma_mesh","primitives":[{}]}}]{},"buffers":[{{"byteLength":{}}}],"bufferViews":[{}],"accessors":[{}]}}"#,
        prims_json,
        mats_json,
        bin.len(),
        bviews_json,
        accs_json,
    )
    .into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    // GLB Header
    out.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    out.extend_from_slice(&2u32.to_le_bytes());          // version 2
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    // JSON Chunk
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    out.extend_from_slice(&json_bytes);
    // BIN Chunk
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a multi-object named scene graph to binary glTF 2.0 (`.glb`) with true mesh instancing.
/// Multiple nodes referencing the same `Arc<PolyMesh>` share a single glTF mesh buffer.
pub fn write_scene_glb_bytes(
    nodes: &[(&str, &std::sync::Arc<PolyMesh>, [f64; 3])],
    yup: bool,
) -> Result<Vec<u8>, String> {
    use std::collections::HashMap;
    if nodes.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    let conv = |p: Vec3| -> [f32; 3] {
        if yup { [p.x as f32, p.z as f32, (-p.y) as f32] } else { p.to_f32_array() }
    };

    let mut bin: Vec<u8> = Vec::new();
    let mut bviews: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut gltf_materials: Vec<serde_json::Value> = Vec::new();
    let mut mat_dedup: HashMap<String, usize> = HashMap::new();
    let mut gltf_meshes: Vec<serde_json::Value> = Vec::new();
    let mut mesh_ptr_map: HashMap<usize, usize> = HashMap::new();
    let mut gltf_nodes: Vec<serde_json::Value> = Vec::new();

    for &(node_name, arc_mesh, trans) in nodes {
        let ptr = std::sync::Arc::as_ptr(arc_mesh) as usize;
        let mesh_idx = if let Some(&existing) = mesh_ptr_map.get(&ptr) {
            existing
        } else {
            let mesh = arc_mesh.as_ref();
            let has_mats = !mesh.materials.is_empty();
            let num_groups = if has_mats { mesh.materials.len() } else { 1 };
            let corner_normals = mesh.compute_corner_normals();
            let mut positions: Vec<[f32; 3]> = Vec::new();
            let mut normals: Vec<[f32; 3]> = Vec::new();
            let mut uvs: Vec<[f32; 2]> = Vec::new();
            let has_vcols = mesh.faces.iter().any(|f| f.vcols.len() == f.verts.len());
            let mut cols: Vec<[f32; 3]> = Vec::new();
            let mut group_indices: Vec<Vec<u32>> = (0..num_groups).map(|_| Vec::new()).collect();
            let mut weld: HashMap<([i32; 3], [i32; 3], [i32; 2], [i32; 3]), u32> = HashMap::new();
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];

            for (fi, f) in mesh.faces.iter().enumerate() {
                let raw_n = mesh.face_normal(fi);
                let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
                let has_uvs = f.uvs.len() == f.verts.len();
                let cn = &corner_normals[fi];
                for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                    for ci in [ca, cb, cc] {
                        let vi = f.verts[ci];
                        let v = mesh.verts[vi];
                        let p = conv(v);
                        let n = conv(cn[ci]);
                        let uv = if has_uvs { f.uvs[ci] } else { triplanar_uv(v, raw_n) };
                        for k in 0..3 {
                            bmin[k] = bmin[k].min(p[k]);
                            bmax[k] = bmax[k].max(p[k]);
                        }
                        let col = if f.vcols.len() == f.verts.len() { f.vcols[ci] } else { [1.0; 3] };
                        // weld identical corners (position+normal+uv+color) so shared vertices are stored once
                        let key = (
                            [(p[0] * 1e5).round() as i32, (p[1] * 1e5).round() as i32, (p[2] * 1e5).round() as i32],
                            [(n[0] * 1e4).round() as i32, (n[1] * 1e4).round() as i32, (n[2] * 1e4).round() as i32],
                            [(uv[0] * 1e5).round() as i32, (uv[1] * 1e5).round() as i32],
                            [(col[0] * 1e3).round() as i32, (col[1] * 1e3).round() as i32, (col[2] * 1e3).round() as i32],
                        );
                        let id = *weld.entry(key).or_insert_with(|| {
                            let id = positions.len() as u32;
                            positions.push(p);
                            normals.push(n);
                            uvs.push(uv);
                            if has_vcols { cols.push(col); }
                            id
                        });
                        group_indices[gid].push(id);
                    }
                }
            }
            if positions.is_empty() {
                continue;
            }

            while bin.len() % 4 != 0 { bin.push(0); }
            let pos_off = bin.len();
            for p in &positions { for c in p { bin.extend_from_slice(&c.to_le_bytes()); } }
            let pos_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":pos_off,"byteLength":positions.len()*12,"target":34962}));
            let pos_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":pos_bv,"componentType":5126,"count":positions.len(),"type":"VEC3","min":bmin,"max":bmax}));

            let nrm_off = bin.len();
            for n in &normals { for c in n { bin.extend_from_slice(&c.to_le_bytes()); } }
            let nrm_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":nrm_off,"byteLength":normals.len()*12,"target":34962}));
            let nrm_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":nrm_bv,"componentType":5126,"count":normals.len(),"type":"VEC3"}));

            let uv_off = bin.len();
            for uv in &uvs { for c in uv { bin.extend_from_slice(&c.to_le_bytes()); } }
            let uv_bv = bviews.len();
            bviews.push(serde_json::json!({"buffer":0,"byteOffset":uv_off,"byteLength":uvs.len()*8,"target":34962}));
            let uv_acc = accessors.len();
            accessors.push(serde_json::json!({"bufferView":uv_bv,"componentType":5126,"count":uvs.len(),"type":"VEC2"}));

            let col_acc = if has_vcols {
                let off = bin.len();
                for cc in &cols { for k in 0..3 { bin.extend_from_slice(&cc[k].to_le_bytes()); } }
                let bv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":off,"byteLength":cols.len()*12,"target":34962}));
                accessors.push(serde_json::json!({"bufferView":bv,"componentType":5126,"count":cols.len(),"type":"VEC3"}));
                Some(accessors.len() - 1)
            } else { None };
            let mut prims: Vec<serde_json::Value> = Vec::new();
            for (gid, idxs) in group_indices.iter().enumerate() {
                if idxs.is_empty() { continue; }
                let ioff = bin.len();
                for &ix in idxs { bin.extend_from_slice(&ix.to_le_bytes()); }
                let ibv = bviews.len();
                bviews.push(serde_json::json!({"buffer":0,"byteOffset":ioff,"byteLength":idxs.len()*4,"target":34963}));
                let iacc = accessors.len();
                accessors.push(serde_json::json!({"bufferView":ibv,"componentType":5125,"count":idxs.len(),"type":"SCALAR"}));

                let mut prim = serde_json::json!({
                    "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                    "indices": iacc
                });
                if let Some(ca) = col_acc { prim["attributes"]["COLOR_0"] = serde_json::json!(ca); }
                if has_mats {
                    let mat = &mesh.materials[gid];
                    let key = format!("{}:{:?}:{}:{}", mat.name, mat.color, mat.metallic, mat.roughness);
                    let mslot = *mat_dedup.entry(key).or_insert_with(|| {
                        let idx = gltf_materials.len();
                        let mut gm = serde_json::json!({
                            "name": mat.name,
                            "pbrMetallicRoughness": {
                                "baseColorFactor": mat.color,
                                "metallicFactor": mat.metallic,
                                "roughnessFactor": mat.roughness
                            }
                        });
                        if mat.color[3] < 1.0 {
                            gm["alphaMode"] = serde_json::json!("BLEND");
                        }
                        gltf_materials.push(gm);
                        idx
                    });
                    prim["material"] = serde_json::json!(mslot);
                }
                prims.push(prim);
            }
            let mid = gltf_meshes.len();
            gltf_meshes.push(serde_json::json!({"name": node_name, "primitives": prims}));
            mesh_ptr_map.insert(ptr, mid);
            mid
        };

        let mut node_obj = serde_json::json!({"name": node_name, "mesh": mesh_idx});
        if trans[0].abs() > 1e-9 || trans[1].abs() > 1e-9 || trans[2].abs() > 1e-9 {
            let tv = conv(Vec3::new(trans[0], trans[1], trans[2]));
            node_obj["translation"] = serde_json::json!(tv);
        }
        gltf_nodes.push(node_obj);
    }

    if gltf_nodes.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }
    while bin.len() % 4 != 0 { bin.push(0); }

    let node_indices: Vec<usize> = (0..gltf_nodes.len()).collect();
    let mut root = serde_json::json!({
        "asset": {"version": "2.0", "generator": "forma-core 0.4"},
        "scene": 0,
        "scenes": [{"nodes": node_indices}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "accessors": accessors,
        "bufferViews": bviews,
        "buffers": [{"byteLength": bin.len()}]
    });
    if !gltf_materials.is_empty() {
        root["materials"] = serde_json::json!(gltf_materials);
    }

    let mut json_bytes = root.to_string().into_bytes();
    while json_bytes.len() % 4 != 0 { json_bytes.push(b' '); }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Export a PolyMesh to binary glTF 2.0 (.glb) with flat hard-surface normals,
/// automatic triplanar `TEXCOORD_0` UVs, and optional per-face PBR `materials`.
/// Note: `yup = false` preserves exact Z-up coordinates (matching Blender's `export_yup=False`).
pub fn write_glb(mesh: &PolyMesh, path: &Path, yup: bool) -> Result<(), String> {
    let bytes = write_glb_bytes(mesh, yup)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_obj_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(mesh.verts.len() * 32 + mesh.faces.len() * 20);
    writeln!(out, "# Exported by forma-core 0.4").map_err(|e| e.to_string())?;
    for v in &mesh.verts {
        writeln!(out, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z).map_err(|e| e.to_string())?;
    }
    for face in &mesh.faces {
        write!(out, "f").map_err(|e| e.to_string())?;
        for &vi in &face.verts {
            write!(out, " {}", vi + 1).map_err(|e| e.to_string())?;
        }
        writeln!(out).map_err(|e| e.to_string())?;
    }
    Ok(out)
}

pub fn write_obj(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_obj_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn write_stl_binary_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    let mut tris: Vec<([f32; 3], [f32; 3], [f32; 3], [f32; 3])> = Vec::new();
    for fi in 0..mesh.faces.len() {
        let n = mesh.face_normal(fi).to_f32_array();
        for [a, b, c] in mesh.triangulate_face(fi) {
            tris.push((
                n,
                mesh.verts[a].to_f32_array(),
                mesh.verts[b].to_f32_array(),
                mesh.verts[c].to_f32_array(),
            ));
        }
    }
    let mut out = Vec::with_capacity(84 + tris.len() * 50);
    let mut header = [0u8; 80];
    let msg = b"forma-core 0.4 binary STL";
    header[..msg.len()].copy_from_slice(msg);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
    for (n, a, b, c) in tris {
        for v in [n, a, b, c] {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(out)
}

pub fn write_stl_binary(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_stl_binary_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export a PolyMesh to 3MF bytes (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
pub fn write_3mf_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to 3MF".into());
    }
    let content_types = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">"#,
        r#"<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>"#,
        r#"<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>"#,
        r#"</Types>"#
    );
    let rels = concat!(
        r#"<?xml version="1.0" encoding="UTF-8"?>"#,
        r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">"#,
        r#"<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>"#,
        r#"</Relationships>"#
    );
    let mut model = String::with_capacity(mesh.verts.len() * 48 + mesh.faces.len() * 40 + 512);
    model.push_str(
        r#"<?xml version="1.0" encoding="UTF-8"?><model unit="meter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model"><mesh><vertices>"#,
    );
    for v in &mesh.verts {
        model.push_str(&format!(r#"<vertex x="{:.6}" y="{:.6}" z="{:.6}"/>"#, v.x, v.y, v.z));
    }
    model.push_str("</vertices><triangles>");
    for fi in 0..mesh.faces.len() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            model.push_str(&format!(r#"<triangle v1="{a}" v2="{b}" v3="{c}"/>"#));
        }
    }
    model.push_str(
        r#"</triangles></mesh></object></resources><build><item objectid="1"/></build></model>"#,
    );

    let files: [(&str, &[u8]); 3] = [
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", model.as_bytes()),
    ];

    let mut zip = Vec::with_capacity(model.len() + 1024);
    let mut central = Vec::with_capacity(256);
    for (name, data) in &files {
        let off = zip.len() as u32;
        let crc = zip_crc32(data);
        let len = data.len() as u32;
        let nb = name.as_bytes();
        // Local file header (stored, method=0)
        zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&len.to_le_bytes());
        zip.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(nb);
        zip.extend_from_slice(data);

        // Central directory header
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&len.to_le_bytes());
        central.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&off.to_le_bytes());
        central.extend_from_slice(nb);
    }
    let cd_off = zip.len() as u32;
    let cd_len = central.len() as u32;
    zip.extend_from_slice(&central);
    // End of central directory
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    Ok(zip)
}

/// Export a PolyMesh to 3MF (3D Manufacturing Format: pure-Rust OPC ZIP + XML, zero crates).
pub fn write_3mf(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let zip = write_3mf_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&zip).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn zip_crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Export a PolyMesh to ISO 10303-21 STEP (AP214) bytes.
pub fn write_step_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("cannot export empty mesh to STEP".into());
    }
    let mut s = String::with_capacity(mesh.verts.len() * 120 + mesh.faces.len() * 480 + 2048);
    s.push_str(
        "ISO-10303-21;\n\
         HEADER;\n\
         FILE_DESCRIPTION(('Forma Pure-Rust Manifold B-Rep'),'2;1');\n\
         FILE_NAME('forma_part.step','2026-12-03T00:00:00',('forma'),('forma-core 0.4'),'forma-core','forma','');\n\
         FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n\
         ENDSEC;\n\
         DATA;\n\
         #1=APPLICATION_CONTEXT('automotive design');\n\
         #2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n\
         #3=PRODUCT_CONTEXT('',#1,'mechanical');\n\
         #4=PRODUCT('forma_part','forma_part','',(#3));\n\
         #5=PRODUCT_DEFINITION_FORMATION('','',#4);\n\
         #6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n\
         #7=PRODUCT_DEFINITION('design','',#5,#6);\n\
         #8=PRODUCT_DEFINITION_SHAPE('','',#7);\n\
         #9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n\
         #10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n\
         #11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n\
         #12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-06),#9,'distance_accuracy_value','');\n\
         #13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('Context3D','3D Context'));\n",
    );

    let mut next_id = 20usize;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // 1. Vertices -> CARTESIAN_POINT + VERTEX_POINT
    let mut vp_ids = Vec::with_capacity(mesh.verts.len());
    let mut cp_ids = Vec::with_capacity(mesh.verts.len());
    for v in &mesh.verts {
        let cpid = alloc();
        let vpid = alloc();
        s.push_str(&format!("#{cpid}=CARTESIAN_POINT('',({:.8},{:.8},{:.8}));\n", v.x, v.y, v.z));
        s.push_str(&format!("#{vpid}=VERTEX_POINT('',#{cpid});\n"));
        cp_ids.push(cpid);
        vp_ids.push(vpid);
    }

    // 2. Deduplicated undirected edges -> LINE + EDGE_CURVE (oriented min_v -> max_v)
    let mut edge_map: std::collections::BTreeMap<(usize, usize), usize> = std::collections::BTreeMap::new();
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            if !edge_map.contains_key(&key) {
                let d = (mesh.verts[key.1] - mesh.verts[key.0]).normalized();
                let dir_id = alloc();
                let vec_id = alloc();
                let line_id = alloc();
                let ec_id = alloc();
                s.push_str(&format!("#{dir_id}=DIRECTION('',({:.8},{:.8},{:.8}));\n", d.x, d.y, d.z));
                s.push_str(&format!("#{vec_id}=VECTOR('',#{dir_id},1.0);\n"));
                s.push_str(&format!("#{line_id}=LINE('',#{},#{vec_id});\n", cp_ids[key.0]));
                s.push_str(&format!(
                    "#{ec_id}=EDGE_CURVE('',#{},#{},#{line_id},.T.);\n",
                    vp_ids[key.0], vp_ids[key.1]
                ));
                edge_map.insert(key, ec_id);
            }
        }
    }

    // 3. Faces -> PLANE + EDGE_LOOP + FACE_OUTER_BOUND + ADVANCED_FACE
    let mut face_ids = Vec::with_capacity(mesh.faces.len());
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        if n < 3 {
            continue;
        }
        let fnrm = mesh.face_normal(fi);
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let ref_dir = (mesh.verts[f.verts[1]] - mesh.verts[f.verts[0]]).normalized();
        let mut oe_ids = Vec::with_capacity(n);
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            let (key, same_sense) = if u < v { ((u, v), ".T.") } else { ((v, u), ".F.") };
            let ec_id = edge_map[&key];
            let oe_id = alloc();
            s.push_str(&format!("#{oe_id}=ORIENTED_EDGE('',*,*,#{ec_id},{same_sense});\n"));
            oe_ids.push(oe_id);
        }
        if oe_ids.len() < 3 {
            continue;
        }
        let el_id = alloc();
        let oe_list: Vec<String> = oe_ids.iter().map(|id| format!("#{id}")).collect();
        s.push_str(&format!("#{el_id}=EDGE_LOOP('',({}));\n", oe_list.join(",")));
        let fb_id = alloc();
        s.push_str(&format!("#{fb_id}=FACE_OUTER_BOUND('',#{el_id},.T.);\n"));
        let n_dir = alloc();
        let r_dir = alloc();
        let ax_id = alloc();
        let pl_id = alloc();
        let af_id = alloc();
        s.push_str(&format!("#{n_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", fnrm.x, fnrm.y, fnrm.z));
        s.push_str(&format!("#{r_dir}=DIRECTION('',({:.8},{:.8},{:.8}));\n", ref_dir.x, ref_dir.y, ref_dir.z));
        s.push_str(&format!("#{ax_id}=AXIS2_PLACEMENT_3D('',#{},#{n_dir},#{r_dir});\n", cp_ids[f.verts[0]]));
        s.push_str(&format!("#{pl_id}=PLANE('',#{ax_id});\n"));
        s.push_str(&format!("#{af_id}=ADVANCED_FACE('',(#{fb_id}),#{pl_id},.T.);\n"));
        face_ids.push(af_id);
    }

    let sh_id = alloc();
    let msb_id = alloc();
    let rep_id = alloc();
    let sdr_id = alloc();
    let f_list: Vec<String> = face_ids.iter().map(|id| format!("#{id}")).collect();
    s.push_str(&format!("#{sh_id}=CLOSED_SHELL('',({}));\n", f_list.join(",")));
    s.push_str(&format!("#{msb_id}=MANIFOLD_SOLID_BREP('forma_solid',#{sh_id});\n"));
    s.push_str(&format!("#{rep_id}=ADVANCED_BREP_SHAPE_REPRESENTATION('forma_part',(#{msb_id}),#13);\n"));
    s.push_str(&format!("#{sdr_id}=SHAPE_DEFINITION_REPRESENTATION(#8,#{rep_id});\n"));
    s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
    Ok(s.into_bytes())
}

/// Export a PolyMesh to ISO 10303-21 STEP (AP214) manifold solid B-rep (`.step` / `.stp`).
pub fn write_step(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let bytes = write_step_bytes(mesh)?;
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

/// Export by extension string (`glb`, `obj`, `stl`, `3mf`, `step`, `stp`) into memory bytes.
/// Standalone Blender Python script (`blender -b -P file.py`) that rebuilds the mesh with its
/// materials (Principled BSDF incl. alpha). Needs no Blender on the machine that generates it.
pub fn write_bpy_script_bytes(mesh: &PolyMesh) -> Result<Vec<u8>, String> {
    if mesh.faces.is_empty() {
        return Err("cannot export empty mesh to Blender script".into());
    }
    let mut s = String::from("import bpy\nverts=[");
    for v in &mesh.verts {
        s.push_str(&format!("({},{},{}),", v.x, v.y, v.z));
    }
    s.push_str("]\nfaces=[");
    for f in &mesh.faces {
        s.push('(');
        for vi in &f.verts {
            s.push_str(&format!("{vi},"));
        }
        s.push_str("),");
    }
    let has_vcols = mesh.faces.iter().any(|f| f.vcols.len() == f.verts.len());
    s.push_str("]\nvcols=[");
    if has_vcols {
        for f in &mesh.faces {
            for ci in 0..f.verts.len() {
                let c = if f.vcols.len() == f.verts.len() { f.vcols[ci] } else { [1.0; 3] };
                s.push_str(&format!("{},{},{},1,", c[0], c[1], c[2]));
            }
        }
    }
    s.push_str("]\nmat_idx=[");
    let n_mats = mesh.materials.len();
    for f in &mesh.faces {
        let id = if n_mats == 0 { 0 } else { (f.mat_id as usize).min(n_mats - 1) };
        s.push_str(&format!("{id},"));
    }
    s.push_str("]\nmats=[");
    for m in &mesh.materials {
        let name = m.name.replace('\\', "\\\\").replace('"', "\\\"");
        s.push_str(&format!(
            "(\"{name}\",({},{},{},{}),{},{}),",
            m.color[0], m.color[1], m.color[2], m.color[3], m.metallic, m.roughness
        ));
    }
    s.push_str(concat!(
        "]\n",
        "me=bpy.data.meshes.new('forma')\n",
        "me.from_pydata(verts,[],faces)\n",
        "me.update()\n",
        "ob=bpy.data.objects.new('forma',me)\n",
        "bpy.context.collection.objects.link(ob)\n",
        "for n,c,m,r in mats:\n",
        "    mt=bpy.data.materials.new(n)\n",
        "    mt.use_nodes=True\n",
        "    b=mt.node_tree.nodes.get('Principled BSDF')\n",
        "    b.inputs['Base Color'].default_value=c\n",
        "    b.inputs['Metallic'].default_value=m\n",
        "    b.inputs['Roughness'].default_value=r\n",
        "    b.inputs['Alpha'].default_value=c[3]\n",
        "    if c[3]<1.0:\n",
        "        if hasattr(mt,'surface_render_method'): mt.surface_render_method='BLENDED'\n",
        "        if hasattr(mt,'blend_method'): mt.blend_method='BLEND'\n",
        "    if vcols:\n",
        "        vn=mt.node_tree.nodes.new('ShaderNodeVertexColor')\n",
        "        vn.layer_name='Col'\n",
        "        mt.node_tree.links.new(vn.outputs['Color'],b.inputs['Base Color'])\n",
        "    me.materials.append(mt)\n",
        "if vcols:\n",
        "    ca=me.color_attributes.new('Col','FLOAT_COLOR','CORNER')\n",
        "    ca.data.foreach_set('color',vcols)\n",
        "if mats:\n",
        "    me.polygons.foreach_set('material_index',mat_idx)\n",
        "    me.update()\n",
    ));
    Ok(s.into_bytes())
}

pub fn export_mesh_bytes(mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
    match ext.trim_start_matches('.').to_lowercase().as_str() {
        "glb" => write_glb_bytes(mesh, false),
        "obj" => write_obj_bytes(mesh),
        "stl" => write_stl_binary_bytes(mesh),
        "3mf" => write_3mf_bytes(mesh),
        "step" | "stp" => write_step_bytes(mesh),
        "py" | "bpy" => write_bpy_script_bytes(mesh),
        other => Err(format!(
            "unsupported export extension '.{other}' (supported: .glb, .obj, .stl, .3mf, .step, .py = Blender script)"
        )),
    }
}

/// Export by extension (.glb, .obj, .stl, .3mf, .step, .stp).
pub fn export_mesh(mesh: &PolyMesh, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => write_glb(mesh, path, false),
        "obj" => write_obj(mesh, path),
        "stl" => write_stl_binary(mesh, path),
        "3mf" => write_3mf(mesh, path),
        "step" | "stp" => write_step(mesh, path),
        "py" | "bpy" => std::fs::write(path, write_bpy_script_bytes(mesh)?).map_err(|e| format!("write {}: {e}", path.display())),
        _ => Err(format!("unsupported export extension '.{ext}' (supported: .glb, .obj, .stl, .3mf, .step, .py = Blender script)")),
    }
}
