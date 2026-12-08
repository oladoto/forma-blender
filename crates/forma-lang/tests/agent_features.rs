use forma_core::Scene;
use forma_lang::{eval_script, Dialect};

fn run(strict: bool, code: &str) -> (Scene, String) {
    let mut s = Scene::new();
    s.strict_manifold = strict;
    let obs = eval_script(&mut s, Dialect::Pipe, code).expect("script should evaluate");
    (s, obs.text)
}

#[test]
fn rot_pivot_center_keeps_part_in_place() {
    let (s, _) = run(false, "a = box(1,1,1,at=(5,0,0)) | rot(0,0,45)\nb = box(1,1,1,at=(5,0,0)) | rot(0,0,45, pivot=center)\nb");
    let c = s.get_part("b").unwrap().aabb().center();
    assert!((c.x - 5.0).abs() < 1e-9 && c.y.abs() < 1e-9, "centre moved to {c:?}");
    let o = s.get_part("a").unwrap().aabb().center();
    assert!(o.x < 4.0, "default pivot must stay the world origin (back-compat), got {o:?}");
}

#[test]
fn scale_pivot_base_keeps_floor() {
    let (s, _) = run(false, "a = box(2,2,2,z0=1) | scale(1,1,2, pivot=base)\na");
    assert!((s.get_part("a").unwrap().aabb().min.z - 1.0).abs() < 1e-9);
}

#[test]
fn small_models_report_real_volume() {
    let (_, text) = run(false, "a = box(0.04,0.04,0.04)\na");
    assert!(text.contains("vol=6.400e-5"), "{text}");
}

#[test]
fn strict_mode_accepts_empty_boolean_result() {
    let (s, text) = run(true, "a = box(0.2,0.2,0.2)\nc = a | cut(box(0.2,0.2,0.2))\nc");
    assert!(s.get_part("c").unwrap().faces.is_empty());
    assert!(text.contains("WT=EMPTY"), "{text}");
}

#[test]
fn alpha_reaches_glb_and_blender_script() {
    let (s, _) = run(false, "g = box(1,1,1) | mat(\"glass\", color=(0.1,0.2,0.3), alpha=0.3)\ng");
    let m = s.get_part("g").unwrap();
    let glb = forma_core::export::export_mesh_bytes(&m, "glb").unwrap();
    assert!(String::from_utf8_lossy(&glb).contains("\"alphaMode\":\"BLEND\""));
    let py = String::from_utf8(forma_core::export::export_mesh_bytes(&m, "py").unwrap()).unwrap();
    assert!(py.starts_with("import bpy") && py.contains("\"glass\",(0.1,") && py.contains("'Alpha'"));
}

#[test]
fn joined_parts_keep_their_own_materials() {
    let (s, _) = run(false, "a = box(1,1,1) | mat(\"red\", color=(1,0,0))\nb = box(1,1,1,at=(0.5,0,0)) | mat(\"blue\", color=(0,0,1))\nc = a | add(b)\nc");
    let names: Vec<_> = s.get_part("c").unwrap().materials.iter().map(|m| m.name.clone()).collect();
    assert!(names.contains(&"red".to_string()) && names.contains(&"blue".to_string()), "{names:?}");
}

#[test]
fn every_recipe_builds_watertight_in_strict_mode() {
    let idx = forma_lang::spec_topic("recipes").unwrap();
    for (name, _, script) in forma_lang::recipes::RECIPES {
        assert!(idx.contains(name), "index missing {name}");
        assert_eq!(forma_lang::spec_topic(&format!("recipe:{name}")).unwrap(), *script);
        let (_, text) = std::panic::catch_unwind(|| run(true, script)).unwrap_or_else(|_| panic!("recipe {name} failed"));
        assert!(!text.contains("WT=BAD"), "{name}: {text}");
    }
    assert!(forma_lang::spec_topic("recipe:nope").is_err());
}

#[test]
fn critique_flags_loose_and_floating_parts() {
    let (_, t) = run(false, "a = box(1,1,1) | add(box(1,1,1,at=(5,0,0)))\ncritique(a)\na");
    assert!(t.contains("LOOSE: 2"), "{t}");
    let (_, t) = run(false, "a = box(1,1,1,z0=3)\ncritique(a)\na");
    assert!(t.contains("FLOATING"), "{t}");
    let (_, t) = run(false, "a = box(1,1,1,z0=0)\ncritique(a)\na");
    assert!(t.contains("critique: OK"), "{t}");
}

#[test]
fn relax_rounds_corners_and_stays_watertight() {
    let (s0, _) = run(false, "a = box(1,1,1) | remesh(voxel_size=0.1)\na");
    let (s1, t) = run(false, "a = box(1,1,1) | remesh(voxel_size=0.1) | relax(iters=40, factor=0.5)\na");
    assert!(t.contains("WT=ok"), "{t}");
    let (a0, a1) = (s0.get_part("a").unwrap(), s1.get_part("a").unwrap());
    let (v0, v1) = (a0.signed_volume(), a1.signed_volume());
    assert!((v1 - v0).abs() < 0.05 * v0, "volume {v0} -> {v1}");
    let far = |m: &forma_core::mesh::PolyMesh| m.verts.iter().map(|p| p.x.abs() + p.y.abs() + p.z.abs()).fold(0.0, f64::max);
    assert!(far(a1) < far(a0) - 0.02, "corner not pulled in: {} vs {}", far(a0), far(a1));
}

#[test]
fn collider_box_and_decimated_proxy() {
    let (s, t) = run(false, "a = sphere(1, segs=32) | move(2,0,3)\nb = a | collider(\"box\")\nc = a | collider(faces=48)\nc");
    assert!(t.contains("WT=ok"), "{t}");
    let (a, b, c) = (s.get_part("a").unwrap(), s.get_part("b").unwrap(), s.get_part("c").unwrap());
    assert_eq!(b.faces.len(), 6);
    assert!((b.aabb().center().z - a.aabb().center().z).abs() < 1e-9);
    assert!(c.faces.len() <= 60 && c.faces.len() < a.faces.len(), "{} -> {}", a.faces.len(), c.faces.len());
}

// Regression: a tube nearly tangent to a surface (3 surfaces meeting within ~3e-3) left
// micro-edges that the 2e-5 perturbation retries could not resolve (WT=BAD NM=10).
#[test]
fn union_with_near_tangent_tube_stays_watertight() {
    let (_, t) = run(false, "head = cyl(0.82, 1.3, segs=48, z0=3.9) | bevel(outer_rim, 0.28, segs=4)\n\
        smile = arc_tube(center=(0, -0.8, 4.65), rx=0.34, rz=0.24, start=180, end=360, r=0.045) | mat(\"x\", color=(0.5,0.5,0.5))\n\
        cap = sphere(0.9) | scale(1, 1.05, 0.85) | move(0, 0.04, 5.15) | intersect(box(2.4, 2.4, 1.23, at=(0, 0, 5.13))) | add(box(1.6, 0.6, 1.13, at=(0, 0.61, 4.71)) | bevel(vertical, 0.2, segs=3))\n\
        u = head | add(smile) | add(cap)\nu");
    assert!(t.contains("WT=ok"), "{t}");
}

// Regression: the retry loop accepted a result with no bad edges but flipped winding (WT=BAD).
#[test]
fn union_chain_with_coplanar_print_keeps_consistent_winding() {
    let (_, t) = run(false, r#"head = cyl(0.82, 1.3, segs=48, z0=3.9)
  | bevel(outer_rim, 0.34, segs=5)
  | mat("skin", color=(0.91, 0.85, 0.79), metallic=0.0, roughness=0.6)
neck = cyl(0.3, 0.3, segs=20, z0=3.8)
  | mat("skin", color=(0.91, 0.85, 0.79), metallic=0.0, roughness=0.6)
tee = box(1.9, 0.95, 2.0, z0=2.0)
  | bevel(vertical, 0.05, segs=2)
  | mat("tee_blue", color=(0.05, 0.5, 0.75), metallic=0.0, roughness=0.8)
bike = torus(0.12, 0.025) | rot(90, 0, 0) | move(-0.2, -0.46, 2.95)
  | add(torus(0.12, 0.025) | rot(90, 0, 0) | move(0.22, -0.46, 2.95))
  | add(box(0.5, 0.04, 0.05, at=(0.0, -0.46, 3.08)))
  | add(box(0.05, 0.04, 0.3, at=(0.22, -0.46, 3.12)))
  | mat("print_black", color=(0.03, 0.04, 0.06), metallic=0.0, roughness=0.6)
jacket = box(2.1, 1.05, 2.0, z0=2.0)
  | bevel(vertical, 0.05, segs=2)
  | cut(box(0.75, 0.5, 2.2, at=(0, -0.6, 3.0)))
  | mat("jacket_black", color=(0.04, 0.04, 0.05), metallic=0.0, roughness=0.85)
u = head | add(neck) | add(tee) | add(bike) | add(jacket)
u"#);
    assert!(t.contains("WT=ok"), "{t}");
}

#[test]
fn subsurf_stops_at_face_budget() {
    // sphere(segs high) -> many faces; 4 levels would be far beyond the budget
    let (s, t) = run(false, "a = box(1,1,1) | remesh(voxel_size=0.04) | subsurf(levels=4)\na");
    assert!(s.get_part("a").unwrap().faces.len() <= forma_core::ops::SUBSURF_MAX_FACES * 4, "{t}");
    assert!(t.contains("subsurf: ran"), "{t}");
}

#[test]
fn decimate_keeps_face_lineage() {
    let (s, t) = run(false, "a = sphere(1, segs=32)\nb = a | decimate(faces=200)\nb");
    assert!(t.contains("WT=ok"), "{t}");
    let src: std::collections::HashSet<_> = s.get_part("a").unwrap().faces.iter().map(|f| f.lineage).collect();
    let out = s.get_part("b").unwrap();
    assert!(out.faces.iter().all(|f| src.contains(&f.lineage)), "decimate invented lineage ids");
}

#[test]
fn gradient_bands_colors_along_axis_with_variants() {
    let (s, t) = run(false, "a = box(1,1,2) | remesh(voxel_size=0.1) | gradient((1,0,0), (0,0,1), steps=8, variants=3)\na");
    assert!(t.contains("WT=ok"), "{t}");
    let m = s.get_part("a").unwrap();
    let low = m.faces.iter().min_by(|a, b| cz(&m,a).partial_cmp(&cz(&m,b)).unwrap()).unwrap();
    let high = m.faces.iter().max_by(|a, b| cz(&m,a).partial_cmp(&cz(&m,b)).unwrap()).unwrap();
    assert!(m.materials[low.mat_id as usize].color[0] > 0.8, "bottom should be red");
    assert!(m.materials[high.mat_id as usize].color[2] > 0.8, "top should be blue");
    assert!(m.materials.len() > 8, "variants should add shades");
}

fn cz(m: &forma_core::PolyMesh, f: &forma_core::mesh::Face) -> f64 {
    f.verts.iter().map(|&i| m.verts[i].z).sum::<f64>() / f.verts.len() as f64
}

#[test]
fn smooth_gradient_writes_vertex_colors_to_glb_and_blender_script() {
    let (s, t) = run(false, "a = box(1,1,2) | remesh(voxel_size=0.1) | gradient((1,0,0), (0,0,1))\na");
    assert!(t.contains("WT=ok"), "{t}");
    let m = s.get_part("a").unwrap();
    assert_eq!(m.materials.len(), 1, "smooth mode should use one material");
    let (lo, hi) = (m.faces.iter().flat_map(|f| f.verts.iter().zip(&f.vcols)).min_by(|a, b| m.verts[*a.0].z.partial_cmp(&m.verts[*b.0].z).unwrap()).unwrap(),
                    m.faces.iter().flat_map(|f| f.verts.iter().zip(&f.vcols)).max_by(|a, b| m.verts[*a.0].z.partial_cmp(&m.verts[*b.0].z).unwrap()).unwrap());
    assert!(lo.1[0] > 0.99 && hi.1[2] > 0.99, "ramp ends: {:?} {:?}", lo.1, hi.1);
    let glb = forma_core::export::export_mesh_bytes(m, "glb").unwrap();
    assert!(String::from_utf8_lossy(&glb).contains("COLOR_0"));
    let py = String::from_utf8(forma_core::export::export_mesh_bytes(m, "py").unwrap()).unwrap();
    assert!(py.contains("vcols=[") && !py.contains("vcols=[]"), "no vcols in script");
    assert!(py.contains("ShaderNodeVertexColor"));
}

#[test]
fn boolean_drops_gradient_colors_with_a_note() {
    let (_, t) = run(false, "a = sphere(0.8) | gradient((1,0,0),(0,0,1))\nb = box(1,1,1) | move(0.5,0,0)\nj = a | add(b)\nj");
    assert!(t.contains("gradient vertex colors are dropped"), "{t}");
    let (_, t) = run(false, "a = sphere(0.8) | add(box(1,1,1) | move(0.5,0,0)) | gradient((1,0,0),(0,0,1))\na");
    assert!(!t.contains("dropped"), "{t}");
}

#[test]
fn scene_glb_welds_shared_vertices() {
    let (s, _) = run(false, "a = sphere(1.0) | smooth(35)\na");
    let m = std::sync::Arc::new(s.get_part("a").unwrap().clone());
    let glb = forma_core::export::write_scene_glb_bytes(&[("a", &m, [0.0; 3])], false).unwrap();
    let jl = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let j: serde_json::Value = serde_json::from_slice(&glb[20..20 + jl]).unwrap();
    let verts = j["accessors"][0]["count"].as_u64().unwrap() as usize;
    assert!(verts < m.faces.len() * 2, "scene export not welded: {verts} verts for {} faces", m.faces.len());
}

#[test]
fn union_with_torus_grazing_curved_body_stays_watertight() {
    // torus tube grazing a flared revolve profile: the fixed retry nudges all landed in the failing band
    let src = r#"body = revolve([(0.0000,0.0000),(0.0633,-0.0006),(0.1537,-0.0019),(0.2594,-0.0031),(0.3685,-0.0037),(0.4693,-0.0029),(0.5500,0.0000),(0.6090,0.0031),(0.6556,0.0056),(0.6938,0.0094),(0.7278,0.0167),(0.7618,0.0295),(0.8000,0.0500),(0.8428,0.0784),(0.8870,0.1130),(0.9313,0.1531),(0.9741,0.1981),(1.0141,0.2473),(1.0500,0.3000),(1.0823,0.3580),(1.1122,0.4222),(1.1394,0.4906),(1.1633,0.5611),(1.1837,0.6316),(1.2000,0.7000),(1.2125,0.7667),(1.2215,0.8333),(1.2269,0.9000),(1.2285,0.9667),(1.2263,1.0333),(1.2200,1.1000),(1.2096,1.1678),(1.1952,1.2370),(1.1769,1.3063),(1.1548,1.3741),(1.1291,1.4391),(1.1000,1.5000),(1.0659,1.5575),(1.0263,1.6130),(0.9831,1.6656),(0.9381,1.7148),(0.8932,1.7598),(0.8500,1.8000),(0.8066,1.8348),(0.7611,1.8648),(0.7156,1.8906),(0.6722,1.9130),(0.6330,1.9325),(0.6000,1.9500),(0.5735,1.9647),(0.5519,1.9759),(0.5344,1.9844),(0.5204,1.9907),(0.5091,1.9957),(0.5000,2.0000)], segs=96)
foot = torus(0.78, 0.09) | move(0, 0, 0.09)
t = body | add(foot)
t"#;
    let (_, t) = run(false, src);
    assert!(t.contains("WT=ok"), "{t}");
}
