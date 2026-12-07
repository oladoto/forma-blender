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
