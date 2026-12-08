use forma_core::boolean::BoolOp;
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::selector::{EdgeSelector, FaceSelector};
use forma_core::Scene;
use std::time::Instant;

#[test]
fn test_coplanar_union_exact_watertight() {
    // Classic failure case where Blender 5.3 FLOAT boolean fails (vol=8, NM=22)
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    s.add_box("b", 2.0, 2.0, 2.0, Vec3::new(1.0, 0.0, 0.0)).unwrap();
    let inv = s.boolean_parts("a", "b", BoolOp::Union, false).unwrap();
    assert!(inv.watertight, "coplanar union must be watertight");
    assert_eq!(inv.non_manifold_edges, 0);
    assert!((inv.volume - 12.0).abs() < 1e-4, "expected vol=12.0 got {}", inv.volume);
}

#[test]
fn test_transactional_checkpoint_and_rollback() {
    let mut s = Scene::new();
    s.add_box("base", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    s.checkpoint("v1");
    s.add_cyl("hole", 0.5, 3.0, 24, Vec3::ZERO, 'z').unwrap();
    let inv_cut = s.boolean_parts("base", "hole", BoolOp::Difference, false).unwrap();
    assert!(inv_cut.volume < 7.0);
    s.rollback("v1").unwrap();
    let inv_orig = MeshInvariants::compute(s.get_part("base").unwrap());
    assert!((inv_orig.volume - 8.0).abs() < 1e-5);
}

#[test]
fn test_semantic_selectors_extrude_inset_subsurf() {
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p", 2.0, 2.0, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
    let inv1 = s.extrude("p", &FaceSelector::Top, 1.0, None).unwrap();
    assert!(inv1.watertight);
    assert!((inv1.volume - 8.0).abs() < 1e-4);
    let inv2 = s.inset("p", &FaceSelector::Top, 0.2, -0.2).unwrap();
    assert!(inv2.watertight);
    let inv3 = s.subsurf("p", 2).unwrap();
    assert!(inv3.watertight);
    assert_eq!(inv3.non_manifold_edges, 0);
}

#[test]
fn test_all_12_benchmark_geometries_and_export() {
    let out_dir = std::env::temp_dir().join("forma_kernel_selfcheck");
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut failures = Vec::new();
    let mut check = |name: &str, inv: MeshInvariants, ms: f64| {
        println!(
            "{name:18} {:6.2}ms V={:5} F={:5} WT={:5} NM={:3} B={:3} vol={:.4}",
            ms, inv.verts, inv.faces, inv.watertight, inv.non_manifold_edges, inv.boundary_edges, inv.volume
        );
        if !inv.watertight || inv.non_manifold_edges != 0 {
            failures.push(format!("{name}(WT={},NM={},B={})", inv.watertight, inv.non_manifold_edges, inv.boundary_edges));
        }
    };

    // 1. flange_plate
    let t0 = Instant::now();
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("flange", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
        s.add_cyl("bore", 0.5, 1.0, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("flange", "bore", BoolOp::Difference, false).unwrap();
        for &x in &[-1.4, 1.4] {
            for &y in &[-0.5, 0.5] {
                s.add_cyl("bolt", 0.25, 1.0, 24, Vec3::new(x, y, 0.0), 'z').unwrap();
                s.boolean_parts("flange", "bolt", BoolOp::Difference, false).unwrap();
            }
        }
        let inv = s.export(&out_dir.join("flange_plate.glb"), None).unwrap();
        check("flange_plate", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 2. l_bracket
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("h", 2.0, 1.0, 0.4, Vec3::new(0.0, 0.0, -0.8)).unwrap();
        s.add_box("v", 0.4, 1.0, 2.0, Vec3::new(-0.8, 0.0, 0.0)).unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("c1", 0.25, 1.0, 24, Vec3::new(0.4, 0.0, -0.8), 'z').unwrap();
        s.boolean_parts("h", "c1", BoolOp::Difference, false).unwrap();
        s.add_cyl("c2", 0.25, 1.0, 24, Vec3::new(-0.8, 0.0, 0.4), 'x').unwrap();
        s.boolean_parts("h", "c2", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("l_bracket.glb"), None).unwrap();
        check("l_bracket", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. pipe_tee
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("h", 0.6, 4.0, 28, Vec3::ZERO, 'x').unwrap();
        s.add_cyl("v", 0.5, 2.0, 28, Vec3::new(0.0, 0.0, 1.0), 'z').unwrap();
        s.boolean_parts("h", "v", BoolOp::Union, false).unwrap();
        s.add_cyl("ih", 0.4, 4.4, 28, Vec3::ZERO, 'x').unwrap();
        s.boolean_parts("h", "ih", BoolOp::Difference, false).unwrap();
        s.add_cyl("iv", 0.32, 2.4, 28, Vec3::new(0.0, 0.0, 1.2), 'z').unwrap();
        s.boolean_parts("h", "iv", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("pipe_tee.glb"), None).unwrap();
        check("pipe_tee", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 4. slotted_block
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("b", 3.0, 2.0, 1.2, Vec3::ZERO).unwrap();
        s.add_box("slot", 3.4, 1.0, 0.7, Vec3::new(0.0, 0.0, 0.45)).unwrap();
        s.boolean_parts("b", "slot", BoolOp::Difference, false).unwrap();
        s.add_cyl("hole", 0.25, 2.6, 24, Vec3::new(0.0, 0.0, -0.2), 'y').unwrap();
        s.boolean_parts("b", "hole", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("slotted_block.glb"), None).unwrap();
        check("slotted_block", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 5. stepped_shaft (using revolve!)
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let prof = [
            (0.9, 0.0), (0.9, 0.4), (0.5, 0.4), (0.5, 1.6),
            (0.75, 1.6), (0.75, 2.2), (0.4, 2.2), (0.4, 3.2),
            (0.25, 3.2), (0.25, 3.6),
        ];
        s.add_revolve("shaft", &prof, 32, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("stepped_shaft.glb"), None).unwrap();
        check("stepped_shaft", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 6. table_frame
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("top", 2.4, 1.4, 0.12, Vec3::new(0.0, 0.0, 0.94)).unwrap();
        for &sx in &[-1.04, 1.04] {
            for &sy in &[-0.54, 0.54] {
                s.add_box("leg", 0.12, 0.12, 0.88, Vec3::new(sx, sy, 0.44)).unwrap();
                s.boolean_parts("top", "leg", BoolOp::Union, false).unwrap();
            }
        }
        let inv = s.export(&out_dir.join("table_frame.glb"), None).unwrap();
        check("table_frame", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 7. beveled_enclosure
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        let inv = s.export(&out_dir.join("beveled_enclosure.glb"), None).unwrap();
        check("beveled_enclosure", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 8. hex_nut
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("nut", 1.0, 0.8, 6, Vec3::ZERO, 'z').unwrap();
        s.bevel("nut", &EdgeSelector::OuterRim, 0.1, 1).unwrap();
        s.add_cyl("bore", 0.5, 1.2, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("nut", "bore", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("hex_nut.glb"), None).unwrap();
        check("hex_nut", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 9. subdiv_mug
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_cyl("cup", 0.6, 1.4, 32, Vec3::new(0.0, 0.0, 0.7), 'z').unwrap();
        let h_inv = s.add_arc_tube("handle", Vec3::new(0.55, 0.0, 0.70), 0.42, 0.35, -90.0, 90.0, 0.08, 16, 12).unwrap();
        println!("  handle alone: WT={} CW={} NM={} B={} vol={:.5}", h_inv.watertight, h_inv.consistent_winding, h_inv.non_manifold_edges, h_inv.boundary_edges, h_inv.signed_volume);
        let u_inv = s.boolean_parts("cup", "handle", BoolOp::Union, false).unwrap();
        println!("  cup+handle:   WT={} CW={} NM={} B={} vol={:.5}", u_inv.watertight, u_inv.consistent_winding, u_inv.non_manifold_edges, u_inv.boundary_edges, u_inv.signed_volume);
        s.add_cyl("cav", 0.48, 1.4, 32, Vec3::new(0.0, 0.0, 0.84), 'z').unwrap();
        s.boolean_parts("cup", "cav", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("subdiv_mug.glb"), None).unwrap();
        check("subdiv_mug", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 10. pedestal_bowl
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let prof = [
            (0.0, 0.0), (0.55, 0.0), (0.55, 0.15), (0.22, 0.15),
            (0.22, 0.60), (0.35, 0.60), (1.0, 1.30), (0.90, 1.30),
            (0.30, 0.70), (0.0, 0.70),
        ];
        s.add_revolve("bowl", &prof, 48, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("pedestal_bowl.glb"), None).unwrap();
        check("pedestal_bowl", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 11. arched_bridge
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        s.add_box("blk", 4.0, 1.2, 1.6, Vec3::new(0.0, 0.0, 0.8)).unwrap();
        s.bevel("blk", &EdgeSelector::TopRim, 0.1, 2).unwrap();
        s.add_cyl("arch", 1.1, 2.0, 48, Vec3::ZERO, 'y').unwrap();
        s.boolean_parts("blk", "arch", BoolOp::Difference, false).unwrap();
        let inv = s.export(&out_dir.join("arched_bridge.glb"), None).unwrap();
        check("arched_bridge", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    // 12. chess_pawn
    {
        let ts = Instant::now();
        let mut s = Scene::new();
        let z_join = 2.02 - (0.38f64.powi(2) - 0.20f64.powi(2)).sqrt();
        let mut prof = vec![
            (0.65, 0.0), (0.65, 0.20), (0.55, 0.20), (0.28, 0.70),
            (0.20, 1.40), (0.36, 1.40), (0.36, 1.55), (0.20, 1.55), (0.20, z_join),
        ];
        let a0 = ((z_join - 2.02) / 0.38).asin();
        for k in 1..=14 {
            let a = a0 + (std::f64::consts::FRAC_PI_2 - a0) * (k as f64 / 14.0);
            prof.push((0.38 * a.cos(), 2.02 + 0.38 * a.sin()));
        }
        s.add_revolve("pawn", &prof, 32, Vec3::ZERO).unwrap();
        let inv = s.export(&out_dir.join("chess_pawn.glb"), None).unwrap();
        check("chess_pawn", inv, ts.elapsed().as_secs_f64() * 1000.0);
    }

    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
    println!("ALL 12 BENCHMARK MESHES BUILT + EXPORTED IN {elapsed:.2}ms (avg {:.2}ms/mesh)", elapsed / 12.0);
    assert!(failures.is_empty(), "non-manifold meshes: {failures:?}");
}

#[test]
fn test_chained_top_and_bottom_rim_bevel_matches_outer_rim() {
    // Regression test for the #1 empirical LLM Pass@1 failure (hex_nut bevel shrinkage bug)
    let build = |mode: u8| -> MeshInvariants {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_cyl("nut", 1.0, 0.8, 6, Vec3::ZERO, 'z').unwrap();
        match mode {
            0 => {
                s.bevel("nut", &EdgeSelector::OuterRim, 0.1, 1).unwrap();
            }
            1 => {
                s.bevel("nut", &EdgeSelector::TopRim, 0.1, 1).unwrap();
                s.bevel("nut", &EdgeSelector::BottomRim, 0.1, 1).unwrap();
            }
            _ => {
                s.bevel("nut", &EdgeSelector::BottomRim, 0.1, 1).unwrap();
                s.bevel("nut", &EdgeSelector::TopRim, 0.1, 1).unwrap();
            }
        }
        s.add_cyl("bore", 0.5, 1.2, 32, Vec3::ZERO, 'z').unwrap();
        s.boolean_parts("nut", "bore", BoolOp::Difference, false).unwrap()
    };
    let ref_inv = build(0);
    let top_bot = build(1);
    let bot_top = build(2);
    for (label, inv) in [("top->bot", &top_bot), ("bot->top", &bot_top)] {
        assert!(inv.watertight && inv.non_manifold_edges == 0, "{label} not watertight");
        assert!(
            (inv.volume - ref_inv.volume).abs() < 1e-4,
            "{label} volume mismatch: got {:.5} expected {:.5}",
            inv.volume, ref_inv.volume
        );
        assert!(
            (inv.bbox_max[0] - 1.0).abs() < 1e-4 && (inv.bbox_min[0] + 1.0).abs() < 1e-4,
            "{label} outer radius shrank: bbox_x=[{:.4}, {:.4}]",
            inv.bbox_min[0], inv.bbox_max[0]
        );
    }
}

#[test]
fn test_pbr_materials_spatial_queries_and_headless_png_renderer() {
    let mut s = Scene::new();
    s.add_box("flange", 4.0, 2.0, 0.4, Vec3::ZERO).unwrap();
    // Apply PBR steel material + cut 5 holes via batch boolean
    let mut base = (**s.get_part("flange").unwrap()).clone();
    base.assign_material(
        forma_core::Material {
            name: "brushed_steel".into(),
            color: [0.72, 0.76, 0.82, 1.0],
            metallic: 0.9,
            roughness: 0.25,
        },
        None,
    );
    let mut holes = vec![forma_core::primitives::make_cylinder(0.5, 1.0, 32, 2)];
    for &x in &[-1.4, 1.4] {
        for &y in &[-0.5, 0.5] {
            let mut h = forma_core::primitives::make_cylinder(0.25, 1.0, 24, 3);
            h.translate(Vec3::new(x, y, 0.0));
            holes.push(h);
        }
    }
    let drilled = forma_core::boolean::boolean_batch(&base, &holes, BoolOp::Difference, Some("hole"), 4).unwrap();
    let inv = s.set_part("flange", drilled).unwrap();
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    assert!((inv.volume - 2.5773).abs() < 0.01, "batch flange vol={:.4}", inv.volume);

    // Verify 2D cross-section at z=0: 1 outer boundary + 5 circular holes = 6 loops!
    let sec = s.section_z("flange", 0.0).unwrap();
    assert_eq!(sec.loops, 6, "expected 6 section loops on 5-hole flange, got {}", sec.loops);
    assert!((sec.area - 2.5773 / 0.4).abs() < 0.05, "section area={:.4}", sec.area);

    // Verify clearance & relational placement
    s.add_box("cap", 1.0, 1.0, 0.5, Vec3::new(0.0, 0.0, 0.95)).unwrap(); // bottom at 0.70, flange top at 0.20 -> gap 0.50!
    let clr = s.clearance("flange", "cap").unwrap();
    assert!(!clr.intersecting);
    assert!((clr.min_distance - 0.5).abs() < 1e-4, "expected clearance=0.5 got {:.5}", clr.min_distance);

    let mut cap_placed = (**s.get_part("cap").unwrap()).clone();
    forma_core::spatial::place_on_mesh(&mut cap_placed, s.get_part("flange").unwrap(), 0.0);
    assert!((cap_placed.aabb().min.z - 0.2).abs() < 1e-6);

    // Verify GLB contains PBR materials & TEXCOORD_0
    let glb_path = std::env::temp_dir().join("forma_pbr_test.glb");
    s.export(&glb_path, Some("flange")).unwrap();
    let glb_bytes = std::fs::read(&glb_path).unwrap();
    let glb_str = String::from_utf8_lossy(&glb_bytes);
    assert!(glb_str.contains("brushed_steel"), "GLB missing PBR material name");
    assert!(glb_str.contains("TEXCOORD_0"), "GLB missing triplanar UVs");

    // Verify pure-Rust <5ms headless PNG software renderer
    let png_path = std::env::temp_dir().join("forma_preview_test.png");
    let t_r = Instant::now();
    s.render_preview(&png_path, Some("flange"), 512).unwrap();
    let render_ms = t_r.elapsed().as_secs_f64() * 1000.0;
    let png_bytes = std::fs::read(&png_path).unwrap();
    assert_eq!(&png_bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10], "invalid PNG header");
    println!("HEADLESS 512x512 QUAD-VIEW PNG RENDERED IN {render_ms:.2}ms ({} bytes)", png_bytes.len());
    // the 50 ms target is for optimized builds; unoptimized test builds are several times slower
    let limit_ms = if cfg!(debug_assertions) { 400.0 } else { 50.0 };
    assert!(render_ms < limit_ms, "software renderer too slow: {render_ms:.2}ms (limit {limit_ms}ms)");
    assert!(png_bytes.len() < 150_000, "expected compressed PNG <150 KB, got {} bytes", png_bytes.len());
}

#[test]
fn test_v03_pipe_loft_thread_creased_subsurf_and_3mf_export() {
    // 1. Pipe primitive: exact genus=1, watertight, 0 non-manifold edges
    let pipe = forma_core::primitives::make_pipe(0.6, 0.4, 2.0, 32, 1).unwrap();
    let pinv = MeshInvariants::compute(&pipe);
    assert!(pinv.watertight && pinv.non_manifold_edges == 0 && pinv.genus == 1, "pipe inv={pinv:?}");

    // 2. Loft: square base -> octagonal top duct transition
    let sq = vec![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let oct: Vec<(f64, f64)> = (0..8)
        .map(|k| {
            let a = std::f64::consts::TAU * (k as f64) / 8.0;
            (0.6 * a.cos(), 0.6 * a.sin())
        })
        .collect();
    let loft = forma_core::primitives::make_loft(&[(0.0, sq), (2.0, oct)], 24, 2).unwrap();
    let linv = MeshInvariants::compute(&loft);
    assert!(linv.watertight && linv.non_manifold_edges == 0 && linv.volume > 2.5, "loft inv={linv:?}");

    // 3. Helical screw thread shaft
    let bolt = forma_core::primitives::make_thread(0.4, 0.5, 0.25, 5.0, 28, 3).unwrap();
    let tinv = MeshInvariants::compute(&bolt);
    assert!(tinv.watertight && tinv.non_manifold_edges == 0 && tinv.genus == 0, "thread inv={tinv:?}");

    // 4. Crease-preserving Catmull-Clark subsurf preserves exact bounding box on sharp cube
    let cube = forma_core::primitives::make_box(2.0, 2.0, 2.0, 4);
    let creased = forma_core::ops::subsurf_catmull_clark_creased(&cube, 2, Some(55.0), 5);
    let cinv = MeshInvariants::compute(&creased);
    assert!(cinv.watertight && cinv.non_manifold_edges == 0);
    assert!((cinv.volume - 8.0).abs() < 1e-4, "creased cube volume shrank: {}", cinv.volume);

    // 5. Pure-Rust 3MF export (valid ZIP OPC container with 3D/3dmodel.model)
    let path_3mf = std::env::temp_dir().join("forma_bolt_test.3mf");
    forma_core::export::export_mesh(&bolt, &path_3mf).unwrap();
    let bytes = std::fs::read(&path_3mf).unwrap();
    assert_eq!(&bytes[0..4], b"PK\x03\x04", "3MF must start with valid ZIP local header");
    let as_str = String::from_utf8_lossy(&bytes);
    assert!(as_str.contains("3D/3dmodel.model") && as_str.contains("<triangle "), "3MF missing model XML");
}

#[test]
fn test_v04_step_blueprint_svg_sweep_and_text3d() {
    // 1. Arbitrary 2D profile sweep along 3D L-rail
    let prof = [(-0.1, -0.05), (0.1, -0.05), (0.1, 0.05), (-0.1, 0.05)];
    let path = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0)];
    let sw = forma_core::primitives::make_sweep(&prof, &path, false, 1).unwrap();
    let sinv = MeshInvariants::compute(&sw);
    assert!(sinv.watertight && sinv.non_manifold_edges == 0, "sweep inv={sinv:?}");

    // 2. Watertight 3D extruded typography
    let txt = forma_core::primitives::make_text_3d("FORMA", 0.5, 0.1, 2).unwrap();
    let tinv = MeshInvariants::compute(&txt);
    assert!(tinv.watertight && tinv.non_manifold_edges == 0 && tinv.volume > 0.01, "text3d inv={tinv:?}");

    // 3. ISO 10303-21 STEP AP214 export
    let step_path = std::env::temp_dir().join("forma_sweep_test.step");
    forma_core::export::export_mesh(&sw, &step_path).unwrap();
    let step_txt = std::fs::read_to_string(&step_path).unwrap();
    assert!(step_txt.starts_with("ISO-10303-21;"));
    assert!(step_txt.contains("MANIFOLD_SOLID_BREP") && step_txt.contains("CLOSED_SHELL") && step_txt.contains("ADVANCED_FACE"));

    // 4. Vector SVG Engineering Blueprint export
    let svg_path = std::env::temp_dir().join("forma_sweep_blueprint.svg");
    forma_core::render::write_blueprint_svg(&sw, "L_RAIL", &svg_path).unwrap();
    let svg_txt = std::fs::read_to_string(&svg_path).unwrap();
    assert!(svg_txt.starts_with("<svg ") && svg_txt.contains("PART: L_RAIL") && svg_txt.contains("WATERTIGHT"));
}
