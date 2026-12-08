//! forma: Unix-composable headless 3D modeling CLI for LLM agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--strict] [--json] [--out FILE] [SCRIPT_FILE | -]
//!   forma spec [--dialect pipe|compact]
//!   forma version

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE, SPEC_PIPE_GBNF};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{self, Command};

fn print_help() {
    println!(
        "forma 0.4.0 — ultra-fast, headless, watertight, LLM-native 3D modeling engine\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--strict] [--json] [--out path.(glb|obj|stl|3mf|step|blend)] [--render preview.png] [--draw blueprint.svg] [file|-]\n\
           forma render [--size 512] --out preview.png [file|-]\n\
           forma draw --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--gbnf]\n\
           forma --help\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         emits compact spatial/topological diagnostics to stdout, and exports deterministically."
    );
}

fn export_with_blend_bridge(scene: &Scene, out: &PathBuf) -> Result<(), String> {
    let blender = std::env::var("BLENDER_BIN").unwrap_or_else(|_| "blender".into());
    export_with_blender(scene, out, &blender)
}

fn export_with_blender(scene: &Scene, out: &PathBuf, blender: &str) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_lowercase())
        .unwrap_or_default();
    if ext == "blend" {
        // Build the .blend by running the generated bpy script inside Blender (keeps Z-up, shared
        // vertices and alpha exactly; the old glTF import detour rotated models 90 degrees).
        let script = out.with_extension("blend.py");
        scene.export(&script, None).map_err(|e| e.to_string())?;
        let save = format!("import bpy; bpy.ops.wm.save_as_mainfile(filepath={:?})", out.to_string_lossy());
        let run = Command::new(blender)
            .args([
                "--background", "--factory-startup", "--python-exit-code", "1",
                "--python-expr", "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True)",
                "--python", &script.to_string_lossy(),
                "--python-expr", &save,
            ])
            .output();
        match run {
            Err(e) => Err(format!(
                "blender not found ({blender}: {e}); wrote {} instead: run `blender -b -P` on it to get the .blend",
                script.display()
            )),
            Ok(o) if !o.status.success() || !out.exists() => Err(format!(
                "blender .blend bridge failed (script kept at {}): {}",
                script.display(),
                String::from_utf8_lossy(&o.stderr)
            )),
            Ok(_) => {
                let _ = std::fs::remove_file(&script);
                Ok(())
            }
        }
    } else {
        scene.export(out, None).map(|_| ()).map_err(|e| e.to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma 0.4.0");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                if (args[i] == "--dialect" || args[i] == "-d") && i + 1 < args.len() {
                    dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    });
                    i += 2;
                } else if (args[i] == "--topic" || args[i] == "-t") && i + 1 < args.len() {
                    topic = Some(args[i + 1].clone());
                    i += 2;
                } else if args[i] == "--gbnf" {
                    gbnf = true;
                    i += 1;
                } else if !args[i].starts_with('-') && topic.is_none() {
                    topic = Some(args[i].clone());
                    i += 1;
                } else {
                    i += 1;
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut strict = false;
    let mut as_json = false;
    let mut export_scene = false;
    let mut out_path: Option<PathBuf> = None;
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse().unwrap_or(512);
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg => {
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            if let Some(ref out) = out_path {
                if export_scene {
                    match scene.export_scene_glb_bytes(false) {
                        Ok(bytes) => {
                            if let Err(e) = std::fs::write(out, bytes) {
                                eprintln!("ERR: scene export failed: {e}");
                                process::exit(1);
                            }
                        }
                        Err(e) => {
                            eprintln!("ERR: scene export failed: {e}");
                            process::exit(1);
                        }
                    }
                } else if let Err(e) = export_with_blend_bridge(&scene, out) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref png) = render_path {
                if let Err(e) = scene.render_preview(png, None, render_size) {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                if let Err(e) = scene.export_blueprint_svg(svg, None) {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            if as_json {
                println!("{}", serde_json::to_string(&obs).unwrap());
            } else {
                println!("{}", obs.text);
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_lang::{eval_script, Dialect};

    fn scene() -> Scene {
        let mut s = Scene::new();
        eval_script(&mut s, Dialect::Pipe, "a = box(1,1,1) | mat(\"red\", color=(1,0,0), alpha=0.5)
a").unwrap();
        s
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("forma-bridge-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join("m.blend")
    }

    #[test]
    fn missing_blender_keeps_script_and_reports_it() {
        let out = tmp("missing");
        let err = export_with_blender(&scene(), &out, "forma-no-such-blender").unwrap_err();
        assert!(err.contains("blender not found"), "{err}");
        assert!(out.with_extension("blend.py").exists(), "bpy script must be kept for manual use");
        assert!(!out.exists());
    }

    #[test]
    fn real_blender_builds_blend_when_installed() {
        let blender = std::env::var("BLENDER_BIN").unwrap_or_else(|_| "blender".into());
        if Command::new(&blender).arg("--version").output().map(|o| !o.status.success()).unwrap_or(true) {
            eprintln!("skipped: no Blender at {blender}");
            return;
        }
        let out = tmp("real");
        export_with_blender(&scene(), &out, &blender).unwrap();
        assert!(std::fs::metadata(&out).unwrap().len() > 1000);
        assert!(!out.with_extension("blend.py").exists(), "script is removed on success");
    }
}
