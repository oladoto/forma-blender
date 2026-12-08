//! Tested starter scripts an agent can load on demand (`inspect(topic="recipes")`).
//! Each is evaluated in strict mode by `tests/agent_features.rs`.

/// (name, one-line description, script)
pub const RECIPES: &[(&str, &str, &str)] = &[
    ("mug", "hollow mug with handle", include_str!("../recipes/mug.forma")),
    ("car", "multi-material car, rotated windows, alpha glass", include_str!("../recipes/car.forma")),
    ("rocket", "revolved body, fins, nozzle", include_str!("../recipes/rocket.forma")),
    ("chair", "seat, 4 legs, backrest, beveled seat", include_str!("../recipes/chair.forma")),
    ("house", "walls with door/window cuts, loft roof, glass, chimney", include_str!("../recipes/house.forma")),
];

pub fn index() -> String {
    let mut s = String::from("Forma-Pipe // recipes (tested scripts; load with `inspect(topic=\"recipe:<name>\")`, then adapt):\n");
    for (n, d, _) in RECIPES {
        s.push_str(&format!("- {n}: {d}\n"));
    }
    s
}

pub fn get(name: &str) -> Option<&'static str> {
    RECIPES.iter().find(|(n, _, _)| *n == name).map(|r| r.2)
}
