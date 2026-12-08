//! forma-core: Headless, transactional, agent-native 3D B-rep modeling kernel.
//!
//! Designed around:
//! - Polyhedral B-rep with double-precision coordinates and persistent topological lineage/tags
//! - Semantic & geometric selectors (zero reliance on fragile integer indices)
//! - Guaranteed-manifold CSG booleans with coplanar tie-breaking & T-junction elimination
//! - Exact Catmull-Clark subdivision, polyhedral bevel, extrude, inset, revolve, sweep, shell
//! - Copy-on-write (Arc) transactional snapshots/rollback and automatic topological invariants
//! - Compact (~100-token) spatial/topological observation & delta channel
//! - Native binary GLB (glTF 2.0), OBJ, and binary STL export

pub mod boolean;
pub mod critique;
pub mod curves;
pub mod deform;
pub mod export;
pub mod import;
pub mod invariants;
pub mod math;
pub mod mesh;
pub mod ops;
pub mod primitives;
pub mod remesh;
pub mod render;
pub mod scene;
pub mod selector;
pub mod spatial;
pub mod uv;

pub use invariants::MeshInvariants;
pub use mesh::{Face, LineageId, Material, PolyMesh};
pub use scene::{Observation, Scene, SceneError};
pub use selector::{EdgeSelector, FaceSelector};
pub use spatial::{ClearanceReport, SectionReport};
