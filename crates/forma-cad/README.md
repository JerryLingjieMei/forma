# `forma-cad` — Opt-In Pure-Rust CAD, STEP/NURBS, CNC DFM & Spatial Probing Plugin

`forma-cad` is an optional companion crate, CLI binary, and stdio MCP server for [Forma](../../README.md) (mirroring [`forma-print`](../forma-print/README.md)). It stays **out of `workspace.default-members`**, so core `forma`, `forma-mcp`, and `forma.wasm` keep zero extra binary weight or token overhead unless you opt in.

Core analytic B-Rep STEP AP214 **export** remains built into `forma-core` (`forma eval --out part.step`). `forma-cad` layers the deeper mechanical engineering & interactive CAD workflows on top:

| Module | Capability |
|---|---|
| `step_import` | Pure-Rust ISO 10303-21 STEP AP203/AP214/AP242 parser, inspector, and analytic importer (`PLANE`, `CYLINDRICAL_SURFACE`, `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`, `B_SPLINE_SURFACE_WITH_KNOTS`, `NEXT_ASSEMBLY_USAGE_OCCURRENCE` trees, and AP214 `COLOUR_RGB` materials), preserving `forma_core::AnalyticSurface` tags on imported faces. |
| `nurbs` | Rational tensor-product NURBS surface evaluation (Cox-de Boor Algorithm A2.3 basis & first partials), Coons patches, clamped-uniform constructors, and quad/triangle tessellation. |
| `cnc_dfm` | 6 deterministic subtractive CNC machinability checks powered by `forma-core`'s exact `AnalyticSurface` & feature extraction: `watertight_solid`, `bore_depth_ratio`, `internal_corner_radius`, `thin_wall_chatter`, `standard_drill_size`, and `setup_accessibility` (`3axis`/`5axis`/`lathe`, `alu6061`/`steel304`/`brass360`/`delrin`). |
| `fits` | ISO 286-1/2 hole/shaft tolerance & clearance/transition/interference fit calculator (`1..500 mm`, `IT5..IT11`) plus built-in ISO metric fastener hardware table (`M2`..`M12` clearance holes, tap drills, SHCS counterbores, and hex nut pockets). |
| `params` | Bidirectional parametric schema extraction for `.forma` scripts (turns top-level scalar declarations + optional `# [min..max, step=s] unit: Label` comments into slider specs, bounded override evaluation, and variant drift diffs). |
| `spatial` | Point-at-the-part analytic surface probing (`Plane`, `Cylinder` bore/boss diameter & axis, `Cone`, `Sphere`, `Torus`) and persistent Named Spot anchor verification (`on_surface` / `drifted` / `detached`) across parametric rebuilds. |

---

## Build & Run

```bash
cargo build --release -p forma-cad
```

### CLI Examples

```bash
# Inspect an external or Forma-exported STEP assembly without tessellating
forma-cad inspect-step assembly.step --json

# Import a STEP file into Forma (preserving analytic surfaces & colors) and render/convert
forma-cad import-step assembly.step --out preview.png --view quad

# Run subtractive CNC machinability DFM checks
forma-cad cnc-check bracket.forma --machine 3axis --material alu6061

# Compute an ISO 286 hole/shaft fit or look up metric fastener clearance/counterbore dims
forma-cad fit 20 H7 g6
forma-cad hardware M4

# Extract parametric slider schema or re-evaluate a .forma script with bounded overrides
forma-cad params flange.forma --json
forma-cad params flange.forma --set width=80 --set bore_r=10 --out flange_v2.step

# Probe the exact analytic surface (plane vs cylindrical bore diameter) at a 3D point
forma-cad probe bracket.forma --point 7.9,0,0 --json
```

### Opt-In MCP Server (`forma-cad --mcp`)

Add alongside `forma-mcp` when doing mechanical CAD / STEP import / CNC DFM work:

```json
{
  "mcpServers": {
    "forma-cad": {
      "command": "/path/to/forma-cad",
      "args": ["--mcp"]
    }
  }
}
```

Exposes 6 focused tools: `cad_inspect_step`, `cad_import_step`, `cad_cnc_check`, `cad_iso_fit`, `cad_params`, and `cad_probe`.
