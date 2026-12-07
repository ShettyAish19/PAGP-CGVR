# Collision Detection Lab: demo guide

## Run
Double-click `start_demo.bat`, or run these in two terminals:

```
python ..\OpenMP\api_server.py      # C++ backend on :5000 (needs OpenMP\build\Release\VisualizationRunner.exe)
npx vite --open                     # visualizer on http://localhost:5173
```

The green dot in the **C++ backend** card shows that the backend is reachable.

## Architecture
```
Browser (Three.js / WebGL)
  └─ fetch /api/collision ──► Vite proxy ──► Flask api_server.py ──stdin──► VisualizationRunner.exe (C++ / OpenMP)
                                                     ◄──── JSON: pairs, time, selected algorithm ◄──┘
```

## What to show (CGVR view)
| Feature | Where | CG concept |
|---|---|---|
| Illumination models | Shading card | Flat vs Gouraud vs Phong vs Blinn-Phong, all written in GLSL (`src/sphereShader.js`). Set the mesh to *Low* and compare Flat with Gouraud and Phong. |
| ka, kd, ks, n sliders, light direction | Shading card | Phong illumination equation; the yellow sun shows the light vector L |
| Polygon mesh detail | Shading card | Sphere tessellation; the HUD triangle count changes |
| Perspective / orthographic | Camera card | Projection transforms; watch the P matrix change |
| Iso / Front / Top / Side | Camera card | Viewing transform, animated camera interpolation; V matrix |
| Click a sphere | 3D view | Ray casting / picking on an instanced mesh; bounding sphere, AABB, grid cell |
| Impact rings | 3D view | GPU particle system (point sprites, additive blending) |
| Heatmap cells | Heatmap card | Custom GLSL shader, transparency, instanced rendering |
| Anaglyph / side-by-side / Enter VR | VR card | Stereoscopic rendering, eye separation (IPD), zero-parallax plane, WebXR |
| HUD | 3D view | FPS, draw calls, triangles; thousands of spheres in **one** draw call (instancing) |

The **C++ backend** button makes the red collision lines come from the real C++ code. The **Agreement** figure
shows that the C++ result and the browser result are identical on the same snapshot.

To use VR without a headset, install the "WebXR API Emulator" browser extension, or use anaglyph mode with red/cyan glasses.

**PAGP analysis** mode shows the GPU workload queue, benchmarks and CPU load-balance panels again.
