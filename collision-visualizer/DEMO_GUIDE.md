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

## Asteroid field (opening view)
Press **Guided tour** for an automatic captioned presentation (about 80 seconds), or use the bar at the bottom.

| Show this | How | CG concept |
|---|---|---|
| Four scenes | Keys 1-4 (5 = Sphere Lab) | Procedural modelling, noise, GLSL |
| Bird's-eye view | M | View-frustum culling; planet occlusion (visible surface detection) |
| LOD colours | L | Polygon detail chosen from projected size: 1,280 / 500 / 180 / 80 triangles |
| Shadows on/off | Graphics row | Two-pass shadow mapping with 3x3 PCF |
| Launch, Shatter, Shockwave | F, X, B | Collision response, volume-conserving fragments |
| Station Siege | Key 2 | Object hierarchy with moving joints; Fresnel and ripple shader |
| Cinematic, Orbit, Fly, Ride | C, O, V, R | Viewing transformation |
| Side panels / hide controls | P / H | Shading model sliders, projection, stereo, heatmap |

Keep it near 2,500 rocks. Above about 5,000 the automatic algorithm choice gets slow in the browser;
pick Sweep-and-Prune in Panels. Culling changes drawing only: every rock is still simulated.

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
