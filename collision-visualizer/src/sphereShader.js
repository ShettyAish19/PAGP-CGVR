import * as THREE from 'three';

/* =====================================================================
   HAND-WRITTEN ILLUMINATION SHADER (no built-in three.js lighting)
   One ShaderMaterial, drawn with GPU instancing (one draw call for all
   spheres). The illumination model is chosen at run time:

     0 FLAT        one normal per triangle (from screen-space derivatives)
     1 GOURAUD     lighting evaluated per VERTEX, colour interpolated
     2 PHONG       normal interpolated, lighting evaluated per FRAGMENT
     3 BLINN-PHONG Phong, but specular uses the half vector H = (L+V)/|L+V|
     4 TOON        diffuse term quantised into bands (cel shading)
     5 NORMALS     debug view: world-space normal mapped to RGB

   Phong illumination model:
     I = ka*C  +  kd*C*max(N.L, 0)  +  ks*max(R.V, 0)^n
   with C = object colour, L = light direction, V = view direction,
   R = reflect(-L, N), n = shininess.
   Lighting is done in WORLD space so it stays correct for every camera
   (perspective, orthographic, both stereo eyes and the WebXR headset).
   ===================================================================== */

export const SHADING_MODELS = [
  ['FLAT', 'Flat (per triangle)'],
  ['GOURAUD', 'Gouraud (per vertex)'],
  ['PHONG', 'Phong (per pixel)'],
  ['BLINN', 'Blinn-Phong (half vector)'],
  ['TOON', 'Toon / cel shading'],
  ['NORMALS', 'Normal vectors (debug)'],
];

export const LIGHTING = /* glsl */ `
uniform vec3  uLightDir;     // world-space direction TOWARDS the light
uniform vec3  uLightColor;
uniform float uKa, uKd, uKs, uShininess;

vec3 illuminate(vec3 N, vec3 V, vec3 C, bool blinn) {
  vec3 L = normalize(uLightDir);
  float diff = max(dot(N, L), 0.0);
  float spec = 0.0;
  if (diff > 0.0) {
    if (blinn) {
      vec3 H = normalize(L + V);                       // half vector
      spec = pow(max(dot(N, H), 0.0), uShininess);
    } else {
      vec3 R = reflect(-L, N);                         // mirror reflection
      spec = pow(max(dot(R, V), 0.0), uShininess);
    }
  }
  return uKa * C + uKd * diff * C * uLightColor + uKs * spec * uLightColor;
}`;

const VERT = /* glsl */ `
uniform int uModel;
attribute float aFlash;      // 1 = just collided, fades to 0 (per instance)
varying vec3 vPosW;
varying vec3 vNormalW;
varying vec3 vColor;
varying vec3 vGouraud;
varying float vFlash;
${LIGHTING}
void main() {
  vec3 C = vec3(1.0);
#ifdef USE_INSTANCING_COLOR
  C = instanceColor;
#endif
  // Model transform = mesh matrix * per-instance matrix (translate + uniform scale)
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  // Uniform scale only, so the upper 3x3 is a valid normal matrix.
  vec3 N = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vPosW = world.xyz;  vNormalW = N;  vColor = C;  vFlash = aFlash;
  vGouraud = vec3(0.0);
  if (uModel == 1) vGouraud = illuminate(N, normalize(cameraPosition - world.xyz), C, false);
  gl_Position = projectionMatrix * viewMatrix * world;   // P * V * M * vertex
}`;

const FRAG = /* glsl */ `
precision highp float;
uniform int uModel;
uniform float uOpacity;
varying vec3 vPosW;
varying vec3 vNormalW;
varying vec3 vColor;
varying vec3 vGouraud;
varying float vFlash;
${LIGHTING}
void main() {
  vec3 V = normalize(cameraPosition - vPosW);
  vec3 N = normalize(vNormalW);
  vec3 col;
  if (uModel == 0) {
    // Face normal from the derivatives of the interpolated position.
    vec3 Nf = normalize(cross(dFdx(vPosW), dFdy(vPosW)));
    if (dot(Nf, V) < 0.0) Nf = -Nf;
    col = illuminate(Nf, V, vColor, false);
  } else if (uModel == 1) {
    col = vGouraud;
  } else if (uModel == 2) {
    col = illuminate(N, V, vColor, false);
  } else if (uModel == 3) {
    col = illuminate(N, V, vColor, true);
  } else if (uModel == 4) {
    vec3 L = normalize(uLightDir);
    float d = max(dot(N, L), 0.0);
    d = d > 0.85 ? 1.0 : d > 0.5 ? 0.7 : d > 0.2 ? 0.45 : 0.25;
    float s = step(0.96, max(dot(reflect(-L, N), V), 0.0));
    col = vColor * d + uKs * s;
    if (dot(N, V) < 0.28) col *= 0.15;                 // silhouette outline
  } else {
    col = N * 0.5 + 0.5;
  }
  // Collision highlight: emissive glow + Fresnel-style rim light.
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.0);
  col += vFlash * (vec3(1.0, 0.32, 0.12) * 0.9 + rim * vec3(1.0, 0.85, 0.5) * 1.5);
  gl_FragColor = vec4(col, uOpacity);
  #include <colorspace_fragment>
}`;

export function createSphereMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uModel: { value: 2 },
      uLightDir: { value: new THREE.Vector3(0.5, 0.8, 0.4).normalize() },
      uLightColor: { value: new THREE.Color(1, 1, 1) },
      uKa: { value: 0.22 }, uKd: { value: 0.85 }, uKs: { value: 0.6 }, uShininess: { value: 32 },
      uOpacity: { value: 1 },
    },
    vertexShader: VERT,
    fragmentShader: FRAG,
  });
}
