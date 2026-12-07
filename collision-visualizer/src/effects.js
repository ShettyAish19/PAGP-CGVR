import * as THREE from 'three';

/* =====================================================================
   COLLISION IMPACT PARTICLES
   A ring buffer of point sprites. Each contact writes one point (position
   + birth time). The vertex shader animates it entirely on the GPU:
   age = (time - birth) / life, the sprite grows and fades out. The
   fragment shader draws a soft shockwave ring with additive blending.
   Point size is computed in world units, so it is correct for both
   perspective (divide by w) and orthographic (w = 1) projection.
   ===================================================================== */
const VERT = /* glsl */ `
uniform float uTime, uLife, uWorldSize, uViewportH;
attribute float aBirth;
varying float vAge;
void main() {
  float age = (uTime - aBirth) / uLife;
  vAge = age;
  if (age < 0.0 || age > 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  float worldSize = uWorldSize * (0.25 + 1.6 * age);
  gl_PointSize = worldSize * projectionMatrix[1][1] * uViewportH * 0.5 / gl_Position.w;
}`;

const FRAG = /* glsl */ `
precision highp float;
varying float vAge;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r = length(p);
  if (r > 1.0) discard;
  float ring = smoothstep(0.55, 0.85, r) * (1.0 - smoothstep(0.85, 1.0, r));
  float core = (1.0 - smoothstep(0.0, 0.4, r)) * (1.0 - vAge);
  vec3 col = mix(vec3(1.0, 0.9, 0.55), vec3(1.0, 0.25, 0.1), vAge);
  gl_FragColor = vec4(col * (ring + core), (ring + core) * (1.0 - vAge));
}`;

export function createImpactParticles(scene, { max = 600 } = {}) {
  const pos = new Float32Array(max * 3), birth = new Float32Array(max).fill(-1e9);
  const geom = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage);
  const birthAttr = new THREE.BufferAttribute(birth, 1).setUsage(THREE.DynamicDrawUsage);
  geom.setAttribute('position', posAttr);
  geom.setAttribute('aBirth', birthAttr);
  const mat = new THREE.ShaderMaterial({
    uniforms: { uTime: { value: 0 }, uLife: { value: 0.7 }, uWorldSize: { value: 0.6 }, uViewportH: { value: 600 } },
    vertexShader: VERT, fragmentShader: FRAG,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
  const points = new THREE.Points(geom, mat);
  points.frustumCulled = false; points.renderOrder = 3;
  scene.add(points);
  let head = 0, dirty = false;
  return {
    points,
    spawn(x, y, z, t) {
      pos[head * 3] = x; pos[head * 3 + 1] = y; pos[head * 3 + 2] = z; birth[head] = t;
      head = (head + 1) % max; dirty = true;
    },
    update(t, viewportH, worldSize) {
      mat.uniforms.uTime.value = t;
      mat.uniforms.uViewportH.value = viewportH;
      mat.uniforms.uWorldSize.value = worldSize;
      if (dirty) { posAttr.needsUpdate = true; birthAttr.needsUpdate = true; dirty = false; }
    },
  };
}
