import * as THREE from 'three';
import { GLSL_NOISE, mulberry } from './noise.js';
import { SHADOW_GLSL } from './shadow.js';

/** Nebula: fractal noise with domain warping, rendered once into a cube map (no per-frame cost). */
export function createNebula(renderer) {
  const rt = new THREE.WebGLCubeRenderTarget(1024, { type: THREE.HalfFloatType });
  const cam = new THREE.CubeCamera(0.1, 10, rt), sc = new THREE.Scene();
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { uA: { value: new THREE.Color() }, uB: { value: new THREE.Color() }, uSeed: { value: 0 } },
    vertexShader: 'varying vec3 vP; void main(){ vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
    fragmentShader: `precision highp float; varying vec3 vP; uniform vec3 uA, uB; uniform float uSeed; ${GLSL_NOISE}
    void main(){ vec3 p = normalize(vP) * 2.2 + uSeed;
      vec3 q = vec3(fbm(p), fbm(p + 5.2), fbm(p + 9.7));
      float n = fbm(p + 2.6 * q), m = fbm(p * 1.4 - 2.0 * q + 3.0), lane = fbm(p * 3.0 + q * 3.0);
      vec3 col = vec3(0.0025, 0.004, 0.010);
      col += uA * pow(smoothstep(0.38, 0.85, n), 1.6) * 0.95;
      col += uB * pow(smoothstep(0.42, 0.85, m), 1.8) * 0.85;
      col *= 1.0 - 0.75 * smoothstep(0.45, 0.65, lane);      // dark dust lanes
      gl_FragColor = vec4(col, 1.0); }` });
  sc.add(new THREE.Mesh(new THREE.SphereGeometry(5, 32, 24), mat));
  return {
    texture: rt.texture,
    bake(a, b, seed) {
      mat.uniforms.uA.value.set(a); mat.uniforms.uB.value.set(b); mat.uniforms.uSeed.value = seed;
      cam.update(renderer, sc);
    },
  };
}

export function createStars(group) {
  const n = 6000, pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  const rnd = mulberry(99), v = new THREE.Vector3(), c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    do v.set(rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1); while (v.lengthSq() > 1);
    v.normalize().multiplyScalar(900).toArray(pos, i * 3);
    c.setHSL(rnd() < 0.5 ? 0.6 : 0.09, 0.5 * rnd(), 0.75).multiplyScalar(0.12 + 1.8 * rnd() ** 8).toArray(col, i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const p = new THREE.Points(g, new THREE.PointsMaterial({ size: 1.9, sizeAttenuation: false, vertexColors: true, depthWrite: false }));
  p.frustumCulled = false; group.add(p);
}

export function createSun(group) {
  const cv = document.createElement('canvas'); cv.width = cv.height = 256;
  const g = cv.getContext('2d'), gr = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  gr.addColorStop(0, '#fff'); gr.addColorStop(0.07, '#fff8e8'); gr.addColorStop(0.12, 'rgba(255,205,130,.42)');
  gr.addColorStop(0.4, 'rgba(255,150,60,.07)'); gr.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
  const map = new THREE.CanvasTexture(cv); map.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, blending: THREE.AdditiveBlending, depthWrite: false, color: new THREE.Color(5, 4.6, 4) }));
  s.scale.setScalar(220); group.add(s);
  return s;
}

/** Procedural planet: banded surface, day/night terminator, atmosphere shell, optional dust ring. */
export function createPlanet(parent, lightUniform, shadowUniforms) {
  const g = new THREE.Group(); parent.add(g);
  const uTime = { value: 0 }, uR = { value: 1 }, uAtm = { value: new THREE.Color() };
  const uC1 = { value: new THREE.Color() }, uC2 = { value: new THREE.Color() }, uC3 = { value: new THREE.Color() };
  const vertexShader = `varying vec3 vP, vN, vW; void main(){ vP = position; vN = normalize(mat3(modelMatrix) * normal);
    vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
  const body = new THREE.Mesh(new THREE.SphereGeometry(1, 128, 96), new THREE.ShaderMaterial({
    uniforms: { uC1, uC2, uC3, uAtm, uTime, uLightDir: lightUniform, ...shadowUniforms }, vertexShader,
    fragmentShader: `precision highp float; varying vec3 vP, vN, vW; uniform vec3 uC1, uC2, uC3, uAtm, uLightDir; uniform float uTime;
    ${GLSL_NOISE} ${SHADOW_GLSL}
    void main(){ vec3 p = vP, N = normalize(vN), E = normalize(cameraPosition - vW);
      float warp = fbm(p * vec3(3.0, 6.0, 3.0) + vec3(uTime * 0.02, 0.0, 0.0));
      float swirl = fbm(p * 5.0 + warp * 2.2);
      vec3 c = mix(uC1, uC2, 0.5 + 0.5 * sin(p.y * 9.0 + warp * 2.4 + swirl * 0.8));
      c = mix(c, uC3, smoothstep(0.5, 0.85, swirl) * 0.75);
      c *= 0.65 + 0.7 * fbm(p * vec3(8.0, 30.0, 8.0) + warp);
      float nl = dot(N, normalize(uLightDir)), day = smoothstep(-0.08, 0.35, nl) * max(nl, 0.04);
      vec3 col = c * day * 0.8 * mix(0.3, 1.0, shadowAt(vW, N * 3.0));
      col += uAtm * pow(1.0 - max(dot(N, E), 0.0), 3.0) * smoothstep(-0.25, 0.4, nl) * 1.1;
      gl_FragColor = vec4(col, 1.0);
      #include <colorspace_fragment>
    }` }));
  const air = new THREE.Mesh(new THREE.SphereGeometry(1.06, 96, 64), new THREE.ShaderMaterial({
    side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uAtm, uLightDir: lightUniform }, vertexShader,
    fragmentShader: `precision highp float; varying vec3 vP, vN, vW; uniform vec3 uAtm, uLightDir;
    void main(){ vec3 N = normalize(vN), E = normalize(cameraPosition - vW);
      float f = clamp(-dot(N, E) / 0.33, 0.0, 1.0);
      f = f * f * smoothstep(-0.35, 0.5, dot(N, normalize(uLightDir)));
      gl_FragColor = vec4(uAtm * f * 0.9, f); }` }));
  const ring = new THREE.Mesh(new THREE.RingGeometry(1.45, 3.9, 160, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, depthWrite: false, uniforms: { uLightDir: lightUniform, uR }, vertexShader,
    fragmentShader: `precision highp float; varying vec3 vP, vN, vW; uniform vec3 uLightDir; uniform float uR; ${GLSL_NOISE}
    void main(){ float r = length(vP.xz), t = (r - 1.45) / 2.45;
      float a = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.75, 1.0, t))
              * (0.25 + 0.75 * noise(vec3(r * 22.0, 0.0, 0.0))) * (0.4 + 0.6 * noise(vec3(r * 75.0, 4.0, 0.0)));
      vec3 L = normalize(uLightDir); float along = dot(vW, L);
      float sh = along < 0.0 ? smoothstep(0.96, 1.04, length(vW - along * L) / uR) : 1.0;   // planet's shadow on the ring
      vec3 c = mix(vec3(0.55, 0.42, 0.30), vec3(0.78, 0.72, 0.66), noise(vec3(r * 9.0, 2.0, 0.0)));
      gl_FragColor = vec4(c * (0.06 + 0.75 * sh), a * 0.38);
      #include <colorspace_fragment>
    }` }));
  air.renderOrder = ring.renderOrder = 2;
  g.add(body, air, ring);
  return {
    set({ pos, r, colors, atm, ring: hasRing }) {
      g.position.set(...pos); g.scale.setScalar(r); uR.value = r; ring.visible = !!hasRing;
      uC1.value.set(colors[0]); uC2.value.set(colors[1]); uC3.value.set(colors[2]); uAtm.value.set(atm);
    },
    update(t) { uTime.value = t; body.rotation.y = t * 0.03; },
  };
}
