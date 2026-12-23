import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

/** HDR post-processing: scene -> bloom -> light shafts + vignette -> tone mapping. */
export function createPost(renderer, scene, camera) {
  const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
  const composer = new EffectComposer(renderer, rt), main = new RenderPass(scene, camera);
  const rays = new ShaderPass({
    uniforms: { tDiffuse: { value: null }, uSun: { value: new THREE.Vector2() }, uAmt: { value: 0 } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 uSun; uniform float uAmt; varying vec2 vUv;
    void main(){ vec3 c = texture2D(tDiffuse, vUv).rgb;
      if (uAmt > 0.0) {                                   // march towards the sun, collecting bright pixels
        vec2 s = (uSun - vUv) / 28.0, p = vUv; float w = 1.0; vec3 r = vec3(0.0);
        for (int i = 0; i < 28; i++) { p += s; r += clamp(texture2D(tDiffuse, p).rgb - 3.0, 0.0, 3.0) * w; w *= 0.95; }
        c += r * uAmt * 0.03;
      }
      vec2 q = vUv - 0.5; c *= 1.0 - dot(q, q) * 0.75;
      gl_FragColor = vec4(c, 1.0); }` });
  for (const p of [main, new UnrealBloomPass(new THREE.Vector2(4, 4), 0.32, 0.5, 1.0), rays, new OutputPass()]) composer.addPass(p);
  const v = new THREE.Vector3();
  return {
    setSize(w, h) { composer.setPixelRatio(renderer.getPixelRatio()); composer.setSize(w, h); },
    render(cam, sunPos) {
      main.camera = cam;
      v.copy(sunPos).applyMatrix4(cam.matrixWorldInverse);
      const front = v.z < 0;
      v.applyMatrix4(cam.projectionMatrix);
      rays.uniforms.uSun.value.set(v.x * 0.5 + 0.5, v.y * 0.5 + 0.5);
      rays.uniforms.uAmt.value = front ? Math.max(0, 1 - Math.max(0, Math.hypot(v.x, v.y) - 0.6)) : 0;
      composer.render();
    },
  };
}

/** Debris sparks: ring buffer of points, motion computed in the vertex shader. */
export function createSparks(parent, max = 6000) {
  const g = new THREE.BufferGeometry();
  const attr = (name, k) => { const a = new THREE.BufferAttribute(new Float32Array(max * k), k).setUsage(THREE.DynamicDrawUsage); g.setAttribute(name, a); return a; };
  const pos = attr('position', 3), vel = attr('aVel', 3), birth = attr('aBirth', 1);
  birth.array.fill(-1e6);
  const u = { uTime: { value: 0 }, uH: { value: 800 } };
  const pts = new THREE.Points(g, new THREE.ShaderMaterial({
    uniforms: u, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `uniform float uTime, uH; attribute vec3 aVel; attribute float aBirth; varying float vK;
    void main(){ float t = uTime - aBirth; vK = 1.0 - t / 1.8;
      if (t < 0.0 || vK <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
      vec3 p = position + aVel * (1.0 - exp(-t * 1.6)) / 1.6;
      gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
      gl_PointSize = clamp(0.035 * projectionMatrix[1][1] * uH * 0.5 / gl_Position.w, 1.0, 12.0); }`,
    fragmentShader: `precision highp float; varying float vK;
    void main(){ float r = length(gl_PointCoord * 2.0 - 1.0); if (r > 1.0) discard;
      gl_FragColor = vec4(mix(vec3(1.2, 0.15, 0.02), vec3(4.0, 2.6, 1.1), vK * vK) * vK * (1.0 - r), 1.0); }` }));
  pts.frustumCulled = false; pts.renderOrder = 3; parent.add(pts);
  let head = 0, dirty = false;
  return {
    burst(x, y, z, n, speed) {
      for (let k = 0; k < n; k++) {
        const i = head; head = (head + 1) % max;
        const a = Math.random() * Math.PI * 2, c = Math.random() * 2 - 1, s = Math.sqrt(1 - c * c), m = speed * (0.2 + Math.random());
        pos.setXYZ(i, x, y, z); vel.setXYZ(i, s * Math.cos(a) * m, c * m, s * Math.sin(a) * m); birth.setX(i, u.uTime.value);
      }
      dirty = true;
    },
    update(t, viewportH) {
      u.uTime.value = t; u.uH.value = viewportH;
      if (dirty) { pos.needsUpdate = vel.needsUpdate = birth.needsUpdate = true; dirty = false; }
    },
  };
}

/** Expanding blast bubble. */
export function createBlast(parent) {
  const uK = { value: 0 };
  const m = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 48), new THREE.ShaderMaterial({
    uniforms: { uK }, transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec3 vN, vE; void main(){ vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vE = cameraPosition - w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `precision highp float; varying vec3 vN, vE; uniform float uK;
    void main(){ float f = pow(1.0 - abs(dot(normalize(vN), normalize(vE))), 4.0) * uK; gl_FragColor = vec4(vec3(0.5, 1.1, 2.2) * f, f); }` }));
  m.visible = false; m.renderOrder = 5; parent.add(m);
  let t0 = -9, R = 1;
  return {
    fire(p, r, t) { m.position.copy(p); R = r; t0 = t; },
    update(t) {
      const k = (t - t0) / 1.4; m.visible = k >= 0 && k < 1;
      if (m.visible) { m.scale.setScalar(Math.max(0.01, R * (1 - (1 - k) ** 2))); uK.value = 1 - k; }
    },
  };
}

/** Synthesised impact sound, panned left/right by where the hit is on screen. */
export function createSound() {
  let ctx = null, buf = null, last = 0, on = false;
  return {
    toggle() {
      on = !on;
      if (on && !ctx) {
        ctx = new AudioContext(); buf = ctx.createBuffer(1, Math.round(ctx.sampleRate * 0.6), ctx.sampleRate);
        const d = buf.getChannelData(0);
        for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / d.length * 7);
      }
      return on;
    },
    hit(power, pan) {
      if (!on || ctx.currentTime - last < 0.05) return;
      last = ctx.currentTime;
      const s = ctx.createBufferSource(), f = ctx.createBiquadFilter(), g = ctx.createGain(), p = ctx.createStereoPanner();
      s.buffer = buf; s.playbackRate.value = 0.35 + Math.random() * 0.4;
      f.type = 'lowpass'; f.frequency.value = 180 + 900 * power; g.gain.value = 0.08 + 0.4 * power; p.pan.value = THREE.MathUtils.clamp(pan, -1, 1);
      s.connect(f).connect(g).connect(p).connect(ctx.destination); s.start();
    },
  };
}
