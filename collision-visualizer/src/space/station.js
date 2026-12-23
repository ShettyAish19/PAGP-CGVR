import * as THREE from 'three';

/* Space station: a transform hierarchy (parent/child frames) with three moving
   joints, protected by an energy shield that ripples where rocks hit it. */
function canvasTexture(draw) {
  const cv = document.createElement('canvas'); cv.width = 256; cv.height = 128;
  draw(cv.getContext('2d'));
  const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
const plates = (bg, line) => canvasTexture((g) => {
  g.fillStyle = bg; g.fillRect(0, 0, 256, 128); g.fillStyle = line;
  for (let x = 0; x < 256; x += 16) g.fillRect(x, 0, 2, 128);
  for (let y = 0; y < 128; y += 32) g.fillRect(0, y, 256, 2);
});
const windows = () => canvasTexture((g) => {
  g.fillStyle = '#000'; g.fillRect(0, 0, 256, 128);
  for (let x = 4; x < 256; x += 12) for (let y = 12; y < 128; y += 32) if ((x * 7 + y * 13) % 5 < 3) {
    g.fillStyle = (x + y) % 3 ? '#ffd9a0' : '#9fd8ff'; g.fillRect(x, y, 5, 4);
  }
});

export function createStation(parent, shieldR) {
  const root = new THREE.Group(); parent.add(root);
  const map = plates('#c3cad4', '#8b94a3'), lit = windows();
  map.repeat.set(3, 1); lit.repeat.set(4, 1);
  const hull = new THREE.MeshStandardMaterial({ map, metalness: 0.4, roughness: 0.45, emissive: 0xffffff, emissiveMap: lit, emissiveIntensity: 1.6 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x4b5563, metalness: 0.5, roughness: 0.5 });
  const solar = new THREE.MeshStandardMaterial({ map: plates('#10275c', '#5b7fc4'), metalness: 0.4, roughness: 0.3, emissive: 0x0a1c48 });
  const white = new THREE.MeshStandardMaterial({ color: 0xd7dee8, side: THREE.DoubleSide, roughness: 0.5 });
  const glow = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.6, 2.6, 4.5) });
  const add = (to, geo, mat, x = 0, y = 0, z = 0) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); to.add(m); return m; };

  add(root, new THREE.CylinderGeometry(0.34, 0.34, 2.6, 32), hull);
  add(root, new THREE.CylinderGeometry(0.5, 0.5, 0.5, 32), hull);
  add(root, new THREE.SphereGeometry(0.34, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2), dark, 0, 1.3, 0);
  add(root, new THREE.CylinderGeometry(0.22, 0.34, 0.4, 32), dark, 0, -1.5, 0);
  add(root, new THREE.CylinderGeometry(0.17, 0.2, 0.06, 32), glow, 0, -1.73, 0);

  const ring = new THREE.Group(); root.add(ring);                          // joint 1: habitat ring spins
  add(ring, new THREE.TorusGeometry(1.75, 0.2, 20, 96).rotateX(Math.PI / 2), hull);
  add(ring, new THREE.TorusGeometry(1.96, 0.018, 8, 96).rotateX(Math.PI / 2), glow);
  for (let k = 0; k < 6; k++) {
    const arm = new THREE.Group(); arm.rotation.y = k * Math.PI / 3; ring.add(arm);
    add(arm, new THREE.CylinderGeometry(0.06, 0.06, 1.3, 10).rotateZ(Math.PI / 2), dark, 1.05, 0, 0);
    add(arm, new THREE.BoxGeometry(0.5, 0.48, 0.5), hull, 1.75, 0, 0);
  }
  const wings = [-1, 1].map((s) => {                                       // joint 2: solar wings tilt
    const w = new THREE.Group(); w.position.y = s * 0.9; root.add(w);
    add(w, new THREE.CylinderGeometry(0.035, 0.035, 4.4, 8).rotateZ(Math.PI / 2), dark);
    for (const x of [-1.55, 1.55]) add(w, new THREE.BoxGeometry(1.4, 0.02, 0.75), solar, x, 0, 0);
    return w;
  });
  const mast = new THREE.Group(); mast.position.y = 1.65; root.add(mast);  // joint 3: antenna scans
  add(mast, new THREE.CylinderGeometry(0.025, 0.04, 0.7, 8), dark, 0, -0.1, 0);
  add(mast, new THREE.SphereGeometry(0.4, 32, 12, 0, Math.PI * 2, 0, 0.9), white, 0, 0.2, 0.1).rotation.x = -2.2;
  const beacons = [[2, 0], [-2, 0], [0, 2], [0, -2]].map(([x, z]) =>
    add(ring, new THREE.SphereGeometry(0.05, 10, 8), new THREE.MeshBasicMaterial(), x, 0.3, z));

  // Energy shield: geodesic wireframe from barycentric coordinates + up to 8 ripples
  const hits = Array.from({ length: 8 }, () => new THREE.Vector4(0, 1, 0, -99)), uTime = { value: 0 };
  const geo = new THREE.IcosahedronGeometry(1, 9), count = geo.attributes.position.count, bary = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) bary[i * 3 + i % 3] = 1;
  geo.setAttribute('aBary', new THREE.BufferAttribute(bary, 3));
  const shield = new THREE.Mesh(geo, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    uniforms: { uHits: { value: hits }, uTime },
    vertexShader: `attribute vec3 aBary; varying vec3 vB, vD, vW;
    void main(){ vB = aBary; vD = normalize(position); vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `precision highp float; varying vec3 vB, vD, vW; uniform vec4 uHits[8]; uniform float uTime;
    void main(){ vec3 E = normalize(cameraPosition - vW), D = normalize(vD);
      float f = pow(1.0 - abs(dot(D, E)), 3.5);                           // Fresnel rim
      vec3 a = smoothstep(vec3(0.0), fwidth(vB) * 1.4, vB);
      float edge = 1.0 - min(a.x, min(a.y, a.z)), wave = 0.0;
      for (int i = 0; i < 8; i++) {
        float age = uTime - uHits[i].w;
        if (age < 0.0 || age > 1.6) continue;
        float ang = acos(clamp(dot(D, uHits[i].xyz), -1.0, 1.0)), k = 1.0 - age / 1.6;
        float u = (ang - age * 0.75) * 11.0;
        wave += k * exp(-u * u) + k * k * exp(-ang * ang * 26.0);
      }
      float I = f * 0.28 + edge * (0.035 + f * 0.25) + wave * (0.25 + 1.9 * edge);
      gl_FragColor = vec4(mix(vec3(0.12, 0.5, 1.0), vec3(0.5, 0.95, 1.3), clamp(wave, 0.0, 1.0)) * I, I); }` }));
  shield.scale.setScalar(shieldR); shield.renderOrder = 4; parent.add(shield);

  let head = 0;
  return {
    /** Start a ripple at a unit direction from the station centre. */
    hit(x, y, z) { hits[head].set(x, y, z, uTime.value); head = (head + 1) % hits.length; },
    reset() { hits.forEach((h) => { h.w = -99; }); },
    show(v) { root.visible = shield.visible = v; },
    update(t) {
      uTime.value = t;
      root.rotation.z = 0.28; ring.rotation.y = t * 0.22; mast.rotation.y = t * 0.6;
      wings.forEach((w) => { w.rotation.x = 0.5 + 0.35 * Math.sin(t * 0.2); });
      beacons.forEach((b, i) => b.material.color.setRGB(Math.sin(t * 4 + i) > 0.5 ? 5 : 0.25, 0.02, 0.02));
    },
  };
}
