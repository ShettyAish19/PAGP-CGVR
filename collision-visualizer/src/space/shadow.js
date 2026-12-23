import * as THREE from 'three';

/* =====================================================================
   HAND-WRITTEN SHADOW MAPPING (two passes)
   Pass 1: draw every rock from the sun with an orthographic camera and
           keep only the depth buffer (the shadow map).
   Pass 2: in the normal render, transform each pixel into sun space and
           compare its depth with the map; 3x3 PCF softens the edge.
   Casters are NOT view-culled: an off-screen rock can still cast a
   shadow into the picture.
   ===================================================================== */
export const SHADOW_GLSL = /* glsl */ `
uniform sampler2D uShadowMap; uniform mat4 uShadowM; uniform float uShadowOn, uShadowBias;
float shadowAt(vec3 P, vec3 N) {
  if (uShadowOn < 0.5) return 1.0;
  vec4 c = uShadowM * vec4(P + N * uShadowBias, 1.0);
  vec3 q = c.xyz * 0.5 + 0.5;
  if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0 || q.z > 1.0) return 1.0;
  float s = 0.0;
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
    s += step(q.z - 0.0012, textureLod(uShadowMap, q.xy + vec2(float(i), float(j)) / 2048.0, 0.0).r);
  return s / 9.0;
}`;

export function createShadowMap(casterGeometry, max) {
  const rt = new THREE.WebGLRenderTarget(2048, 2048, { depthTexture: new THREE.DepthTexture(2048, 2048) });
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10), scene = new THREE.Scene();
  const mat = new THREE.MeshBasicMaterial({ colorWrite: false });
  const rocks = new THREE.InstancedMesh(casterGeometry, mat, max);
  rocks.frustumCulled = false;
  rocks.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const planet = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), mat);
  scene.add(rocks, planet);
  const uniforms = {
    uShadowMap: { value: rt.depthTexture }, uShadowM: { value: new THREE.Matrix4() },
    uShadowOn: { value: 1 }, uShadowBias: { value: 0.03 },
  };
  return {
    rocks, planet, uniforms,
    render(renderer, lightDir, half) {
      const s = half * 1.5;                              // sun camera covers the whole field
      cam.left = cam.bottom = -s; cam.right = cam.top = s; cam.near = 0.1; cam.far = s * 4;
      cam.position.copy(lightDir).multiplyScalar(s * 2);
      cam.lookAt(0, 0, 0); cam.updateProjectionMatrix(); cam.updateMatrixWorld();
      uniforms.uShadowM.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
      uniforms.uShadowBias.value = s * 0.002;
      renderer.setRenderTarget(rt); renderer.clear(); renderer.render(scene, cam); renderer.setRenderTarget(null);
    },
  };
}
