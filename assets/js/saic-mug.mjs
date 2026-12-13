const root = document.querySelector('[data-saic-mug]');
const stage = root.querySelector('[data-mug-stage]');
const canvas = root.querySelector('[data-mug-canvas]');
const poster = root.querySelector('[data-mug-poster]');
const status = root.querySelector('[data-mug-status]');
const controls = root.querySelector('[data-mug-controls]');
const color = root.querySelector('[data-mug-color]');
const size = root.querySelector('[data-mug-size]');
const angle = root.querySelector('[data-mug-angle]');
const catChoice = root.querySelector('[data-mug-cat]');
const viewButtons = [...root.querySelectorAll('[data-mug-view]')];

async function startPreview() {
  status.textContent = '正在载入马克杯…';
  // The pinned CDN engine is requested only when this component approaches view.
  const [THREE, { createMug }] = await Promise.all([
    import('https://cdn.jsdelivr.net/npm/three@0.187.0/+esm'),
    import(`./saic-mug-geometry.mjs${new URL(import.meta.url).search}`),
  ]);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 40);
  const target = new THREE.Vector3(0.3, 1.55, 0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb5aa9a, 2.3));
  const key = new THREE.DirectionalLight(0xffffff, 3.2);
  key.position.set(-3, 8, 5);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -5, right: 5, top: 6, bottom: -4, near: 0.1, far: 20 });
  key.shadow.normalBias = 0.025;
  key.shadow.radius = 4;
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 1.3);
  fill.position.set(4, 4, -3);
  scene.add(fill);

  const loader = new THREE.TextureLoader();
  async function loadTexture(url) {
    const texture = await loader.loadAsync(url);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return texture;
  }

  let outerTexture, catTexture;
  try {
    [outerTexture, catTexture] = await Promise.all([
      loadTexture(poster.src), loadTexture(catChoice.value),
    ]);
  } catch (error) {
    renderer.dispose();
    throw error;
  }
  const mug = createMug(THREE, outerTexture, catTexture);
  mug.group.traverse(mesh => { if (mesh.isMesh) { mesh.castShadow = true; mesh.receiveShadow = true; } });
  scene.add(mug.group);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShadowMaterial({ opacity: 0.08 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.085;
  ground.receiveShadow = true;
  scene.add(ground);

  let frame = 0;
  function render() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      renderer.render(scene, camera);
    });
  }

  let yaw = 0, elevation = 0.3, distance = 7.3;
  function updateCamera() {
    camera.position.set(
      target.x + distance * Math.cos(elevation) * Math.sin(yaw),
      target.y + distance * Math.sin(elevation),
      target.z + distance * Math.cos(elevation) * Math.cos(yaw),
    );
    camera.lookAt(target);
    render();
  }
  function setView(view) {
    yaw = 0;
    elevation = view === 'inside' ? 1.48 : 0.3;
    distance = view === 'inside' ? 6.8 : 7.3;
    viewButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mugView === view)));
    updateCamera();
  }
  function moveView(deltaYaw, deltaElevation, deltaDistance = 0) {
    yaw += deltaYaw;
    elevation = Math.max(-0.25, Math.min(1.48, elevation + deltaElevation));
    distance = Math.max(4.8, Math.min(11, distance + deltaDistance));
    viewButtons.forEach(button => button.setAttribute('aria-pressed', 'false'));
    updateCamera();
  }
  viewButtons.forEach(button => button.addEventListener('click', () => setView(button.dataset.mugView)));

  function updatePrint() {
    mug.setPrint(Number(size.value), Number(angle.value));
    root.querySelector('[data-mug-size-value]').textContent = `${size.value}%`;
    root.querySelector('[data-mug-angle-value]').textContent = `${angle.value}°`;
    root.querySelector('[data-mug-margin]').textContent = `上下各留 ${(100 - Number(size.value)) / 2}% 杯身高度。`;
    render();
  }
  function updateColor() {
    mug.setColor(color.value);
    root.querySelector('[data-mug-color-value]').textContent = color.value.toUpperCase();
    render();
  }
  color.addEventListener('input', updateColor);
  size.addEventListener('input', updatePrint);
  angle.addEventListener('input', updatePrint);

  let catRequest = 0, loadedCat = catChoice.value;
  catChoice.addEventListener('change', async () => {
    const request = ++catRequest;
    const chosen = catChoice.value;
    status.textContent = '正在更换杯内图案…';
    try {
      const texture = await loadTexture(chosen);
      if (request !== catRequest) { texture.dispose(); return; }
      mug.setCat(texture);
      catTexture.dispose();
      catTexture = texture;
      loadedCat = chosen;
      status.textContent = '';
      render();
    } catch {
      if (request !== catRequest) return;
      catChoice.value = loadedCat;
      status.textContent = '猫咪图片未能载入，请再选一次。';
    }
  });

  let drag;
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    canvas.focus({ preventScroll: true });
    canvas.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    canvas.classList.add('is-dragging');
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag || drag.id !== event.pointerId) return;
    moveView(-(event.clientX - drag.x) * 0.008, (event.clientY - drag.y) * 0.006);
    drag.x = event.clientX;
    drag.y = event.clientY;
  });
  function stopDrag(event) {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    canvas.classList.remove('is-dragging');
  }
  canvas.addEventListener('pointerup', stopDrag);
  canvas.addEventListener('pointercancel', stopDrag);
  canvas.addEventListener('lostpointercapture', stopDrag);
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    moveView(0, 0, Math.sign(event.deltaY) * 0.35);
  }, { passive: false });
  canvas.addEventListener('keydown', event => {
    const actions = {
      ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0],
      ArrowUp: [0, 0.09], ArrowDown: [0, -0.09],
      '+': [0, 0, -0.4], '=': [0, 0, -0.4], '-': [0, 0, 0.4],
    };
    if (event.key === 'Home') { event.preventDefault(); setView('body'); }
    else if (actions[event.key]) { event.preventDefault(); moveView(...actions[event.key]); }
  });

  const resize = new ResizeObserver(() => {
    const { width, height } = stage.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    render();
  });
  resize.observe(stage);
  updateColor();
  updatePrint();
  setView('body');
  canvas.hidden = false;
  poster.hidden = true;
  controls.disabled = false;
  viewButtons.forEach(button => { button.disabled = false; });
  status.textContent = '';

  window.addEventListener('pagehide', event => {
    if (event.persisted) return;
    resize.disconnect();
    cancelAnimationFrame(frame);
    mug.dispose();
    ground.geometry.dispose();
    ground.material.dispose();
    outerTexture.dispose();
    catTexture.dispose();
    renderer.dispose();
  });
}

const observer = new IntersectionObserver(entries => {
  if (!entries.some(entry => entry.isIntersecting)) return;
  observer.disconnect();
  startPreview().catch(error => {
    status.textContent = '3D 预览暂时无法载入，请刷新页面或换一个浏览器重试。';
    console.warn('SAIC mug preview could not load.', error);
  });
}, { rootMargin: '200px' });
observer.observe(root);
