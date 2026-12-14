async function startPreview(root) {
  const isTote = root.hasAttribute('data-saic-tote');
  const pink = root.dataset.saicMug === 'pink';
  const stage = root.querySelector('[data-mug-stage]');
  const canvas = root.querySelector('[data-mug-canvas]');
  const poster = root.querySelector('[data-mug-poster]');
  const status = root.querySelector('[data-mug-status]');
  const controls = root.querySelector('[data-mug-controls]');
  const catGrid = controls?.querySelector('.saic-cats');
  let loadedCat = catGrid?.querySelector('input:checked');
  const viewButtons = [...root.querySelectorAll('[data-mug-view]')];

  status.textContent = '正在载入模型…';
  // The pinned CDN engine is requested only when this component approaches view.
  const [THREE, model] = await Promise.all([
    import('https://cdn.jsdelivr.net/npm/three@0.187.0/+esm'),
    import(`./${isTote ? 'saic-tote' : 'saic-mug-geometry'}.mjs${new URL(import.meta.url).search}`),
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
  const target = isTote ? new THREE.Vector3(0, 1.96, 0) : new THREE.Vector3(0.36, 1.55, 0);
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
  const bounce = new THREE.DirectionalLight(0xffffff, 1.1);
  bounce.position.set(-1, -5, 1);
  scene.add(bounce);

  // Reflected light describes the curved wall of the glazed finish. These
  // studio panels are visible only in reflections, never in the background.
  if (pink) {
    const studio = document.createElement('canvas');
    studio.width = 512;
    studio.height = 256;
    const light = studio.getContext('2d');
    light.fillStyle = '#101010';
    light.fillRect(0, 0, 512, 256);
    light.fillStyle = '#ffffff';
    light.fillRect(34, 44, 54, 164);
    light.fillRect(290, 54, 18, 156);
    light.fillStyle = '#bcbcbc';
    light.fillRect(146, 12, 230, 58);
    scene.environment = new THREE.CanvasTexture(studio);
    scene.environment.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment.colorSpace = THREE.SRGBColorSpace;
  }

  const loader = new THREE.TextureLoader();
  async function loadTexture(url) {
    const texture = await loader.loadAsync(url);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    return texture;
  }

  let outerTexture, baseTexture, catTexture, object;
  let frame = 0;
  try {
    if (isTote) {
      object = await model.createTote(THREE, root, render);
    } else {
      [outerTexture, baseTexture, catTexture] = await Promise.all([
        loadTexture(poster.src), loadTexture(root.dataset.mugBase),
        loadTexture(loadedCat.value),
      ]);
      object = model.createMug(THREE, { pink, outerTexture, baseTexture, catTexture });
      object.group.traverse(mesh => {
        if (mesh.material === object.ceramic) { mesh.castShadow = true; mesh.receiveShadow = true; }
      });
    }
  } catch (error) {
    renderer.dispose();
    throw error;
  }
  scene.add(object.group);
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), new THREE.ShadowMaterial({ opacity: 0.08 }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.085;
  ground.receiveShadow = true;
  scene.add(ground);

  function render() {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      renderer.render(scene, camera);
    });
  }

  let yaw = 0, elevation = 0.3, distance = 7.3;
  const pole = Math.PI / 2;
  function updateCamera() {
    ground.visible = elevation > 0;
    camera.position.set(
      target.x + distance * Math.cos(elevation) * Math.sin(yaw),
      target.y + distance * Math.sin(elevation),
      target.z + distance * Math.cos(elevation) * Math.cos(yaw),
    );
    // Keep yaw meaningful even when looking straight up at the base.
    camera.up.set(-Math.sin(elevation) * Math.sin(yaw), Math.cos(elevation), -Math.sin(elevation) * Math.cos(yaw));
    camera.lookAt(target);
    render();
  }
  function setView(view) {
    if (isTote) {
      yaw = view === 'back' ? Math.PI : 0;
      elevation = 0.09;
      distance = 7.4;
    } else {
      yaw = 0;
      elevation = view === 'inside' ? 1.48 : view === 'base' ? -pole : 0.3;
      distance = view === 'body' ? 7.3 : 6.8;
    }
    viewButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.mugView === view)));
    updateCamera();
  }
  function moveView(deltaYaw, deltaElevation, deltaDistance = 0) {
    yaw += deltaYaw;
    elevation = Math.max(-pole, Math.min(pole, elevation + deltaElevation));
    distance = Math.max(4.8, Math.min(11, distance + deltaDistance));
    viewButtons.forEach(button => button.setAttribute('aria-pressed', 'false'));
    updateCamera();
  }
  viewButtons.forEach(button => button.addEventListener('click', () => setView(button.dataset.mugView)));

  if (controls) {
    const color = root.querySelector('[data-mug-color]');
    const size = root.querySelector('[data-mug-size]');
    const angle = root.querySelector('[data-mug-angle]');
    const sizeText = controls.querySelector('[data-mug-size-value]');
    const angleText = controls.querySelector('[data-mug-angle-value]');
    const margin = controls.querySelector('[data-mug-margin]');
    const colorText = controls.querySelector('[data-mug-color-value]');
    const baseSize = controls.querySelector('[data-mug-base-size]');

    if (baseSize) {
      const baseSizeText = controls.querySelector('[data-mug-base-size-value]');
      function updateBaseSize() {
        object.setBaseSize(Number(baseSize.value));
        baseSizeText.textContent = `${baseSize.value}%`;
        baseSize.setAttribute('aria-valuetext', baseSizeText.textContent);
      }
      updateBaseSize();
      baseSize.addEventListener('input', () => {
        updateBaseSize();
        setView('base');
      });
    }

    function updatePrint() {
      object.setPrint(Number(size.value), Number(angle.value));
      sizeText.textContent = pink ? `杯周 ${size.value}%` : `${size.value}%`;
      size.setAttribute('aria-valuetext', sizeText.textContent);
      angleText.textContent = `${angle.value}°`;
      if (margin) margin.textContent = `上下各留 ${(100 - Number(size.value)) / 2}%。`;
      render();
    }
    function updateColor() {
      object.setColor(color.value);
      colorText.textContent = color.value.toUpperCase();
      render();
    }
    color?.addEventListener('input', updateColor);
    for (const slider of [size, angle]) {
      slider.addEventListener('input', () => {
        if (Math.abs(elevation) > 1.15) setView('body');
        updatePrint();
      });
    }

    let catRequest = 0;
    catGrid.addEventListener('click', event => {
      if (event.target === loadedCat) setView('inside');
    });
    catGrid.addEventListener('change', async event => {
      const request = ++catRequest;
      const chosen = event.target;
      status.textContent = '正在更换杯内图案…';
      try {
        const texture = await loadTexture(chosen.value);
        if (request !== catRequest) { texture.dispose(); return; }
        object.setCat(texture);
        catTexture.dispose();
        catTexture = texture;
        loadedCat = chosen;
        setView('inside');
        status.textContent = '';
        render();
      } catch {
        if (request !== catRequest) return;
        loadedCat.checked = true;
        status.textContent = '猫咪图片未能载入，请再选一次。';
      }
    });
    if (color) updateColor();
    updatePrint();
    controls.disabled = false;
  }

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
    moveView(-(event.clientX - drag.x) * 0.008, (event.clientY - drag.y) * Math.PI / canvas.clientHeight);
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
    if (event.key === 'Home') { event.preventDefault(); setView(isTote ? 'front' : 'body'); }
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
  setView(isTote ? 'front' : 'body');
  canvas.hidden = false;
  poster.hidden = true;
  viewButtons.forEach(button => { button.disabled = false; });
  status.textContent = '';
  enableLargePreview(root);

  window.addEventListener('pagehide', event => {
    if (event.persisted) return;
    resize.disconnect();
    cancelAnimationFrame(frame);
    object.dispose();
    ground.geometry.dispose();
    ground.material.dispose();
    outerTexture?.dispose();
    baseTexture?.dispose();
    catTexture?.dispose();
    scene.environment?.dispose();
    renderer.dispose();
  });
}

// Reuse the live canvas and form so enlarging a model never resets its state.
function enableLargePreview(root) {
  const preview = root.querySelector('.saic-mug__preview');
  const button = preview.querySelector('[data-model-zoom]');
  const dialog = document.createElement('dialog');
  dialog.className = 'saic-dialog';
  dialog.setAttribute('aria-labelledby', root.getAttribute('aria-labelledby'));
  root.append(dialog);
  button.disabled = false;
  function label(text) {
    button.title = text;
    button.setAttribute('aria-label', text);
  }
  button.addEventListener('click', () => {
    if (dialog.open) {
      dialog.close();
      return;
    }
    root.style.minHeight = root.offsetHeight + 'px';
    dialog.append(preview);
    label('关闭放大预览');
    dialog.showModal();
    dialog.scrollTop = 0;
    button.focus({ preventScroll: true });
  });
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => {
    dialog.before(preview);
    root.style.minHeight = '';
    label('放大模型');
    button.focus({ preventScroll: true });
  });
}

const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    const root = entry.target;
    observer.unobserve(root);
    startPreview(root).catch(error => {
      root.querySelector('[data-mug-status]').textContent = '3D 预览暂时无法载入，请刷新页面或换一个浏览器重试。';
      console.warn('SAIC 3D preview could not load.', error);
    });
  }
}, { rootMargin: '200px' });
document.querySelectorAll('[data-saic-mug], [data-saic-tote]').forEach(root => observer.observe(root));
