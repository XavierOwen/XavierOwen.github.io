// One inch is 0.16 scene units. Only the 20 × 14 × 6 inch body carries artwork.
const W = 3.2, H = 2.24, D = 0.96;
const { sin, cos, PI } = Math;
const halfWidth = v => W * (0.423 + 0.077 * v);
const rim = u => 0.05 * cos(2 * PI * u) + 0.014 * sin(5 * PI * u);

export async function createTote(THREE, root, render) {
  const group = new THREE.Group();
  const controls = root.querySelector('[data-tote-controls]');
  const scale = controls.querySelector('input[type=range]');
  const details = root.querySelector('#saic-tote-design');
  const status = root.querySelector('[data-mug-status]');
  const loader = new THREE.ImageLoader();
  const fabric = new THREE.MeshStandardMaterial({ color: 0xe7d4ae, roughness: 1, side: THREE.DoubleSide });
  const binding = new THREE.MeshStandardMaterial({ color: 0xd3b98c, roughness: 0.9, side: THREE.DoubleSide });
  const thread = new THREE.MeshStandardMaterial({ color: 0xffedc9, roughness: 1 });
  const canvas = (width, height) => {
    const el = document.createElement('canvas');
    el.width = width;
    el.height = height;
    return el.getContext('2d');
  };
  const weave = canvas(128, 128);
  const pixels = weave.createImageData(128, 128);
  for (let y = 0; y < 128; y++) {
    for (let x = 0; x < 128; x++) {
      const value = 192 + (x % 4 < 2 ? 15 : -15) + (y % 4 < 2 ? 10 : -10) + 50 * Math.random();
      pixels.data.set([value, value, value, 255], (y * 128 + x) * 4);
    }
  }
  weave.putImageData(pixels, 0, 0);
  const grain = new THREE.CanvasTexture(weave.canvas);
  grain.wrapS = grain.wrapT = THREE.RepeatWrapping;
  grain.repeat.set(10, 7);
  fabric.bumpMap = binding.bumpMap = grain;
  fabric.bumpScale = binding.bumpScale = 0.003;

  function add(geometry, material) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  }
  function panel(columns, rows, position, material) {
    const geometry = new THREE.PlaneGeometry(1, 1, columns, rows);
    const { position: points, uv } = geometry.attributes;
    for (let i = 0; i < points.count; i++) {
      const p = position(uv.getX(i), uv.getY(i));
      points.setXYZ(i, p.x, p.y, p.z);
    }
    geometry.computeVertexNormals();
    return add(geometry, material);
  }
  function seam(path, radius, material) {
    const points = Array.from({ length: 65 }, (_, i) => path(i / 64));
    add(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points), 72, radius, 6), material);
  }

  // Both prints share the cloth's UVs so they follow the folds from any angle.
  const front = canvas(1600, 1120), back = canvas(1600, 1120);
  const inks = [front, back].map(ctx => {
    const texture = new THREE.CanvasTexture(ctx.canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    return texture;
  });
  function face(x, v, side) {
    const fold = 0.04 * sin(10 * x + v * 1.8) * sin(PI * v)
      + 0.04 * sin(20 * x - 3 * v) * x ** 4 * sin(PI * v)
      + 0.025 * sin(4 * x + side) * v;
    const depth = D / 2 - 0.19 * v ** 2 - 0.09 * x ** 6 + fold;
    return new THREE.Vector3(x * halfWidth(v), H * v + rim((x + 1) / 2) * v ** 4, side * depth);
  }

  for (const side of [1, -1]) {
    const material = fabric.clone();
    material.color.set(0xffffff);
    material.map = inks[side === 1 ? 0 : 1];
    panel(80, 40, (u, v) => face(side * (2 * u - 1), v, side), material);
    seam(u => face(2 * u - 1, 1, side), 0.016, binding);
    seam(v => face(side, v, 1), 0.011, binding);
    seam(v => face(side, v, -1), 0.011, binding);
    // The pleat folds in at the mouth, while the bottom gusset stays open.
    panel(24, 40, (u, v) => {
      const p = face(side, v, 1).lerp(face(side, v, -1), u);
      p.x -= side * (0.025 + 0.20 * v) * (1 - Math.abs(2 * u - 1));
      p.y -= 0.04 * sin(PI * u) * v;
      return p;
    }, fabric);

    const handle = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.708, H - 0.22, side * 0.397),
      new THREE.Vector3(-0.736, H + 0.04, side * 0.32),
      new THREE.Vector3(-0.65, H + 1.17, side * 0.23),
      new THREE.Vector3(-0.43, H + 1.58, side * 0.17),
      new THREE.Vector3(0, H + 1.76, side * 0.15),
      new THREE.Vector3(0.43, H + 1.58, side * 0.17),
      new THREE.Vector3(0.65, H + 1.17, side * 0.23),
      new THREE.Vector3(0.736, H + 0.04, side * 0.32),
      new THREE.Vector3(0.708, H - 0.22, side * 0.397),
    ]);
    // Narrow woven straps with raised, stitched edges and a slight inward twist.
    function strap(t, across) {
      const p = handle.getPoint(t), tangent = handle.getTangent(t);
      const twist = 0.38 * sin(PI * t);
      p.x += across * tangent.y * cos(twist);
      p.y -= across * tangent.x * cos(twist);
      p.z += side * (across * sin(twist) + 0.009 * cos(PI * across / 0.18));
      return p;
    }
    panel(10, 96, (u, v) => strap(v, (u - 0.5) * 0.19), binding);
    for (const edge of [-1, 1]) {
      seam(t => strap(t, edge * 0.095), 0.012, binding);
      seam(t => strap(t, edge * 0.073), 0.004, thread);
    }
  }
  panel(80, 16, (u, v) => {
    const x = 2 * u - 1;
    const p = face(x, 0, 1).lerp(face(x, 0, -1), v);
    p.x -= x * 0.025 * (1 - Math.abs(2 * v - 1));
    return p;
  }, fabric);

  function paint(ctx, image, width, height) {
    const { width: w, height: h } = ctx.canvas;
    ctx.fillStyle = '#efdfbd';
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(image, (w - width) / 2, (h - height) / 2, width, height);
    ctx.globalAlpha = 0.13;
    ctx.globalCompositeOperation = 'multiply';
    ctx.fillStyle = ctx.createPattern(weave.canvas, 'repeat');
    ctx.fillRect(0, 0, w, h);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#decaa4';
    ctx.fillRect(0, 0, w, 64);
    ctx.fillRect(0, h - 68, w, 68);
    ctx.strokeStyle = '#b59b73';
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 5]);
    for (const y of [12, 52, h - 57, h - 12]) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    for (const x of [432, 1168]) {
      ctx.strokeRect(x - 48, 17, 96, 100);
      ctx.beginPath();
      ctx.moveTo(x - 48, 17); ctx.lineTo(x + 48, 117);
      ctx.moveTo(x + 48, 17); ctx.lineTo(x - 48, 117);
      ctx.stroke();
    }
  }

  let cat, selected, request = 0;
  function resizeCat() {
    // In the shared 1024 px SAIC artwork the cat occupies 964 px vertically.
    const height = front.canvas.height * Number(scale.value) / 100 * (1024 / 964);
    paint(front, cat, height * cat.naturalWidth / cat.naturalHeight, height);
    inks[0].needsUpdate = true;
    controls.querySelector('output').textContent = scale.value + '%';
    render();
  }
  async function changeDesign(choice) {
    const id = ++request;
    const [nextCat, verse] = await Promise.all([
      loader.loadAsync(choice.nextElementSibling.querySelector('img').src),
      loader.loadAsync(choice.dataset.verseSrc),
    ]);
    if (id !== request) return;
    selected = choice;
    cat = nextCat;
    resizeCat();
    const width = back.canvas.width * 0.89;
    paint(back, verse, width, width * verse.naturalHeight / verse.naturalWidth);
    inks[1].needsUpdate = true;
    details.querySelector('strong').textContent = choice.getAttribute('aria-label');
    details.querySelector('p').textContent = choice.dataset.verse;
    details.querySelector('span').textContent = '——' + choice.dataset.reference;
    status.textContent = '';
    render();
  }
  await changeDesign(controls.querySelector('input:checked'));
  controls.addEventListener('change', event => {
    const choice = event.target;
    if (choice.type !== 'radio') return;
    changeDesign(choice).catch(() => {
      if (!choice.checked) return;
      selected.checked = true;
      status.textContent = '图案未能载入，请重新选择。';
    });
  });
  scale.addEventListener('input', resizeCat);
  controls.disabled = false;
  return {
    group,
    dispose() {
      ++request;
      group.children.forEach(mesh => mesh.geometry.dispose());
      new Set(group.children.map(mesh => mesh.material)).forEach(material => material.dispose());
      [...inks, grain].forEach(texture => texture.dispose());
    },
  };
}
