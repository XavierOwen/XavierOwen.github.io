export const MUG_BODY_HEIGHT = 3.2;
export const MUG_OUTER_RADIUS = 1.2;

const PRINT_RADIUS = MUG_OUTER_RADIUS + 0.004;
const INITIAL_PRINT_PERCENT = 86;
const CAT_MAX_SIDE = 1.4;
const BASE_Y = -0.018;

export function artworkPlacement(percent, aspect) {
  const height = MUG_BODY_HEIGHT * percent / 100;
  const width = height * aspect;
  const thetaLength = width / PRINT_RADIUS;

  return {
    height,
    width,
    y: MUG_BODY_HEIGHT / 2,
    thetaStart: -thetaLength / 2,
    thetaLength,
  };
}

// Size the wordmark by its share of the circumference, preserving its aspect
// ratio and the original gap above the foot across the whole slider range.
export function wordmarkPlacement(percent, aspect) {
  const thetaLength = 2 * Math.PI * percent / 100;
  const width = PRINT_RADIUS * thetaLength;
  const height = width / aspect;
  return { width, height, y: 0.02 * MUG_BODY_HEIGHT + height / 2, thetaStart: -thetaLength / 2, thetaLength };
}

function ceramicProfile(THREE) {
  return [
    new THREE.Vector2(0, BASE_Y),
    new THREE.Vector2(1.01, BASE_Y),
    new THREE.Vector2(1.035, -0.027),
    new THREE.Vector2(1.05, -0.052),
    new THREE.Vector2(1.063, -0.06),
    new THREE.Vector2(1.08, -0.06),
    new THREE.Vector2(1.14, -0.05),
    new THREE.Vector2(1.185, -0.025),
    new THREE.Vector2(MUG_OUTER_RADIUS, 0),
    new THREE.Vector2(MUG_OUTER_RADIUS, MUG_BODY_HEIGHT),
    new THREE.Vector2(1.198, 3.225),
    new THREE.Vector2(1.187, 3.245),
    new THREE.Vector2(1.16, 3.25),
    new THREE.Vector2(1.12, 3.25),
    new THREE.Vector2(1.075, 3.245),
    new THREE.Vector2(1.045, 3.225),
    new THREE.Vector2(1.027, 3.19),
    new THREE.Vector2(1.027, 0.21),
    new THREE.Vector2(1.015, 0.17),
    new THREE.Vector2(0.98, 0.145),
    new THREE.Vector2(0, 0.145),
  ];
}

function textureAspect(texture) {
  const image = texture?.image;
  const width = image?.naturalWidth || image?.videoWidth || image?.width;
  const height = image?.naturalHeight || image?.videoHeight || image?.height;
  return width > 0 && height > 0 ? width / height : 1;
}

function catPlaneSize(texture) {
  const aspect = textureAspect(texture);
  return aspect >= 1
    ? [CAT_MAX_SIDE, CAT_MAX_SIDE / aspect]
    : [CAT_MAX_SIDE * aspect, CAT_MAX_SIDE];
}

export function createMug(THREE, { pink, outerTexture, catTexture, baseTexture }) {
  const group = new THREE.Group();
  const ceramic = new THREE.MeshStandardMaterial({
    color: pink ? 0x000000 : 0xffffff,
    roughness: pink ? 0.28 : 0.34,
    metalness: 0,
  });

  const bodyGeometry = new THREE.LatheGeometry(ceramicProfile(THREE), 128);
  const body = new THREE.Mesh(bodyGeometry, ceramic);
  body.name = 'mug-body';
  group.add(body);

  const handleCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(1.08, 2.62, 0),
    new THREE.Vector3(1.37, 2.73, 0),
    new THREE.Vector3(1.83, 2.57, 0),
    new THREE.Vector3(2.05, 2.2, 0),
    new THREE.Vector3(2.1, 1.6, 0),
    new THREE.Vector3(2.05, 1.0, 0),
    new THREE.Vector3(1.83, 0.63, 0),
    new THREE.Vector3(1.37, 0.47, 0),
    new THREE.Vector3(1.08, 0.58, 0),
  ]);
  const handleGeometry = new THREE.TubeGeometry(handleCurve, 64, 0.12, 16, false);
  const handle = new THREE.Mesh(handleGeometry, ceramic);
  handle.name = 'mug-handle';
  group.add(handle);

  const printMaterial = new THREE.MeshBasicMaterial({
    map: outerTexture,
    toneMapped: !pink,
    color: 0xffffff,
    transparent: true,
    side: THREE.DoubleSide,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const print = new THREE.Mesh(new THREE.BufferGeometry(), printMaterial);
  print.name = 'mug-print';
  group.add(print);

  // Local X runs from the cup's centre to the handle. Turn the printed face
  // down around X so Gospel reads toward the handle when viewed from below.
  const baseWidth = pink ? 1.8 : 2.06;
  const base = new THREE.Mesh(
    new THREE.PlaneGeometry(baseWidth, baseWidth / textureAspect(baseTexture)),
    new THREE.MeshBasicMaterial({ map: baseTexture, transparent: true, depthWrite: false, toneMapped: false }),
  );
  base.name = 'mug-exterior-base';
  base.rotation.x = Math.PI / 2;
  base.position.y = BASE_Y - 0.002;
  group.add(base);

  let cat;
  if (catTexture) {
    const catMaterial = printMaterial.clone();
    catMaterial.map = catTexture;
    cat = new THREE.Mesh(new THREE.PlaneGeometry(...catPlaneSize(catTexture)), catMaterial);
    cat.name = 'mug-interior-cat';
    cat.rotation.x = -Math.PI / 2;
    cat.position.y = 0.153;
    group.add(cat);
  }

  const placementFor = pink ? wordmarkPlacement : artworkPlacement;
  let currentSize;
  const setPrint = (percent, angleDeg = 0) => {
    print.rotation.y = angleDeg * Math.PI / 180;
    if (currentSize === percent) return;
    currentSize = percent;
    const placement = placementFor(percent, textureAspect(outerTexture));
    print.geometry.dispose();
    print.geometry = new THREE.CylinderGeometry(
      PRINT_RADIUS,
      PRINT_RADIUS,
      placement.height,
      128,
      1,
      true,
      placement.thetaStart,
      placement.thetaLength,
    );
    print.position.y = placement.y;
  };

  const setCat = (texture) => {
    const [width, height] = catPlaneSize(texture);
    cat.geometry.dispose();
    cat.geometry = new THREE.PlaneGeometry(width, height);
    cat.material.map = texture;
  };

  setPrint(pink ? 40 : INITIAL_PRINT_PERCENT);

  return {
    group,
    ceramic,
    print,
    cat,
    setPrint,
    setBaseSize(percent) {
      base.scale.setScalar(percent / 100);
    },
    setColor(hex) {
      ceramic.color.set(hex);
      const { r, g, b } = ceramic.color;
      const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      base.material.color.setHex(luminance > 0.18 ? 0x191919 : 0xffffff);
    },
    setCat,
    dispose() {
      bodyGeometry.dispose();
      handleGeometry.dispose();
      print.geometry.dispose();
      cat?.geometry.dispose();
      base.geometry.dispose();
      ceramic.dispose();
      printMaterial.dispose();
      cat?.material.dispose();
      base.material.dispose();
    },
  };
}
