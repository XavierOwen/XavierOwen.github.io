export const MUG_BODY_HEIGHT = 3.2;
export const MUG_OUTER_RADIUS = 1.2;

const PRINT_RADIUS = MUG_OUTER_RADIUS + 0.004;
const INITIAL_PRINT_PERCENT = 86;
const CAT_MAX_SIDE = 1.4;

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

function ceramicProfile(THREE) {
  return [
    new THREE.Vector2(0, -0.06),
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

export function createMug(THREE, outerTexture, catTexture) {
  const group = new THREE.Group();
  const ceramic = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.34,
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
    map: outerTexture || null,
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

  const catMaterial = new THREE.MeshBasicMaterial({
    map: catTexture || null,
    color: 0xffffff,
    transparent: true,
    side: THREE.DoubleSide,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const [catWidth, catHeight] = catPlaneSize(catTexture);
  const cat = new THREE.Mesh(new THREE.PlaneGeometry(catWidth, catHeight), catMaterial);
  cat.name = 'mug-interior-cat';
  cat.rotation.x = -Math.PI / 2;
  cat.position.y = 0.153;
  group.add(cat);

  const setPrint = (percent, angleDeg = 0) => {
    const placement = artworkPlacement(percent, textureAspect(outerTexture));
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
    print.rotation.y = angleDeg * Math.PI / 180;
  };

  const setCat = (texture) => {
    const [width, height] = catPlaneSize(texture);
    cat.geometry.dispose();
    cat.geometry = new THREE.PlaneGeometry(width, height);
    catMaterial.map = texture || null;
    catMaterial.needsUpdate = true;
  };

  setPrint(INITIAL_PRINT_PERCENT, 0);

  return {
    group,
    ceramic,
    print,
    cat,
    setPrint,
    setColor(hex) {
      ceramic.color.set(hex);
    },
    setCat,
    dispose() {
      bodyGeometry.dispose();
      handleGeometry.dispose();
      print.geometry.dispose();
      cat.geometry.dispose();
      ceramic.dispose();
      printMaterial.dispose();
      catMaterial.dispose();
    },
  };
}
