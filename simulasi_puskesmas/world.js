/* Builds the puskesmas and moves things in it. Knows nothing about agents or playback. */
(function () {
  "use strict";

  const AISLE_Z = 2.4; // everyone walks along this corridor, so nobody crosses a desk
  const STAFF_AISLE_Z = -5.3; // behind the counter, in front of the back desks
  const GATE_X = 2.4;         // opening in the counter
  const WALK_SPEED = 5.2;
  const COURIER_SPEED = 8;
  const AMBULANCE_SPEED = 9;
  const AMBULANCE_STOP = 4.8;
  const AMBULANCE_GONE = 30;

  const TONES = { merah: 0xe5484d, kuning: 0xf2b134, hijau: 0x3fa66b, oranye: 0xf0803c, netral: 0xe05672 };
  const COLORS = {
    floor: "#EFE5D8", grout: "#DCCFBF", wall: 0xf6efe6, band: 0x5b9a88, trim: 0x3d6f62,
    wood: 0xc79a6b, woodDark: 0x8d6442, steel: 0x6b7280, dark: 0x2a2228, white: 0xffffff,
    leaf: 0x4f8f5b, pot: 0xb8674a, skin: 0xd9a57c, plum: 0x8e3350, rose: 0xe58aa0, uniform: 0xf7fafa, navy: 0x2f4468,
  };

  // desk: where the furniture is; spot: where the mother stands for it (front desks only).
  const STATIONS = {
    screening:         { label: "Skrining data",   desk: [-9.6, -1.4], spot: [-9.6, 0.7], staff: { coat: COLORS.band, hijab: COLORS.white } },
    classifier:        { label: "Analisis risiko", desk: [-4.8, -1.4], spot: [-4.8, 0.7], staff: { coat: COLORS.navy } },
    triase:            { label: "Triase",          desk: [0, -1.4],    spot: [0, 0.7],    staff: { coat: COLORS.band, hijab: COLORS.navy } },
    report:            { label: "Loket hasil",     desk: [4.8, -1.4],  spot: [4.8, 0.7],  staff: { coat: COLORS.plum } },
    konsultasi:        { label: "Konsultasi",      desk: [10.4, 3.6],  spot: [10.4, 5.5], staff: { coat: COLORS.uniform, hijab: COLORS.rose } },
    retriever:         { label: "Rak pedoman",     desk: [-5.4, -7],   staff: { coat: COLORS.woodDark } },
    clinical_advisor:  { label: "Poli KIA",        desk: [-0.4, -7],   staff: { coat: COLORS.uniform, hijab: COLORS.band } },
    nutrition_advisor: { label: "Poli gizi",       desk: [4.6, -7],    staff: { coat: COLORS.leaf } },
    safety_check:      { label: "Verifikasi",      desk: [9.8, -7],    staff: { coat: COLORS.navy, hijab: COLORS.plum } },
  };
  const SPOTS = { pintu: [-13, AISLE_Z], tunggu: [-0.6, 6.15], konsultasi: [10.4, 6.45], ambulans: [2.2, 10.1] };
  const COURIER_HOMES = [[-2.4, 3.6], [3.6, 3.4]];
  const courierSpot = (key) => STATIONS[key].spot || [STATIONS[key].desk[0] - 0.4, STAFF_AISLE_Z];

  const materials = new Map();
  function material(color) {
    if (!materials.has(color)) materials.set(color, new THREE.MeshStandardMaterial({ color, roughness: 0.85 }));
    return materials.get(color);
  }

  function add(parent, geometry, color, x, y, z) {
    const mesh = new THREE.Mesh(geometry, typeof color === "number" ? material(color) : color);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  }
  const box = (parent, w, h, d, color, x, y, z) => add(parent, new THREE.BoxGeometry(w, h, d), color, x, y, z);
  const ball = (parent, r, color, x, y, z) => add(parent, new THREE.SphereGeometry(r, 20, 14), color, x, y, z);
  const tube = (parent, top, bottom, h, color, x, y, z) =>
    add(parent, new THREE.CylinderGeometry(top, bottom, h, 18), color, x, y, z);

  function painted(width, height, draw) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    draw(canvas.getContext("2d"), width, height);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 4;
    return texture;
  }

  function person({ coat, hijab, pregnant }) {
    const group = new THREE.Group();
    const legs = [-0.15, 0.15].map((x) => {
      const pivot = new THREE.Group();
      pivot.position.set(x, 0.62, 0);
      box(pivot, 0.2, 0.62, 0.22, COLORS.dark, 0, -0.31, 0);
      group.add(pivot);
      return pivot;
    });
    tube(group, 0.26, pregnant ? 0.46 : 0.36, 0.95, coat, 0, 1.05, 0);
    if (pregnant) ball(group, 0.33, coat, 0, 0.98, 0.2);
    const arms = [-0.36, 0.36].map((x) => {
      const pivot = new THREE.Group();
      pivot.position.set(x, 1.42, 0);
      box(pivot, 0.15, 0.6, 0.17, coat, 0, -0.28, 0);
      ball(pivot, 0.09, COLORS.skin, 0, -0.62, 0);
      group.add(pivot);
      return pivot;
    });
    ball(group, 0.27, COLORS.skin, 0, 1.8, 0.03);
    if (hijab) {
      const scarf = ball(group, 0.32, hijab, 0, 1.84, -0.06);
      scarf.scale.set(1, 1.08, 1);
      tube(group, 0.2, 0.36, 0.34, hijab, 0, 1.5, -0.01);
    } else {
      const hair = ball(group, 0.29, COLORS.dark, 0, 1.87, -0.05);
      hair.scale.set(1, 0.9, 1);
    }
    group.userData = { legs, arms, phase: 0 };
    return group;
  }

  function swing(figure, amount) {
    const { legs, arms, phase } = figure.userData;
    const angle = Math.sin(phase) * amount;
    legs[0].rotation.x = angle;
    legs[1].rotation.x = -angle;
    arms[0].rotation.x = -angle;
    arms[1].rotation.x = angle;
  }

  function plant(parent, x, z) {
    tube(parent, 0.34, 0.26, 0.5, COLORS.pot, x, 0.25, z);
    [[0, 0.95, 0, 0.36], [0.22, 0.75, 0.1, 0.26], [-0.2, 0.78, -0.08, 0.28]].forEach(([dx, y, dz, r]) =>
      ball(parent, r, COLORS.leaf, x + dx, y, z + dz));
  }

  function chair(parent, x, z, color) {
    box(parent, 0.8, 0.1, 0.7, color, x, 0.5, z);
    box(parent, 0.8, 0.7, 0.1, color, x, 0.9, z + 0.32);
    box(parent, 0.08, 0.5, 0.5, COLORS.steel, x, 0.25, z);
  }

  function buildRoom(scene) {
    const tiles = painted(128, 128, (g, w, h) => {
      g.fillStyle = COLORS.floor;
      g.fillRect(0, 0, w, h);
      g.strokeStyle = COLORS.grout;
      g.lineWidth = 3;
      g.strokeRect(0, 0, w, h);
    });
    tiles.wrapS = tiles.wrapT = THREE.RepeatWrapping;
    tiles.repeat.set(28, 19);
    const floor = new THREE.MeshStandardMaterial({ map: tiles, roughness: 0.9 });
    box(scene, 29, 0.4, 19.6, 0x5a3a48, 0, -0.24, -0.7);
    add(scene, new THREE.BoxGeometry(28, 0.1, 19), floor, 0, -0.03, -0.7);
    box(scene, 29, 0.12, 4.4, 0x4b454c, 0, -0.4, 11.3);           // road for the ambulance
    for (let x = -12; x <= 12; x += 4) box(scene, 1.6, 0.02, 0.14, 0xd9cfc8, x, -0.33, 11.3);

    // Back and left walls only, so the inside stays visible.
    box(scene, 28, 3.4, 0.25, COLORS.wall, 0, 1.7, -10.1);
    box(scene, 28, 0.9, 0.3, COLORS.band, 0, 0.45, -10.08);
    [[-6.6, 7], [5.9, 4.2]].forEach(([z, depth]) => {             // gap = entrance
      box(scene, 0.25, 3.4, depth, COLORS.wall, -14, 1.7, z);
      box(scene, 0.3, 0.9, depth, COLORS.band, -13.98, 0.45, z);
    });
    box(scene, 0.3, 0.35, 19, COLORS.trim, -14, 3.5, -0.7);
    box(scene, 28, 0.35, 0.3, COLORS.trim, 0, 3.5, -10.1);
    // Low divider between the public side and the staff side.
    [[-13.2, GATE_X - 0.9], [GATE_X + 0.9, 9.2]].forEach(([from, to]) => {
      box(scene, to - from, 0.85, 0.16, COLORS.band, (from + to) / 2, 0.43, -4.1);
      box(scene, to - from, 0.1, 0.26, COLORS.wood, (from + to) / 2, 0.9, -4.1);
    });

    const sign = painted(1024, 160, (g, w, h) => {
      g.fillStyle = "#3D6F62";
      g.fillRect(0, 0, w, h);
      g.fillStyle = "#FFFFFF";
      g.font = "700 78px system-ui, sans-serif";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillText("PUSKESMAS BUNDACARE", w / 2, h / 2 + 4);
    });
    const board = new THREE.Mesh(new THREE.PlaneGeometry(9.6, 1.5), new THREE.MeshBasicMaterial({ map: sign }));
    board.position.set(0, 4.5, -9.93);
    box(scene, 9.9, 1.75, 0.14, COLORS.trim, 0, 4.5, -10.02);
    scene.add(board);

    for (let x = -4.2; x <= 1.8; x += 1.2) chair(scene, x, 6.3, COLORS.band);
    box(scene, 5.6, 0.04, 4.6, 0xe9c6c4, 10.4, 0.03, 4.4);        // consultation rug
    box(scene, 0.12, 1.3, 4.6, COLORS.band, 7.5, 0.65, 4.9);
    [[-12.9, 7.6], [13, -2.2], [13, 7.6], [-12.9, -8.9], [4.4, 7.3]].forEach(([x, z]) => plant(scene, x, z));
    chair(scene, 10.4, 6.6, COLORS.rose);
  }

  function buildStation(scene, key) {
    const { desk: [x, z], staff } = STATIONS[key];
    const group = new THREE.Group();
    group.position.set(x, 0, z);
    group.userData.station = key;
    box(group, 2.7, 0.12, 1.1, COLORS.wood, 0, 1, 0);
    box(group, 2.5, 0.95, 0.12, COLORS.wall, 0, 0.5, 0.42);
    box(group, 0.12, 0.95, 0.9, COLORS.woodDark, -1.2, 0.5, 0);
    box(group, 0.12, 0.95, 0.9, COLORS.woodDark, 1.2, 0.5, 0);

    const screen = new THREE.MeshStandardMaterial({ color: 0x31424a, emissive: 0x000000, roughness: 0.4 });
    if (key === "retriever") {                                    // bookshelf of guidelines
      box(group, 3, 2.5, 0.5, COLORS.woodDark, 0, 1.25, -2.4);
      const books = [0x8e3350, 0x5b9a88, 0xf2b134, 0x2f4468, 0xe58aa0];
      for (let row = 0; row < 3; row += 1) {
        for (let i = 0; i < 9; i += 1) {
          box(group, 0.2, 0.5 + ((i * 7 + row) % 3) * 0.05, 0.12, books[(i + row * 2) % 5], -1.2 + i * 0.3, 0.6 + row * 0.75, -2.12);
        }
      }
    } else if (key === "nutrition_advisor") {                     // fruit bowl
      tube(group, 0.34, 0.2, 0.16, COLORS.white, 0.75, 1.14, 0.1);
      [[0.65, 0xe5484d], [0.85, 0xf2b134], [0.75, 0x6fb06a]].forEach(([dx, c], i) => ball(group, 0.14, c, dx, 1.28, i * 0.09));
    } else if (key === "clinical_advisor") {                      // examination bed
      box(group, 1.1, 0.5, 2.2, COLORS.white, 2.3, 0.45, -0.9);
      box(group, 0.9, 0.16, 0.5, COLORS.rose, 2.3, 0.78, -1.6);
    }
    const monitor = box(group, 0.95, 0.6, 0.07, screen, -0.55, 1.45, 0.05);
    monitor.rotation.y = 0.12;
    box(group, 0.1, 0.2, 0.1, COLORS.steel, -0.55, 1.12, 0.05);

    const worker = person(staff);
    worker.position.set(0.2, 0, -0.95);
    group.add(worker);

    let lamps = null;
    if (key === "triase") {
      box(group, 2.5, 0.7, 0.16, COLORS.dark, 0, 2.95, -0.2);
      [-1.15, 1.15].forEach((dx) => box(group, 0.08, 2.6, 0.08, COLORS.steel, dx, 1.3, -0.2));
      lamps = ["merah", "kuning", "hijau", "oranye"].map((tone, i) => {
        const bulb = new THREE.MeshStandardMaterial({ color: new THREE.Color(TONES[tone]).multiplyScalar(0.22), emissive: TONES[tone], emissiveIntensity: 0 });
        ball(group, 0.2, bulb, -0.85 + i * 0.57, 2.95, -0.06);
        return { tone, bulb };
      });
    }

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(1.95, 2.15, 48),
      new THREE.MeshBasicMaterial({ color: TONES.netral, transparent: true, opacity: 0 }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(0, 0.06, -0.2);
    group.add(ring);
    scene.add(group);
    return { group, worker, screen, ring, lamps, head: new THREE.Vector3(x + 0.2, key === "triase" ? 3.9 : 2.95, z - 0.95) };
  }

  function buildAmbulance(scene) {
    const car = new THREE.Group();
    box(car, 4, 1.7, 1.9, COLORS.white, -0.4, 1.2, 0);
    box(car, 1.3, 1.1, 1.9, COLORS.white, 2.2, 0.9, 0);
    box(car, 0.9, 0.6, 1.94, 0x8fb7c9, 2.1, 1.35, 0);
    box(car, 5.3, 0.22, 1.96, TONES.merah, 0.2, 0.95, 0);
    box(car, 0.9, 0.24, 0.05, TONES.merah, -0.6, 1.55, 0.97);
    box(car, 0.24, 0.9, 0.05, TONES.merah, -0.6, 1.55, 0.97);
    const siren = new THREE.MeshStandardMaterial({ color: TONES.merah, emissive: TONES.merah, emissiveIntensity: 0 });
    box(car, 0.5, 0.25, 1.1, siren, 0.9, 2.15, 0);
    [-1.4, 1.9].forEach((x) => [-0.9, 0.9].forEach((z) => {
      const wheel = tube(car, 0.4, 0.4, 0.25, COLORS.dark, x, 0.35, z);
      wheel.rotation.x = Math.PI / 2;
    }));
    car.position.set(-24, -0.3, 11.3);
    car.visible = false;
    scene.add(car);
    return { car, siren };
  }

  function createWorld(canvas) {
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(30, 1, 1, 200);
    const view = { theta: 0.34, phi: 0.84, zoom: 1 };
    scene.add(new THREE.HemisphereLight(0xfff4ea, 0x7a5a68, 1.7));
    const sun = new THREE.DirectionalLight(0xfff0dc, 2.1);
    sun.position.set(-9, 20, 13);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -20, right: 20, top: 17, bottom: -17, far: 60 });
    sun.shadow.bias = -0.0006;
    sun.shadow.normalBias = 0.03;
    scene.add(sun);

    buildRoom(scene);
    const stations = {};
    Object.keys(STATIONS).forEach((key) => { stations[key] = buildStation(scene, key); });
    const mother = person({ coat: COLORS.rose, hijab: COLORS.plum, pregnant: true });
    mother.position.set(SPOTS.pintu[0], 0, SPOTS.pintu[1]);
    scene.add(mother);
    const ambulance = buildAmbulance(scene);

    // The mother stays seated until the consultation: two couriers walk instead, one folder each,
    // because both advisors can hold the case at the same time.
    const walker = (figure, x, z, speed) => {
      figure.position.set(x, 0, z);
      return { figure, speed, path: [] };
    };
    const patient = walker(mother, ...SPOTS.pintu, WALK_SPEED);
    const couriers = COURIER_HOMES.map(([x, z], i) => {
      const figure = person({ coat: 0x4aa3a2, hijab: i ? COLORS.navy : COLORS.white });
      scene.add(figure);
      return walker(figure, x, z, COURIER_SPEED);
    });
    const walkers = [patient, ...couriers];
    const folders = [0, 1].map(() => {
      const folder = new THREE.Group();
      box(folder, 0.75, 0.1, 0.55, 0xf2b134, 0, 0, 0);
      box(folder, 0.62, 0.04, 0.44, COLORS.white, 0, 0.07, 0);
      folder.visible = false;
      scene.add(folder);
      return { folder, desk: null };
    });

    let ambulanceMode = null; // null, "datang" or "berangkat"
    let seated = false;
    let activeKeys = [];

    const folderHome = (key) => new THREE.Vector3(STATIONS[key].desk[0] + 0.55, 1.14, STATIONS[key].desk[1] + 0.2);

    function resize() {
      const { clientWidth: w, clientHeight: h } = canvas.parentElement;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      placeCamera();
    }

    function placeCamera() {
      const distance = (camera.aspect > 1.5 ? 45 : 45 * (1.5 / camera.aspect)) / view.zoom;
      const flat = Math.sin(view.phi) * distance;
      camera.position.set(Math.sin(view.theta) * flat, Math.cos(view.phi) * distance, Math.cos(view.theta) * flat);
      camera.lookAt(0, 0, 1.4);
      camera.updateProjectionMatrix();
    }

    function orbit(dx, dy, zoom) {
      view.theta = THREE.MathUtils.clamp(view.theta - dx * 0.006, -0.5, 1.15);
      view.phi = THREE.MathUtils.clamp(view.phi - dy * 0.005, 0.25, 1.3);
      view.zoom = THREE.MathUtils.clamp(view.zoom * (zoom || 1), 0.7, 2.6);
      placeCamera();
    }

    function setScene(step, instant) {
      activeKeys = step ? step.active : [];
      const color = TONES[step ? step.tone : "netral"];
      Object.entries(stations).forEach(([key, station]) => {
        const on = activeKeys.includes(key);
        station.ring.material.opacity = on ? 0.95 : 0;
        station.ring.material.color.setHex(color);
        station.screen.emissive.setHex(on ? 0x6fd0b4 : 0x000000);
        if (station.lamps) {
          station.lamps.forEach(({ tone, bulb }) => { bulb.emissiveIntensity = on && tone === step.tone ? 1.6 : 0; });
        }
      });

      const patientAt = step ? step.patient : "pintu";
      const inside = patientAt !== "ambulans" || !step.boarded;
      seated = patientAt === "tunggu" || patientAt === "konsultasi";
      const startX = patient.figure.position.x;
      const routes = {
        ambulans: [[startX, 5.1], [3.1, 5.1], [3.1, 9.4]],
        konsultasi: [[startX, AISLE_Z], [8.4, AISLE_Z], [8.4, 5.6], [10.4, 5.6]], // past the desk, not through it
      };
      send(patient, SPOTS[patientAt], instant, routes[patientAt] || [[startX, AISLE_Z], [SPOTS[patientAt][0], AISLE_Z]]);
      mother.visible = inside;

      const files = step ? step.files : [];
      couriers.forEach((courier, i) => {
        const key = files[i];
        const goal = key ? courierSpot(key) : COURIER_HOMES[i];
        send(courier, goal, instant, courierRoute(courier.figure.position, goal));
        folders[i].desk = key || null;
        folders[i].folder.visible = Boolean(key);
      });

      const before = ambulanceMode;
      ambulanceMode = step ? step.ambulance : null;
      ambulance.car.visible = Boolean(ambulanceMode);
      if (ambulanceMode === "datang" && (before !== "datang" || instant)) ambulance.car.position.x = instant ? AMBULANCE_STOP : -24;
      if (ambulanceMode === "berangkat" && (before === null || instant)) ambulance.car.position.x = AMBULANCE_GONE;
    }

    function send(who, goal, instant, via) {
      const here = who.figure.position;
      if (instant) {
        who.path = [];
        here.set(goal[0], 0, goal[1]);
      } else {
        who.path = Math.hypot(here.x - goal[0], here.z - goal[1]) < 0.05 ? [] : [...via, goal];
      }
    }

    /* Through the gate when the courier changes sides of the counter. */
    function courierRoute(here, [x, z]) {
      const aisle = (depth) => (depth < -4 ? STAFF_AISLE_Z : AISLE_Z);
      const from = aisle(here.z);
      const to = aisle(z);
      const gate = from === to ? [] : [[GATE_X, from], [GATE_X, to]];
      return [[here.x, from], ...gate, [x, to]];
    }

    function walk({ figure, speed, path }, dt) {
      let left = speed * dt;
      while (path.length && left > 0) {
        const [x, z] = path[0];
        const dx = x - figure.position.x;
        const dz = z - figure.position.z;
        const distance = Math.hypot(dx, dz);
        if (distance > 0.01) figure.rotation.y = Math.atan2(dx, dz);
        if (distance <= left) {
          figure.position.set(x, 0, z);
          path.shift();
          left -= distance;
        } else {
          figure.position.x += (dx / distance) * left;
          figure.position.z += (dz / distance) * left;
          left = 0;
        }
      }
      figure.userData.phase += dt * 10;
      swing(figure, path.length && dt > 0 ? 0.55 : 0);
    }

    /* dt drives movement (0 while paused); time drives small idle motion. */
    function update(dt, time, calm) {
      walkers.forEach((who) => walk(who, dt));
      if (!patient.path.length) {
        mother.rotation.y = Math.PI;
        if (seated) mother.userData.legs.forEach((leg) => { leg.rotation.x = -1.45; });
      }
      couriers.forEach((courier, i) => {
        const { figure } = courier;
        const { folder, desk } = folders[i];
        const arrived = !courier.path.length;
        if (arrived) figure.rotation.y = Math.PI;
        if (!desk) return;
        if (arrived) {
          folder.position.copy(folderHome(desk));
        } else { // carried in front of the chest
          figure.userData.arms.forEach((arm) => { arm.rotation.x = -1.1; });
          folder.position.set(Math.sin(figure.rotation.y) * 0.55, 1.2, Math.cos(figure.rotation.y) * 0.55).add(figure.position);
        }
      });
      if (ambulanceMode) {
        const goal = ambulanceMode === "datang" ? AMBULANCE_STOP : AMBULANCE_GONE;
        ambulance.car.position.x = Math.min(goal, ambulance.car.position.x + AMBULANCE_SPEED * dt);
        ambulance.siren.emissiveIntensity = calm ? 1 : 0.6 + Math.sin(time * 5) * 0.6;
      }
      Object.entries(stations).forEach(([key, { worker }]) => {
        const busy = activeKeys.includes(key) && !calm;
        worker.userData.arms.forEach((arm, i) => { arm.rotation.x = busy ? -0.9 + Math.sin(time * 7 + i * 2) * 0.2 : -0.5; });
      });
      renderer.render(scene, camera);
    }

    const isSettled = () =>
      walkers.every(({ path }) => path.length === 0) && (ambulanceMode !== "datang" || ambulance.car.position.x >= AMBULANCE_STOP);

    function project(point) {
      const { clientWidth: w, clientHeight: h } = canvas.parentElement;
      const p = point.clone().project(camera);
      return [(p.x * 0.5 + 0.5) * w, (-p.y * 0.5 + 0.5) * h];
    }
    function headOf(key) {
      if (stations[key]) return project(stations[key].head);
      const above = key === "ambulans" ? ambulance.car.position : mother.position;
      return project(above.clone().add(new THREE.Vector3(0, 2.6, 0)));
    }

    const raycaster = new THREE.Raycaster();
    function stationAt(x, y) {
      const { clientWidth: w, clientHeight: h } = canvas.parentElement;
      raycaster.setFromCamera(new THREE.Vector2((x / w) * 2 - 1, 1 - (y / h) * 2), camera);
      const hit = raycaster.intersectObjects(Object.values(stations).map((s) => s.group), true)[0];
      let node = hit && hit.object;
      while (node && !node.userData.station) node = node.parent;
      return node ? node.userData.station : null;
    }

    resize();
    return { resize, orbit, setScene, update, isSettled, headOf, stationAt };
  }

  window.Puskesmas = { createWorld, STATIONS };
})();
