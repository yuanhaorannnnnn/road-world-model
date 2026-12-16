import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";

// All geometry is Z-up, in metres. Use the actual triangle under a guide,
// including its diagonal. Missing triangles split a guide instead of filling a hole.
export function elevation(mesh) {
  const positions = mesh.attributes.position;
  const faces = mesh.index.array;
  const map = new Map();
  const key = (x, y) => Math.floor(x) + "," + Math.floor(y);
  const v = (i) => new THREE.Vector3().fromBufferAttribute(positions, i);
  for (let i = 0; i < faces.length; i += 3) {
    const a = v(faces[i]),
      b = v(faces[i + 1]),
      c = v(faces[i + 2]);
    const box = new THREE.Box3().setFromPoints([a, b, c]);
    for (let x = Math.floor(box.min.x); x <= box.max.x; x++) {
      for (let y = Math.floor(box.min.y); y <= box.max.y; y++) {
        const id = key(x, y);
        if (!map.has(id)) map.set(id, []);
        map.get(id).push(i);
      }
    }
  }
  return (x, y) => {
    for (const i of map.get(key(x, y)) || []) {
      const a = v(faces[i]),
        b = v(faces[i + 1]),
        c = v(faces[i + 2]);
      const area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
      if (Math.abs(area) < 1e-10) continue;
      const s = ((x - a.x) * (c.y - a.y) - (y - a.y) * (c.x - a.x)) / area;
      const t = ((b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)) / area;
      if (s >= -1e-6 && t >= -1e-6 && s + t <= 1 + 1e-6) return a.z + s * (b.z - a.z) + t * (c.z - a.z);
    }
    return null;
  };
}

export function path(points, color, width, { dash = 0, gap = 0, opacity = 1 } = {}) {
  const geometry = new LineGeometry();
  geometry.setPositions(points.flat());
  const material = new LineMaterial({
    color,
    linewidth: width,
    worldUnits: true,
    dashed: !!dash,
    dashSize: dash,
    gapSize: gap,
    transparent: true,
    opacity,
    depthWrite: false,
  });
  const line = new Line2(geometry, material);
  line.computeLineDistances();
  line.renderOrder = 3;
  return line;
}

export function track(frames, role, color, height) {
  if (frames.length < 2 || !frames[0][role]) return null;
  const points = frames.map((f) => [f[role][0], f[role][1], f[role][2] - height + 0.13]);
  const full = path(points, color, 0.16, { dash: 0.47, gap: 0.32 });
  const past = path(points, color, 0.23);
  const group = new THREE.Group();
  group.add(full, past);
  return {
    group,
    seek(index) {
      past.geometry.instanceCount = Math.max(0, index);
    },
  };
}

export function registration(evidence, bounds, ground) {
  const group = new THREE.Group(),
    comparison = new THREE.Group();
  const fit = evidence.registration;
  for (const [edge, intercept] of Object.entries(fit.intercepts_m)) {
    let segment = [];
    const flush = () => {
      if (segment.length >= 2)
        group.add(path(segment, 0xc3d3e2, 0.105, edge === "right" ? {} : { dash: 2.7, gap: 2.7 }));
      segment = [];
    };
    for (let x = bounds.min.x; x <= bounds.max.x; x += 0.22) {
      const y = Math.tan(fit.heading_rad) * x + intercept;
      const z = ground(x, y);
      if (z === null) flush();
      else segment.push([x, y, z + 0.043]);
    }
    flush();
  }
  for (const sample of fit.samples) {
    if (!sample.xyz_m) continue;
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.115, 10, 8),
      new THREE.MeshBasicMaterial({ color: sample.group === "check" ? 0x21dec6 : 0xfefefe }),
    );
    dot.position.fromArray(sample.xyz_m);
    dot.position.z += 0.12;
    comparison.add(dot);
  }
  // Recorded shifted run is a geometric control, never a third driving policy.
  if (evidence.shifted_track?.length > 1) {
    const points = evidence.shifted_track.map(([, x, y, z]) => [x, y, (ground(x, y) ?? z) + 0.18]);
    comparison.add(path(points, 0xfa5ea0, 0.15, { dash: 0.48, gap: 0.25 }));
  }
  comparison.visible = false;
  group.add(comparison);
  return { group, comparison };
}

export function cloud(geometry, centreLayer, ground, lateral, fullExtent = false) {
  // Visual clip plane only. The raw point layer is separately selectable.
  const color = geometry.getAttribute("color");
  const xyz = geometry.getAttribute("position");
  const road = new Uint8Array(xyz.count);
  // Only the map presentation uses these near-ground colours, at the
  // interpolated surface height. The raw point and disc layers are independent.
  const colourHeight = new Float32Array(xyz.count);
  for (let i = 0; i < xyz.count; i++) {
    const z = ground(xyz.getX(i), xyz.getY(i));
    if (z !== null && xyz.getZ(i) < z + 0.24) {
      road[i] = 1;
      if (color && !centreLayer && xyz.getZ(i) >= z - 0.24) {
        road[i] = 2;
        colourHeight[i] = z + 0.012;
      }
    }
  }
  geometry.setAttribute("road", new THREE.BufferAttribute(road, 1));
  geometry.setAttribute("colourHeight", new THREE.BufferAttribute(colourHeight, 1));
  const uniforms = {
    focus: { value: new THREE.Vector3() },
    cutaway: { value: 1 },
    lateral: { value: lateral },
    scale: { value: 1 },
    size: { value: centreLayer ? 0.139 : 0.144 },
    fullExtent: { value: fullExtent },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexColors: !!color,
    transparent: true,
    depthWrite: true,
    vertexShader: `
      uniform vec3 focus;
      uniform vec3 lateral;
      attribute float road;
      attribute float colourHeight;
      uniform bool fullExtent;
      uniform float scale,cutaway,size;
      varying vec4 tint;
      void main(){
        bool projected=cutaway>.5 && road>1.5;
        vec3 display=position;
        if(projected) display.z=colourHeight;
        vec4 p=modelViewMatrix*vec4(display,1.);
        gl_Position=projectionMatrix*p;
        float diameter=projected ? .29 : (fullExtent && cutaway>.5 ? .23 : size);
        gl_PointSize=clamp(diameter*scale/max(-p.z,.1),1.,projected?9.:5.);
        vec3 base=vec3(.085,.151,.205);
        #ifdef USE_COLOR
          base=color*vec3(.72,.85,.97)+vec3(.006,.018,.026);
        #endif
        vec2 direction=cameraPosition.xy-focus.xy;
        float front=dot(position.xy-focus.xy, direction/max(length(direction),.001));
        float nearSide=dot(position.xy-focus.xy,lateral.xy)*sign(dot(direction,lateral.xy));
        float mask=max(smoothstep(2.,10.,front),smoothstep(1.25,3.6,nearSide))
          * smoothstep(-1.5,.05,position.z-focus.z);
        float fade=1.-smoothstep(12.,31.,abs(front));
        float alpha = mix(1.,(fullExtent?1.:(1.-mask)*fade)*(1.-min(road,1.)),cutaway);
        if(projected)alpha=.83;
        tint=vec4(base, alpha);
      }`,
    fragmentShader: `
      varying vec4 tint;
      void main(){
        float a=tint.a*(1.-smoothstep(.30,.5,length(gl_PointCoord-.5)));
        if(a<.035)discard;
        gl_FragColor=vec4(tint.rgb,a);
        #include <colorspace_fragment>
      }`,
  });
  const points = new THREE.Points(geometry, material);
  points.renderOrder = 1;
  return points;
}

// A scale cue under a new draft. Neither the grid nor its colours participate
// in picking, camera rendering or support tests.
export function referenceGrid(box, step) {
  const centre = box.getCenter(new THREE.Vector3());
  const extent = Math.min(60, Math.max(6, Math.ceil(box.getSize(new THREE.Vector3()).length() / step)));
  const positions = [],
    colors = [];
  const tint = new THREE.Color(0xacc0d8);
  const cx = step * Math.round(centre.x / step),
    cy = step * Math.round(centre.y / step);
  for (let i = -extent; i <= extent; i++) {
    for (let j = -extent; j < extent; j++) {
      for (const along of [0, 1]) {
        const [a, b] = along ? [i, j] : [j, i];
        for (const d of [0, 1]) {
          positions.push(cx + (a + d * (1 - along)) * step, cy + (b + d * along) * step, box.min.z - 0.7);
          colors.push(tint.r, tint.g, tint.b, Math.max(0, 1 - Math.hypot(i, j + d) / extent) * 0.38);
        }
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
  return new THREE.LineSegments(
    geometry,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false }),
  );
}

export function release(object) {
  if (!object) return;
  object.removeFromParent();
  object.traverse((child) => {
    child.geometry?.dispose();
    child.material?.dispose();
  });
}

// The markers are an annotation. They are never ray-cast as road geometry.
export function opticalRays({ origin, corners, points, ground }) {
  const group = new THREE.Group();
  const line = (pts, tint, width = 1.5, opacity = 0.9) => {
    const l = path(pts, tint, width, { opacity });
    l.material.worldUnits = false;
    l.material.depthTest = false;
    l.renderOrder = 9;
    group.add(l);
  };
  const node = (point, tint, size) => {
    const geometry = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(...point)]);
    const material = new THREE.PointsMaterial({
      color: tint,
      size,
      sizeAttenuation: false,
      depthTest: false,
      depthWrite: false,
      transparent: true,
    });
    const mark = new THREE.Points(geometry, material);
    mark.renderOrder = 10;
    group.add(mark);
  };
  if (corners.every(Boolean)) {
    line([...corners, corners[0]], 0x75c4ff);
    for (const corner of corners) line([origin, corner], 0x75c4ff, 1.3, 0.88);
  }
  node(origin, 0x143892, 8);
  for (const [i, p] of points.entries()) {
    line([origin, p], 0x599aff, 2.2);
    if (ground[i] != null) line([p, [p[0], p[1], ground[i]]], 0x38b8a7, 1.6);
    node(p, i === points.length - 1 ? 0xeb3376 : 0x143892, 10);
  }
  if (points.length === 2) line(points, 0xeb3376, 3.4);
  return group;
}
// Fitted lines are clipped both to their measured longitudinal span and to
// the contact triangles. Displayed displacement is along the fitted normal.
export function alignmentLayer(report, ground) {
  const total = new THREE.Group(),
    source = new THREE.Group(),
    moved = new THREE.Group();
  total.add(source, moved);
  const [x0, y0] = report.origin_m;
  const c = Math.cos(report.yaw_rad),
    s = Math.sin(report.yaw_rad);
  function lineGroup(root, delta) {
    for (const info of Object.values(report.boundaries)) {
      if (!info.u_range_m) continue;
      let section = [];
      const flush = () => {
        if (section.length > 1)
          root.add(path(section, delta ? 0xf15795 : 0xfafcff, 0.13, delta ? { dash: 0.6, gap: 0.3 } : {}));
        section = [];
      };
      const [start, end] = info.u_range_m;
      const samples = Math.max(2, Math.min(15000, Math.ceil((end - start) / 0.12)));
      for (let i = 0; i <= samples; i++) {
        const u = start + ((end - start) * i) / samples;
        const v = u * info.slope + info.intercept_m;
        const x = x0 + c * u - s * v - delta * Math.sin(report.heading_rad);
        const y = y0 + s * u + c * v + delta * Math.cos(report.heading_rad);
        const z = ground(x, y);
        if (z === null) flush();
        else section.push([x, y, z + 0.07]);
      }
      flush();
    }
  }
  lineGroup(source, 0);
  const positions = [];
  for (const sample of report.samples) {
    if (sample.xyz_m === null) continue;
    const palette = { fit: 0x83bafe, check: 0x18e4b0, outside_fit_span: 0xf4b053, insufficient_fit: 0xa2a7b0 };
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.185, 12, 8),
      new THREE.MeshBasicMaterial({
        color: palette[sample.status] ?? 0x95a2ad,
        depthTest: false,
        transparent: true,
      }),
    );
    dot.position.fromArray(sample.xyz_m);
    dot.position.z += 0.13;
    dot.renderOrder = 7;
    total.add(dot);
    positions.push(dot.position);
  }
  const box = new THREE.Box3().setFromPoints(positions);
  return {
    total,
    box,
    displace(delta, crossing) {
      for (const child of [...moved.children]) release(child);
      if (delta) lineGroup(moved, delta);
      if (crossing) {
        const mark = new THREE.Mesh(
          new THREE.RingGeometry(0.56, 0.75, 48),
          new THREE.MeshBasicMaterial({
            color: 0xffcb56,
            side: THREE.DoubleSide,
            transparent: true,
            depthTest: false,
            depthWrite: false,
          }),
        );
        mark.position.fromArray(crossing);
        mark.position.z += 0.11;
        mark.renderOrder = 8;
        moved.add(mark);
      }
    },
  };
}
