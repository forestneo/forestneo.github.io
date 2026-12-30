(() => {
  const root = document.getElementById("quiet-pond"),
    canvas = root.querySelector("canvas"),
    ctx = canvas.getContext("2d");
  const pauseButton = root.querySelector(".pond-pause"),
    copy = root.querySelector(".pond-copy");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const controls = root.querySelector(".pond-controls");
  if (!ctx) return;
  const motion = {
    w: 0,
    h: 0,
    t: 0,
    raf: 0,
    lastFrame: 0,
    lastDraw: 0,
    inView: true,
    paused: false,
    playback: 1,
    inside: false,
    lastPointerMove: -Infinity,
    pointerVersion: 0,
    pointerAnchor: null,
    pointer: { x: 0, y: 0 },
    fish: [],
    food: [],
    waves: [],
    nextAmbient: 1.3,
    lastPointerRipple: -1,
    copyRect: null,
  };
  const colors = {},
    bed = document.createElement("canvas"),
    bedCtx = bed.getContext("2d");
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)),
    wrap = (v) => Math.atan2(Math.sin(v), Math.cos(v));
  const rnd = (a, b) => a + Math.random() * (b - a);
  function palette() {
    const style = getComputedStyle(root);
    for (const name of ["fish", "silver", "ink", "wave", "deep", "leaf", "highlight"]) {
      colors[name] = style.getPropertyValue("--pond-" + name).trim();
    }
    colors.shadow = style.getPropertyValue("--pond-wave-shadow").trim();
  }
  function makeFish(i) {
    const a = i * 2.39996;
    return {
      x: motion.w * (0.5 + Math.cos(a) * 0.4),
      y: motion.h * (0.49 + Math.sin(a) * 0.32),
      angle: a + Math.PI / 2,
      turn: 0,
      speed: rnd(12, 22),
      phase: rnd(0, Math.PI * 2),
      length: rnd(29, 44),
      wander: null,
      nextWander: 0,
      follow: 0,
      patience: rnd(0.1, 1),
      releasedFor: -1,
      releasing: false,
      shade: i % 5 === 1 ? "silver" : "fish",
      depth: rnd(0.7, 1),
      wakeAt: rnd(1.5, 4),
    };
  }
  function syncFish() {
    const desired = motion.w < 480 ? 6 : 9;
    while (motion.fish.length < desired) motion.fish.push(makeFish(motion.fish.length));
    motion.fish.length = desired;
  }
  function paintBed() {
    if (!motion.w) return;
    bed.width = Math.ceil(motion.w);
    bed.height = Math.ceil(motion.h);
    bedCtx.clearRect(0, 0, motion.w, motion.h);
    let seed = 1739;
    const random = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    bedCtx.fillStyle = colors.deep;
    for (let i = 0; i < 80; i++) {
      bedCtx.globalAlpha = 0.025 + random() * 0.035;
      bedCtx.beginPath();
      bedCtx.ellipse(
        random() * motion.w,
        65 + random() * (motion.h - 65),
        1 + random() * 7,
        1 + random() * 3,
        random() * Math.PI,
        0,
        Math.PI * 2,
      );
      bedCtx.fill();
    }
    // A few water-lily leaves sit at the edge of the pool.
    for (const [px, py, r, a] of [
      [0.92, 0.17, 25, 0.6],
      [0.96, 0.21, 17, -0.6],
      [0.08, 0.86, 26, -1],
      [0.035, 0.91, 17, 1.3],
    ]) {
      const x = motion.w * px,
        y = motion.h * py;
      bedCtx.save();
      bedCtx.translate(x, y);
      bedCtx.rotate(a);
      bedCtx.globalAlpha = 0.22;
      bedCtx.fillStyle = colors.leaf;
      bedCtx.beginPath();
      bedCtx.moveTo(0, 0);
      bedCtx.arc(0, 0, r, 0.26, Math.PI * 2 - 0.26);
      bedCtx.closePath();
      bedCtx.fill();
      bedCtx.strokeStyle = colors.wave;
      bedCtx.lineWidth = 0.6;
      bedCtx.globalAlpha = 0.2;
      for (let i = 1; i < 7; i++) {
        const angle = i * 0.9;
        bedCtx.beginPath();
        bedCtx.moveTo(0, 0);
        bedCtx.lineTo(Math.cos(angle) * r * 0.85, Math.sin(angle) * r * 0.85);
        bedCtx.stroke();
      }
      bedCtx.restore();
    }
    bedCtx.globalAlpha = 1;
  }
  function resize() {
    const rect = root.getBoundingClientRect();
    if (!rect.width) return;
    const oldW = motion.w || rect.width,
      oldH = motion.h || rect.height;
    motion.w = rect.width;
    motion.h = rect.height;
    const first = copy.firstElementChild.getBoundingClientRect();
    const last = copy.lastElementChild.getBoundingClientRect();
    motion.copyRect = {
      left: first.left - rect.left,
      right: first.right - rect.left,
      top: first.top - rect.top,
      bottom: last.bottom - rect.top,
    };
    const dpr = Math.min(devicePixelRatio || 1, 1.5);
    canvas.width = Math.round(motion.w * dpr);
    canvas.height = Math.round(motion.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (const f of motion.fish) {
      f.x *= motion.w / oldW;
      f.y *= motion.h / oldH;
      f.wander = null;
    }
    syncFish();
    for (const pellet of motion.food) {
      pellet.x *= motion.w / oldW;
      pellet.y *= motion.h / oldH;
      if (!motion.fish.includes(pellet.fish)) {
        const distance = (f) => Math.hypot(f.x - pellet.x, f.y - pellet.y);
        pellet.fish = motion.fish.reduce((a, b) => (distance(a) < distance(b) ? a : b));
      }
    }
    motion.waves = [];
    paintBed();
    draw();
    start();
  }
  function wave(x, y, strength = 1, source = "pointer") {
    if (reduced.matches || motion.paused) return;
    motion.waves.push({ x, y, born: motion.t, radius: 3, strength, source });
    if (motion.waves.length > 18) motion.waves.shift();
  }
  function feed(x, y) {
    const spread = motion.w < 480 ? 30 : 42;
    const cx = clamp(x, spread + 8, motion.w - spread - 8);
    const cy = clamp(y, 64 + spread * 0.7, motion.h - spread * 0.7 - 16);
    const rotation = rnd(0, Math.PI * 2);
    // Give the closest fish separate bites so they don't all pile onto one point.
    const distance = (f) => Math.hypot(f.x - cx, f.y - cy);
    const nearby = [...motion.fish].sort((a, b) => distance(a) - distance(b)).slice(0, 3);
    const batch = [];
    for (let i = 0; i < 5; i++) {
      const angle = rotation + (i * Math.PI) / 2 + rnd(-0.33, 0.33);
      const radius = i === 0 ? 0 : spread * rnd(0.62, 1);
      batch.push({
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius * 0.7,
        size: rnd(1.35, 1.85),
        angle,
        land: motion.t + i * 0.055,
        fish: nearby[i % nearby.length],
      });
    }
    motion.food = [...batch, ...motion.food].slice(0, 25);
    start();
  }
  function eat(f, pellet, dt) {
    const dx = pellet.x - f.x,
      dy = pellet.y - f.y;
    const distance = Math.hypot(dx, dy);
    const mouth = f.length * 0.43;
    const angle = wrap(Math.atan2(dy, dx) - f.angle);
    // Slow down on tight turns and aim the mouth, not the body centre, at the grain.
    const turn = clamp(4 * angle, -2.9, 2.9);
    f.turn += (turn - f.turn) * (1 - Math.exp(-9 * dt));
    f.angle += f.turn * dt;
    const speed =
      clamp((distance - mouth + 4) * 3, 0, 120 + 30 * f.depth) * Math.max(0, Math.cos(angle));
    f.speed += clamp(speed - f.speed, -280 * dt, 110 * dt);
    f.x += Math.cos(f.angle) * f.speed * dt;
    f.y += Math.sin(f.angle) * f.speed * dt;
    f.phase += dt * (2 + f.speed * 0.11 + Math.abs(f.turn));
    f.follow = 0;
    f.wander = null;
    if (motion.t - pellet.land > 0.45 && distance < mouth + 5 && Math.abs(angle) < 0.5) {
      pellet.eaten = true;
      wave(pellet.x, pellet.y, 0.25, "wake");
    }
  }
  function wander(f) {
    if (
      !f.wander ||
      motion.t > f.nextWander ||
      Math.hypot(f.x - f.wander.x, f.y - f.wander.y) < Math.max(65, f.length * 2)
    ) {
      // Pick a reachable point ahead; do not U-turn to chase a point already passed.
      const m = Math.min(80, motion.w * 0.2),
        reach = Math.min(250, motion.w * 0.45);
      let best = null,
        bestScore = -Infinity;
      for (let attempt = 0; attempt < 7; attempt++) {
        const angle = f.angle + rnd(-1.15, 1.15),
          length = rnd(reach * 0.7, reach * 1.3);
        const point = {
          x: clamp(f.x + Math.cos(angle) * length, m, motion.w - m),
          y: clamp(f.y + Math.sin(angle) * length, 100, motion.h - 55),
        };
        const dx = point.x - f.x,
          dy = point.y - f.y,
          d = Math.hypot(dx, dy);
        const alignment = (dx * Math.cos(f.angle) + dy * Math.sin(f.angle)) / Math.max(d, 1);
        const score = d + alignment * 90;
        if (score > bestScore) {
          best = point;
          bestScore = score;
        }
      }
      f.wander = best;
      f.nextWander = motion.t + rnd(5, 9);
    }
    return f.wander;
  }
  function simulate(dt) {
    motion.t += dt;
    const stillFor = motion.t - motion.lastPointerMove;
    root.dataset.motion = motion.inside
      ? stillFor < 0.6
        ? "follow"
        : stillFor < 3.6
          ? "linger"
          : "idle"
      : "idle";

    if (motion.t > motion.nextAmbient) {
      wave(rnd(25, motion.w - 25), rnd(85, motion.h - 25), 0.45, "ambient");
      motion.nextAmbient = motion.t + rnd(2.2, 4);
    }
    motion.food = motion.food.filter((p) => !p.eaten && motion.t - p.land < 10);
    for (let i = 0; i < motion.fish.length; i++) {
      const f = motion.fish[i],
        a = i * 2.39996,
        flockRadius = 38 + (i % 4) * 19;
      const pellet = motion.food.find((p) => p.fish === f && p.land <= motion.t);
      if (pellet) {
        eat(f, pellet, dt);
        continue;
      }
      // Stable, separate arrival spots replace the former continuously rotating ring.
      const spot = {
        x: clamp(motion.pointer.x + Math.cos(a) * flockRadius, 35, motion.w - 35),
        y: clamp(motion.pointer.y + Math.sin(a) * flockRadius, 100, motion.h - 40),
      };
      const spotX = spot.x - f.x,
        spotY = spot.y - f.y,
        spotDistance = Math.hypot(spotX, spotY);
      const passedSpot = spotX * Math.cos(f.angle) + spotY * Math.sin(f.angle) < 0;
      if (motion.inside && stillFor > 0.18 && spotDistance < 105 && (passedSpot || spotDistance < 26))
        f.releasedFor = motion.pointerVersion;
      const attention =
        motion.inside && f.releasedFor !== motion.pointerVersion
          ? 1 - clamp((stillFor - 0.65 - f.patience) / 1.8, 0, 1)
          : 0;
      const releasing = attention < 0.98;
      if (releasing && !f.releasing) f.wander = null;
      f.releasing = releasing;
      f.follow += (attention - f.follow) * (1 - Math.exp(-(attention > f.follow ? 2.2 : 1.65) * dt));

      const idle = wander(f);
      const target = {
        x: idle.x + (spot.x - idle.x) * f.follow,
        y: idle.y + (spot.y - idle.y) * f.follow,
      };
      let dx = target.x - f.x,
        dy = target.y - f.y;
      const distance = Math.hypot(dx, dy),
        length = Math.max(distance, 1);
      dx /= length;
      dy /= length;
      // Soft separation keeps fish from stacking on the same point.
      for (const other of motion.fish) {
        if (other === f) continue;
        const sx = f.x - other.x,
          sy = f.y - other.y,
          d = Math.hypot(sx, sy);
        if (d < 42 && d > 0) {
          const force = ((42 - d) / 42) * 0.9;
          dx += (sx / d) * force;
          dy += (sy / d) * force;
        }
      }
      const ahead = 50,
        edge = Math.min(72, motion.w * 0.18),
        px = f.x + Math.cos(f.angle) * ahead,
        py = f.y + Math.sin(f.angle) * ahead;
      dx += 2.4 * clamp((edge - px) / edge, 0, 2) - 2.4 * clamp((px - motion.w + edge) / edge, 0, 2);
      dy += 2.4 * clamp((95 - py) / edge, 0, 2) - 2.4 * clamp((py - motion.h + 50) / edge, 0, 2);
      const error = wrap(Math.atan2(dy, dx) - f.angle),
        topSpeed = (27 + f.follow * 47) * (44 / f.length) * f.depth;
      const arrival = clamp((distance - 18) / 90, 0, 1);
      // Allow a real stop near a target, and damp yaw as the fish slows down.
      const maxTurn = Math.min(1.35, f.speed / Math.max(65, f.length * 2.3));
      const desiredTurn = clamp(error * 1.6, -maxTurn, maxTurn) * clamp(arrival * 2, 0, 1);
      f.turn += clamp(desiredTurn - f.turn, -2.5 * dt, 2.5 * dt);
      f.angle += f.turn * dt;
      const heading = (1 + Math.cos(error)) * 0.5;
      const desiredSpeed = topSpeed * (0.3 + 0.7 * heading) * arrival;
      f.speed += clamp(desiredSpeed - f.speed, -70 * dt, 32 * dt);
      f.x += Math.cos(f.angle) * f.speed * dt;
      f.y += Math.sin(f.angle) * f.speed * dt;
      f.phase += dt * (1.1 + f.speed * 0.1);
      if (motion.t > f.wakeAt) {
        if (f.speed > 24 && i % 3 === 0) wave(f.x, f.y, 0.18, "wake");
        f.wakeAt = motion.t + rnd(2.2, 3.8);
      }
    }

    motion.waves = motion.waves.filter((w) => motion.t - w.born < 4.2);
  }
  function bodyPoint(f, u) {
    return {
      x: f.length * (0.43 - u),
      y: Math.sin(u * 7 - f.phase) * u * u * f.length * 0.073 + f.turn * u * u * f.length * 0.055,
    };
  }
  function bodyShape(f) {
    const top = [],
      bottom = [];
    for (let i = 0; i <= 12; i++) {
      const u = i / 12,
        p = bodyPoint(f, u),
        width = f.length * 0.125 * Math.pow(Math.sin(Math.PI * (0.1 + u * 0.89)), 0.8) * (1 - u * 0.78);
      top.push({ x: p.x, y: p.y - width });
      bottom.push({ x: p.x, y: p.y + width });
    }
    const pts = [...top, ...bottom.reverse()];
    ctx.beginPath();
    ctx.moveTo((pts[0].x + pts[pts.length - 1].x) * 0.5, (pts[0].y + pts[pts.length - 1].y) * 0.5);
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i],
        next = pts[(i + 1) % pts.length];
      ctx.quadraticCurveTo(p.x, p.y, (p.x + next.x) * 0.5, (p.y + next.y) * 0.5);
    }
    ctx.closePath();
  }
  function drawFish(f) {
    let offsetX = 0,
      offsetY = 0;
    for (const w of motion.waves) {
      const d = Math.hypot(f.x - w.x, f.y - w.y),
        r = (motion.t - w.born) * 40 + w.radius,
        delta = d - r;
      if (Math.abs(delta) < 22) {
        const amount = Math.sin(delta * 0.16) * Math.exp(-Math.abs(delta) / 16) * 0.9 * w.strength;
        offsetX += ((f.x - w.x) / Math.max(d, 1)) * amount;
        offsetY += ((f.y - w.y) / Math.max(d, 1)) * amount;
      }
    }
    // Fade into the text area over roughly one body length.
    const c = motion.copyRect;
    const gap = Math.max(c.left - f.x, f.x - c.right, c.top - f.y, f.y - c.bottom);
    const alpha = (0.15 + 0.63 * clamp(gap / f.length, 0, 1)) * f.depth;
    ctx.save();
    ctx.translate(f.x + offsetX + 5, f.y + offsetY + 7);
    ctx.rotate(f.angle);
    ctx.fillStyle = colors.deep;
    ctx.globalAlpha = alpha * 0.16;
    bodyShape(f);
    ctx.fill();
    ctx.restore();
    ctx.save();
    ctx.translate(f.x + offsetX, f.y + offsetY);
    ctx.rotate(f.angle);
    ctx.fillStyle = colors[f.shade];
    ctx.globalAlpha = alpha;
    const tail = bodyPoint(f, 1),
      sway = Math.sin(f.phase - 1.1) * f.length * 0.09;
    ctx.beginPath();
    ctx.moveTo(tail.x + 3, tail.y);
    ctx.quadraticCurveTo(tail.x - 4, tail.y - 2, tail.x - 11, tail.y - 6 + sway);
    ctx.quadraticCurveTo(tail.x - 6, tail.y + sway, tail.x - 11, tail.y + 6 + sway);
    ctx.quadraticCurveTo(tail.x - 3, tail.y + 2, tail.x + 3, tail.y);
    ctx.fill();
    ctx.globalAlpha = alpha * 0.45;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(f.length * 0.12, side * f.length * 0.08);
      ctx.quadraticCurveTo(
        -f.length * 0.03,
        side * f.length * 0.29,
        -f.length * 0.19,
        side * f.length * 0.17,
      );
      ctx.lineTo(-f.length * 0.13, side * f.length * 0.06);
      ctx.closePath();
      ctx.fill();
    }
    ctx.globalAlpha = alpha;
    bodyShape(f);
    ctx.fill();
    // Small mottled marks give the fish a painted, underwater appearance.
    ctx.save();
    bodyShape(f);
    ctx.clip();
    ctx.fillStyle = colors.highlight;
    for (let i = 0; i < 5; i++) {
      const u = 0.14 + i * 0.135,
        p = bodyPoint(f, u);
      ctx.globalAlpha = alpha * (i % 2 ? 0.2 : 0.38);
      ctx.beginPath();
      ctx.ellipse(p.x, p.y + (i % 2 ? 1 : -1.3), 1.4 + i * 0.1, 0.8, 0.3, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    ctx.globalAlpha = alpha * 0.7;
    ctx.fillStyle = colors.ink;
    ctx.beginPath();
    ctx.arc(f.length * 0.32, -f.length * 0.035, 0.65, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  function drawFood(p) {
    const age = motion.t - p.land;
    if (age < 0 || p.eaten) return;
    ctx.save();
    ctx.translate(p.x, p.y);
    // A small expanding rim and four droplets that arc back into the pond.
    if (age < 1) {
      const radius = 3 + 21 * age;
      ctx.lineWidth = 1.25 - age * 0.8;
      ctx.strokeStyle = colors.wave;
      ctx.globalAlpha = (1 - age) ** 2 * 0.95;
      ctx.beginPath();
      ctx.ellipse(0, 0, radius, radius * 0.7, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = colors.wave;
      ctx.shadowColor = "rgba(55, 55, 55, .28)";
      ctx.shadowBlur = 1.5;
      ctx.shadowOffsetY = 1;
      for (let j = 0; j < 4; j++) {
        const t = age / (0.33 + j * 0.045);
        if (t >= 1) continue;
        const a = p.angle + j * 1.57;
        const reach = 2 + (10 + j * 1.8) * t;
        const height = (8 + j * 1.6) * 4 * t * (1 - t);
        ctx.globalAlpha = 0.95 * (1 - t * t);
        ctx.beginPath();
        ctx.ellipse(
          Math.cos(a) * reach,
          Math.sin(a) * reach * 0.65 - height,
          1.1,
          1.7 - t * 0.6,
          Math.cos(a) * (2 * t - 1),
          0,
          Math.PI * 2,
        );
        ctx.fill();
      }
      ctx.shadowColor = "transparent";
    }
    ctx.globalAlpha = 0.62 * clamp(10 - age, 0, 1);
    ctx.translate(0, Math.sin(age * 4 + p.angle) * 0.7);
    ctx.fillStyle = colors.silver;
    ctx.beginPath();
    ctx.arc(0, 0, p.size, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
  function draw() {
    if (!motion.w) return;
    ctx.clearRect(0, 0, motion.w, motion.h);
    ctx.drawImage(bed, 0, 0, motion.w, motion.h);
    // Slow, sparse light patterns suggest moving shallow water without pixel shaders.
    ctx.strokeStyle = colors.wave;
    ctx.lineWidth = 0.7;
    ctx.lineCap = "round";
    for (let row = 0; row < 8; row++) {
      ctx.globalAlpha = 0.065;
      ctx.beginPath();
      for (let i = 0; i <= 18; i++) {
        const x = (i * motion.w) / 18,
          y =
            70 +
            (row * (motion.h - 70)) / 8 +
            Math.sin(i * 0.9 + motion.t * 0.22 + row) * 10 +
            Math.sin(i * 0.37 - motion.t * 0.15) * 8;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    for (const fish of motion.fish) drawFish(fish);
    for (const w of motion.waves) {
      const age = motion.t - w.born,
        fade = Math.pow(Math.max(0, 1 - age / 4.2), 1.8) * w.strength;
      for (let ring = 0; ring < 2; ring++) {
        const radius = w.radius + age * (w.source === "wake" ? 23 : 42) + ring * 11;
        if (radius < 2) continue;
        ctx.lineWidth = ring === 0 ? 0.95 : 0.65;
        ctx.strokeStyle = colors.shadow;
        ctx.globalAlpha = (fade * 0.32) / (ring + 1);
        ctx.beginPath();
        ctx.ellipse(w.x + 1, w.y + 1, radius, radius * 0.76, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = colors.wave;
        ctx.globalAlpha = (fade * 0.62) / (ring + 1);
        ctx.beginPath();
        ctx.ellipse(w.x, w.y, radius, radius * 0.76, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    for (const pellet of motion.food) drawFood(pellet);
  }
  function canAnimate() {
    return (
      root.isConnected &&
      !document.hidden &&
      motion.inView &&
      !reduced.matches &&
      (!motion.paused || motion.playback > 0)
    );
  }
  function frame(now) {
    motion.raf = 0;
    if (!canAnimate()) return;
    const active =
      motion.paused ||
      motion.playback < 1 ||
      (motion.inside && motion.t - motion.lastPointerMove < 0.8) ||
      (motion.food.length && motion.t - motion.food[0].land < 0.8);
    const interval = 1000 / (active ? 60 : 30);
    if (now - motion.lastDraw >= interval - 0.8) {
      const dt = clamp((now - motion.lastFrame) / 1000, 0.001, 0.06);
      motion.lastFrame = now;
      motion.lastDraw = now;
      // Ease the shared clock so swimming, tail beats and ripples slow together.
      // Reversing mid-transition continues from the current playback rate.
      const step = motion.paused ? -1 / 1.4 : 1 / 0.7;
      motion.playback = clamp(motion.playback + step * dt, 0, 1);
      if (motion.playback === 0) return;
      const p = motion.playback;
      simulate(dt * p * p * (3 - 2 * p));
      draw();
    }
    motion.raf = requestAnimationFrame(frame);
  }
  function start() {
    if (motion.raf || !canAnimate()) return;
    motion.lastFrame = performance.now();
    motion.lastDraw = 0;
    motion.raf = requestAnimationFrame(frame);
  }
  function stop() {
    cancelAnimationFrame(motion.raf);
    motion.raf = 0;
  }
  function pointer(e) {
    if (motion.paused || reduced.matches || e.target.closest("a,button,header,footer")) return;
    const r = root.getBoundingClientRect();
    motion.pointer = { x: e.clientX - r.left, y: e.clientY - r.top };
    const anchor = motion.pointerAnchor,
      moved =
        !motion.inside ||
        !anchor ||
        Math.hypot(motion.pointer.x - anchor.x, motion.pointer.y - anchor.y) > 2.5;
    motion.inside = true;
    if (moved) {
      motion.pointerAnchor = { ...motion.pointer };
      motion.lastPointerMove = motion.t;
      motion.pointerVersion++;
      root.dataset.motion = "follow";
      if (e.type === "pointermove" && motion.t - motion.lastPointerRipple > 0.2) {
        wave(motion.pointer.x, motion.pointer.y, 0.55);
        motion.lastPointerRipple = motion.t;
      }
    }
    start();
  }
  function leave() {
    motion.inside = false;
    motion.pointerAnchor = null;
    root.dataset.motion = "idle";
    start();
  }
  root.dataset.motion = "idle";
  root.addEventListener("pointerenter", pointer);
  root.addEventListener("pointermove", pointer);
  root.addEventListener("pointerleave", leave);
  root.addEventListener("pointercancel", leave);
  root.addEventListener("click", (e) => {
    if (motion.paused || reduced.matches || e.target.closest("a,button,header,footer")) return;
    if (!window.getSelection().isCollapsed) return;
    const rect = root.getBoundingClientRect();
    feed(e.clientX - rect.left, e.clientY - rect.top);
  });
  root.addEventListener("pointerup", (e) => {
    if (e.pointerType === "touch") leave();
  });
  window.addEventListener("blur", leave);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      leave();
      stop();
    } else start();
  });

  function updateMotion() {
    controls.hidden = reduced.matches;
    pauseButton.textContent = motion.paused ? "继续动效" : "暂停动效";
    if (reduced.matches) {
      motion.playback = 0;
      stop();
      leave();
    } else if (motion.paused) {
      leave();
    } else start();
  }
  pauseButton.addEventListener("click", () => {
    motion.paused = !motion.paused;
    updateMotion();
  });
  reduced.addEventListener("change", updateMotion);
  palette();
  updateMotion();
  new ResizeObserver(resize).observe(root);
  resize();
  new IntersectionObserver(([entry]) => {
    motion.inView = entry.isIntersecting;
    if (motion.inView) start();
    else stop();
  }).observe(root);
})();
