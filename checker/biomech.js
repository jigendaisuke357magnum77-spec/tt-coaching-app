/*
 * biomech.js
 * src/biomech_metrics.py をブラウザ用に移したもの。計算の中身は Python 版と同じにしてあり、
 * tests/test_web_parity.py で同じ入力に対して同じ結果になることを確かめている。
 *
 * 入力は MediaPipe の image ランドマーク(ピクセル)と world ランドマーク(メートル)。
 * 配列の形は [フレーム][33][4] = [x, y, z, visibility]。未検出のフレームは NaN。
 *
 * 前提と限界は Python 版と同じ:
 * - 固定カメラ。メートル換算は推定。速度・加速度はフレームレートに強く依存する。
 * - 回旋角は奥行きの推定に依存し、ノイズが大きい。立甲は測れず、肩のすくみで代用。
 * - 閾値は仮の値で、専門家の検証を受けていない。床反力は重心の加速度からの推定。
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------
  // MediaPipe Pose のランドマーク番号
  // ------------------------------------------------------------------
  const L_EAR = 7, R_EAR = 8, L_SHOULDER = 11, R_SHOULDER = 12, L_ELBOW = 13, R_ELBOW = 14,
    L_WRIST = 15, R_WRIST = 16, L_PINKY = 17, R_PINKY = 18, L_INDEX = 19, R_INDEX = 20,
    L_HIP = 23, R_HIP = 24, L_KNEE = 25, R_KNEE = 26, L_ANKLE = 27, R_ANKLE = 28,
    L_FOOT = 31, R_FOOT = 32;
  const N_LM = 33;

  const JOINT_TRIPLES = {
    right: {
      shoulder: [R_HIP, R_SHOULDER, R_ELBOW], elbow: [R_SHOULDER, R_ELBOW, R_WRIST],
      wrist: [R_ELBOW, R_WRIST, R_INDEX], hip: [R_SHOULDER, R_HIP, R_KNEE], knee: [R_HIP, R_KNEE, R_ANKLE],
    },
    left: {
      shoulder: [L_HIP, L_SHOULDER, L_ELBOW], elbow: [L_SHOULDER, L_ELBOW, L_WRIST],
      wrist: [L_ELBOW, L_WRIST, L_INDEX], hip: [L_SHOULDER, L_HIP, L_KNEE], knee: [L_HIP, L_KNEE, L_ANKLE],
    },
  };
  const JOINT_NAMES_JA = { shoulder: "肩", elbow: "肘", wrist: "手首", hip: "股関節", knee: "膝" };
  const SIDE_NAMES_JA = { right: "右", left: "左" };

  // 危険度の判定(src/risk_rules.py と同じ)。閾値はプレースホルダー。要専門家検証
  const RISK_LABELS_JA = { normal: "正常", caution: "注意", risk: "危険" };
  function evaluateRule(rule, v) {
    if (v == null || !Number.isFinite(v)) return "normal";
    if (rule.risk_low != null && v < rule.risk_low) return "risk";
    if (rule.risk_high != null && v > rule.risk_high) return "risk";
    if (rule.caution_low != null && v < rule.caution_low) return "caution";
    if (rule.caution_high != null && v > rule.caution_high) return "caution";
    return "normal";
  }
  const POSTHOC_RULES = {
    twist: { name: "体幹の捻り(肩-骨盤)", caution_high: 45, risk_high: 60 },
    tilt: { name: "体幹の傾き(鉛直から)", caution_high: 25, risk_high: 40 },
  };

  // ------------------------------------------------------------------
  // 小さな数値ユーティリティ(numpy の代わり)
  // ------------------------------------------------------------------
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const max = (a) => a.reduce((m, x) => (x > m ? x : m), -Infinity);
  const min = (a) => a.reduce((m, x) => (x < m ? x : m), Infinity);
  const ptp = (a) => max(a) - min(a);
  const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
  const argmax = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
  function median(a) {
    const s = [...a].sort((x, y) => x - y), n = s.length;
    return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
  }
  function percentile(a, q) {
    const s = [...a].sort((x, y) => x - y), pos = (q / 100) * (s.length - 1);
    const lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  const norm3 = (v) => Math.hypot(v[0], v[1], v[2]);
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const lerp = (a, b, k) => add(a, scale(sub(b, a), k));
  const midpt = (a, b) => scale(add(a, b), 0.5);
  const deg = (r) => (r * 180) / Math.PI;

  function unwrap(p) {
    const out = [p[0]];
    let corr = 0;
    for (let i = 1; i < p.length; i++) {
      const dd = p[i] - p[i - 1];
      let ddmod = ((((dd + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
      if (ddmod === -Math.PI && dd > 0) ddmod = Math.PI;
      if (Math.abs(dd) >= Math.PI) corr += ddmod - dd;
      out.push(p[i] + corr);
    }
    return out;
  }

  // 1 本の時系列の NaN を線形補間する。端は最近傍の値で埋める(np.interp と同じ)
  function interp1(col) {
    const ok = [];
    for (let i = 0; i < col.length; i++) if (Number.isFinite(col[i])) ok.push(i);
    if (ok.length === 0 || ok.length === col.length) return col.slice();
    const out = col.slice();
    let k = 0;
    for (let i = 0; i < col.length; i++) {
      if (Number.isFinite(col[i])) continue;
      if (i < ok[0]) { out[i] = col[ok[0]]; continue; }
      if (i > ok[ok.length - 1]) { out[i] = col[ok[ok.length - 1]]; continue; }
      while (ok[k + 1] < i) k++;
      const a = ok[k], b = ok[k + 1];
      out[i] = col[a] + ((col[b] - col[a]) * (i - a)) / (b - a);
    }
    return out;
  }

  // 時系列の配列 (T × 任意の形) を、末端の数値ごとの列に分けて処理する
  function mapColumns(arr, fn) {
    const T = arr.length;
    if (T === 0) return [];
    if (typeof arr[0] === "number") return fn(arr);
    const inner = arr[0].length;
    const cols = range(inner).map((j) => mapColumns(arr.map((r) => r[j]), fn));
    return range(T).map((t) => cols.map((c) => c[t]));
  }
  const interpolateNans = (arr) => mapColumns(arr, interp1);

  // ------------------------------------------------------------------
  // Savitzky-Golay フィルタ(scipy.signal.savgol_filter, mode="interp" と同じ)
  // ------------------------------------------------------------------
  function solve(A, b) { // 小さな連立一次方程式(ガウスの消去法)
    const n = A.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }
  const savgolCache = new Map();
  // 窓内の位置 j=0..w-1 の値から多項式の係数を出す行列 P ((polyorder+1) × w)
  function polyFitMatrix(w, polyorder) {
    const key = w + ":" + polyorder;
    if (savgolCache.has(key)) return savgolCache.get(key);
    const h = (w - 1) / 2, x = range(w).map((j) => j - h);
    const AtA = range(polyorder + 1).map((p) => range(polyorder + 1).map((q) => x.reduce((s, v) => s + v ** (p + q), 0)));
    const P = range(polyorder + 1).map(() => new Array(w).fill(0));
    for (let j = 0; j < w; j++) {
      const coef = solve(AtA, range(polyorder + 1).map((p) => x[j] ** p));
      for (let p = 0; p <= polyorder; p++) P[p][j] = coef[p];
    }
    savgolCache.set(key, P);
    return P;
  }
  const fact = (n) => (n <= 1 ? 1 : n * fact(n - 1));
  // 多項式(係数 beta, 中心からの位置 u)の deriv 階微分
  function polyDeriv(beta, u, deriv) {
    let s = 0;
    for (let p = deriv; p < beta.length; p++) s += beta[p] * (fact(p) / fact(p - deriv)) * u ** (p - deriv);
    return s;
  }
  function savgol1(y, w, polyorder, deriv, delta) {
    const n = y.length, h = (w - 1) / 2, P = polyFitMatrix(w, polyorder), sc = 1 / delta ** deriv;
    const out = new Array(n);
    const fit = (start) => P.map((row) => row.reduce((s, c, j) => s + c * y[start + j], 0));
    for (let i = h; i < n - h; i++) {
      let s = 0;
      for (let j = 0; j < w; j++) s += P[deriv][j] * y[i - h + j];
      out[i] = s * fact(deriv) * sc;
    }
    const b0 = fit(0), b1 = fit(n - w);
    for (let i = 0; i < h; i++) out[i] = polyDeriv(b0, i - h, deriv) * sc;
    for (let i = n - h; i < n; i++) out[i] = polyDeriv(b1, i - (n - w) - h, deriv) * sc;
    return out;
  }
  function gradient(y, dx) { // np.gradient(エッジは片側差分)
    const n = y.length, out = new Array(n);
    if (n < 2) return y.map(() => 0);
    out[0] = (y[1] - y[0]) / dx;
    out[n - 1] = (y[n - 1] - y[n - 2]) / dx;
    for (let i = 1; i < n - 1; i++) out[i] = (y[i + 1] - y[i - 1]) / (2 * dx);
    return out;
  }
  function windowLen(windowSec, fps, polyorder, n) {
    let w = Math.max(Math.round(windowSec * fps), polyorder + 2);
    if (w % 2 === 0) w += 1;
    if (w > n) w = n % 2 === 1 ? n : n - 1;
    return w;
  }
  function smooth(a, fps, windowSec = 0.15, polyorder = 3) {
    a = interpolateNans(a);
    const w = windowLen(windowSec, fps, polyorder, a.length);
    if (w <= polyorder) return a;
    return mapColumns(a, (col) => savgol1(col, w, polyorder, 0, 1));
  }
  function derivative(a, fps, order = 1, windowSec = 0.15, polyorder = 3) {
    a = interpolateNans(a);
    const w = windowLen(windowSec, fps, polyorder, a.length);
    if (w <= polyorder) {
      let out = a;
      for (let k = 0; k < order; k++) out = mapColumns(out, (c) => gradient(c, 1 / fps));
      return out;
    }
    return mapColumns(a, (col) => savgol1(col, w, polyorder, order, 1 / fps));
  }

  // scipy.signal.find_peaks(height, distance, prominence) と同じ手順
  function findPeaks(x, { height, distance, prominence }) {
    let peaks = [];
    let i = 1;
    const imax = x.length - 1;
    while (i < imax) {
      if (x[i - 1] < x[i]) {
        let ahead = i + 1;
        while (ahead < imax && x[ahead] === x[i]) ahead++;
        if (x[ahead] < x[i]) { peaks.push(Math.floor((i + ahead - 1) / 2)); i = ahead; }
      }
      i++;
    }
    if (height != null) peaks = peaks.filter((p) => x[p] >= height);
    if (distance != null && distance > 1 && peaks.length > 1) {
      const keep = new Array(peaks.length).fill(true);
      const order = range(peaks.length).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
      for (let k = order.length - 1; k >= 0; k--) {
        const j = order[k];
        if (!keep[j]) continue;
        for (let m = j - 1; m >= 0 && peaks[j] - peaks[m] < distance; m--) keep[m] = false;
        for (let m = j + 1; m < peaks.length && peaks[m] - peaks[j] < distance; m++) keep[m] = false;
      }
      peaks = peaks.filter((_, k) => keep[k]);
    }
    if (prominence != null) {
      peaks = peaks.filter((p) => {
        let lmin = x[p], rmin = x[p];
        for (let k = p; k >= 0 && x[k] <= x[p]; k--) lmin = Math.min(lmin, x[k]);
        for (let k = p; k < x.length && x[k] <= x[p]; k++) rmin = Math.min(rmin, x[k]);
        return x[p] - Math.max(lmin, rmin) >= prominence;
      });
    }
    return peaks;
  }

  // ------------------------------------------------------------------
  // 1. 実寸位置への変換
  // ------------------------------------------------------------------
  function estimateScaleMPerPx(img, world, minVis = 0.5, minLenPx = 25) {
    const segs = [[R_SHOULDER, R_ELBOW], [R_ELBOW, R_WRIST], [L_SHOULDER, L_ELBOW], [L_ELBOW, L_WRIST],
      [R_HIP, R_KNEE], [R_KNEE, R_ANKLE], [L_HIP, L_KNEE], [L_KNEE, L_ANKLE]];
    const ratios = [];
    for (const [a, b] of segs) {
      for (let t = 0; t < img.length; t++) {
        const ia = img[t][a], ib = img[t][b], wa = world[t][a], wb = world[t][b];
        if (!(ia[3] > minVis && ib[3] > minVis && wa[3] > minVis && wb[3] > minVis)) continue;
        const li = Math.hypot(ia[0] - ib[0], ia[1] - ib[1]);
        const lw = Math.hypot(wa[0] - wb[0], wa[1] - wb[1]);
        if (Number.isFinite(li) && Number.isFinite(lw) && li > minLenPx) ratios.push(lw / li);
      }
    }
    if (!ratios.length) throw new Error("スケールを推定できませんでした(人物がほとんど検出されていません)。");
    return median(ratios);
  }

  function buildMetricPositions(img, world, scaleMPerPx = null, minVis = 0.3) {
    const sc = scaleMPerPx || estimateScaleMPerPx(img, world);
    const T = img.length;
    const ixy = [], wxyz = [];
    for (let t = 0; t < T; t++) {
      const ri = [], rw = [];
      for (let j = 0; j < N_LM; j++) {
        const a = img[t][j], b = world[t][j];
        const low = !(a[3] >= minVis && b[3] >= minVis);
        ri.push(low ? [NaN, NaN] : [a[0], a[1]]);
        rw.push(low ? [NaN, NaN, NaN] : [b[0], b[1], b[2]]);
      }
      ixy.push(ri); wxyz.push(rw);
    }
    const img2 = interpolateNans(ixy), w3 = interpolateNans(wxyz);
    const pos = range(T).map((t) => {
      const hx = 0.5 * (img2[t][L_HIP][0] + img2[t][R_HIP][0]) * sc;
      const hy = 0.5 * (img2[t][L_HIP][1] + img2[t][R_HIP][1]) * sc;
      return w3[t].map((p) => [hx + p[0], hy + p[1], p[2]]);
    });
    return { pos, scale: sc };
  }

  // ------------------------------------------------------------------
  // 2. 重心(Dempster の身体部位モデル, Winter の正規化値)
  // ------------------------------------------------------------------
  function estimateCom(pos) {
    return pos.map((P) => {
      const parts = [];
      parts.push([0.081, midpt(P[L_EAR], P[R_EAR])]);
      const sh = midpt(P[L_SHOULDER], P[R_SHOULDER]), hip = midpt(P[L_HIP], P[R_HIP]);
      parts.push([0.497, lerp(sh, hip, 0.5)]);
      const sides = [
        [L_SHOULDER, L_ELBOW, L_WRIST, L_INDEX, L_PINKY, L_HIP, L_KNEE, L_ANKLE, L_FOOT],
        [R_SHOULDER, R_ELBOW, R_WRIST, R_INDEX, R_PINKY, R_HIP, R_KNEE, R_ANKLE, R_FOOT],
      ];
      for (const [s, e, w, i, p, h, k, a, f] of sides) {
        parts.push([0.028, lerp(P[s], P[e], 0.436)]);   // 上腕
        parts.push([0.016, lerp(P[e], P[w], 0.430)]);   // 前腕
        parts.push([0.006, lerp(P[w], midpt(P[i], P[p]), 0.506)]); // 手
        parts.push([0.100, lerp(P[h], P[k], 0.433)]);   // 大腿
        parts.push([0.0465, lerp(P[k], P[a], 0.433)]);  // 下腿
        parts.push([0.0145, lerp(P[a], P[f], 0.429)]);  // 足
      }
      const total = parts.reduce((s, [m]) => s + m, 0);
      return scale(parts.reduce((s, [m, v]) => add(s, scale(v, m)), [0, 0, 0]), 1 / total);
    });
  }

  // ------------------------------------------------------------------
  // 3. 関節角度・回旋・軸
  // ------------------------------------------------------------------
  function angleSeries(pos, a, b, c) {
    return pos.map((P) => {
      const v1 = sub(P[a], P[b]), v2 = sub(P[c], P[b]);
      const d = norm3(v1) * norm3(v2) + 1e-9;
      const cos = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / d;
      return deg(Math.acos(Math.max(-1, Math.min(1, cos))));
    });
  }
  function computeJointAngles(pos) {
    const out = {};
    for (const [side, joints] of Object.entries(JOINT_TRIPLES))
      for (const [j, idx] of Object.entries(joints)) out[`${side}_${j}`] = angleSeries(pos, ...idx);
    return out;
  }
  const yawRaw = (pos, l, r) => pos.map((P) => Math.atan2(P[r][2] - P[l][2], P[r][0] - P[l][0]));
  function rotationSeries(pos) {
    const pr = yawRaw(pos, L_HIP, R_HIP), sr = yawRaw(pos, L_SHOULDER, R_SHOULDER);
    const pelvis = unwrap(pr).map(deg), shoulder = unwrap(sr).map(deg);
    const twist = unwrap(pr.map((p, i) => Math.atan2(Math.sin(sr[i] - p), Math.cos(sr[i] - p)))).map(deg);
    const center = (a) => { const m = median(a); return a.map((x) => x - m); };
    return { pelvis: center(pelvis), shoulder: center(shoulder), twist: center(twist) };
  }
  function axisMetrics(pos, com) {
    const out = { trunk_tilt: [], head_offset: [], com_offset: [], shoulder_elev: [] };
    pos.forEach((P, t) => {
      const hip = midpt(P[L_HIP], P[R_HIP]), sh = midpt(P[L_SHOULDER], P[R_SHOULDER]);
      const ear = midpt(P[L_EAR], P[R_EAR]), ankle = midpt(P[L_ANKLE], P[R_ANKLE]);
      const trunk = sub(sh, hip), torso = norm3(trunk) + 1e-9;
      out.trunk_tilt.push(deg(Math.acos(Math.max(-1, Math.min(1, -trunk[1] / torso)))));
      const eh = sub(ear, hip), ca = sub(com[t], ankle);
      out.head_offset.push(Math.hypot(eh[0], eh[2]) / torso);
      out.com_offset.push(Math.hypot(ca[0], ca[2]) / torso);
      out.shoulder_elev.push((sh[1] - ear[1]) / torso); // 肩がすくむと小さくなる
    });
    return out;
  }

  // ------------------------------------------------------------------
  // 4. スイング検出・運動連鎖
  // ------------------------------------------------------------------
  function detectSwings(speed, fps, minPeakMps = 1.5, minGapSec = 0.6, edgeRatio = 0.2, maxSpanSec = 1.0) {
    if (speed.length < 3) return [];
    const prom = Math.max(1.0, 0.25 * percentile(speed, 99));
    const peaks = findPeaks(speed, { height: minPeakMps, distance: Math.max(1, Math.trunc(minGapSec * fps)), prominence: prom });
    const span = Math.trunc(maxSpanSec * fps);
    return peaks.map((p) => {
      const v = speed[p];
      let s = p, e = p;
      while (s > 0 && speed[s] > edgeRatio * v && p - s < span) s--;
      while (e < speed.length - 1 && speed[e] > edgeRatio * v && e - p < span) e++;
      return { start: s, impact: p, end: e, peak_speed_mps: v, impact_time_s: p / fps };
    });
  }
  const CHAIN_ORDER = ["pelvis", "trunk", "elbow", "wrist"];
  const CHAIN_NAMES_JA = { pelvis: "骨盤", trunk: "体幹(肩)", elbow: "肘", wrist: "手首" };
  function kineticChain(sw, signals, fps, preSec = 0.6, postSec = 0.15) {
    const n = signals.wrist.length;
    const s = Math.max(0, sw.impact - Math.trunc(preSec * fps));
    const e = Math.min(n - 1, sw.impact + Math.trunc(postSec * fps));
    const peaks = {};
    for (const k of CHAIN_ORDER) peaks[k] = s + argmax(signals[k].slice(s, e + 1));
    const pairs = CHAIN_ORDER.slice(0, -1).map((a, i) => [a, CHAIN_ORDER[i + 1]]);
    const ok = pairs.map(([a, b]) => peaks[a] < peaks[b]);
    const rel = {};
    for (const k of CHAIN_ORDER) rel[k] = (peaks[k] - sw.impact) / fps;
    return {
      peak_time_rel_s: rel, pairs_ok: ok, score: ok.filter(Boolean).length / ok.length,
      lags_ms: pairs.map(([a, b]) => ((peaks[b] - peaks[a]) / fps) * 1000),
    };
  }

  // ------------------------------------------------------------------
  // 5. 局所的な負担: 急停止 / 5b. 床反力の推定
  // ------------------------------------------------------------------
  const MIN_FPS_FOR_STOPS = 60; // これ未満では急停止を判定しない(平滑化で減速が鈍り、判別できないため)
  function detectAbruptStops(angle, fps, velThresh = 300, dropRatio = 0.7, minDecel = 9000, windowSec = 0.06, minGapSec = 0.3) {
    if (fps < MIN_FPS_FOR_STOPS) return [];
    const omega = derivative(angle, fps, 1, 0.08).map(Math.abs);
    const w = Math.max(2, Math.round(windowSec * fps));
    const events = [];
    let last = -1e9;
    for (let t = w; t < omega.length - w; t++) {
      const before = max(omega.slice(t - w, t + 1));
      const after = mean(omega.slice(t + 1, t + 1 + w));
      const decel = (before - after) / windowSec;
      if (before >= velThresh && after <= (1 - dropRatio) * before && decel >= minDecel && t - last > minGapSec * fps) {
        events.push({ frame: t, time_s: t / fps, angle_deg: angle[t], omega_before_dps: before, omega_after_dps: after, decel_dps2: decel });
        last = t;
      }
    }
    return events;
  }
  const G = 9.80665;
  const GRF_NOTES = [
    "重心はカメラ映像からの推定値で、誤差が加速度に増幅される。",
    "フレームレートが低いと踏み込みのピークが鈍る。60fps以上、できれば120fps以上。",
    "左右の足への配分は分からない。合計のみ。",
    "絶対値(ニュートン)は信用せず、体重比の波形の形とタイミングを比較に使う。",
    "本当の地面反力はフォースプレートでしか測れない。",
  ];
  function estimateGrf(com, fps) {
    const acc = derivative(com, fps, 2, 0.10);
    return acc.map((a) => [a[0] / G, -a[1] / G + 1.0, a[2] / G]);
  }
  function grfSummary(ratio, sw, fps, preSec = 0.6) {
    const s = Math.max(0, sw.impact - Math.trunc(preSec * fps)), e = sw.impact;
    const seg = ratio.slice(s, e + 1);
    const v = seg.map((r) => r[1]), h = seg.map((r) => Math.hypot(r[0], r[2]));
    const pv = argmax(v), ph = argmax(h);
    return {
      vertical_peak_ratio: v[pv], vertical_peak_before_impact_s: (v.length - 1 - pv) / fps,
      horizontal_peak_ratio: h[ph], horizontal_peak_before_impact_s: (h.length - 1 - ph) / fps,
    };
  }

  // ------------------------------------------------------------------
  // 6. 左右差
  // ------------------------------------------------------------------
  function symmetryReport(angles) {
    const out = {};
    for (const j of Object.keys(JOINT_NAMES_JA)) {
      const r = angles[`right_${j}`], l = angles[`left_${j}`];
      const meanDen = 0.5 * (mean(r) + mean(l)) + 1e-9;
      const romR = ptp(r), romL = ptp(l), romDen = 0.5 * (romR + romL) + 1e-9;
      out[j] = {
        mean_diff_pct: (100 * Math.abs(mean(r) - mean(l))) / meanDen,
        rom_right_deg: romR, rom_left_deg: romL, rom_diff_pct: (100 * Math.abs(romR - romL)) / romDen,
      };
    }
    return out;
  }

  // ------------------------------------------------------------------
  // 7. 統合
  // ------------------------------------------------------------------
  function analyzeBiomech(img, world, fps, { hand = "right", scaleMPerPx = null, minVis = 0.3, bodyMassKg = null } = {}) {
    const { pos: posRaw, scale: sc } = buildMetricPositions(img, world, scaleMPerPx, minVis);
    const pos = smooth(posRaw, fps);
    const T = pos.length;
    const t = range(T).map((i) => i / fps);

    const com = estimateCom(pos);
    const comSpeed = derivative(com, fps, 1).map(norm3);
    const comAcc = derivative(com, fps, 2).map(norm3);
    const grf = estimateGrf(com, fps);

    const wi = hand === "right" ? R_WRIST : L_WRIST;
    const wristPos = pos.map((P) => P[wi]);
    const wristSpeed = derivative(wristPos, fps, 1).map(norm3);
    const wristAcc = derivative(wristPos, fps, 2).map(norm3);

    const angles = computeJointAngles(pos);
    const rot = rotationSeries(pos);
    const axis = axisMetrics(pos, com);

    const signals = Object.assign({}, angles, {
      wrist_speed: wristSpeed, com_speed: comSpeed, pelvis_yaw: rot.pelvis, shoulder_yaw: rot.shoulder,
      twist: rot.twist, grf_vertical_ratio: grf.map((g) => g[1]), grf_horizontal_ratio: grf.map((g) => Math.hypot(g[0], g[2])),
    }, axis);

    const chain = {
      pelvis: derivative(rot.pelvis, fps, 1).map(Math.abs),
      trunk: derivative(rot.shoulder, fps, 1).map(Math.abs),
      elbow: derivative(angles[`${hand}_elbow`], fps, 1).map(Math.abs),
      wrist: wristSpeed,
    };
    const swings = detectSwings(wristSpeed, fps);
    for (const sw of swings) { sw.chain = kineticChain(sw, chain, fps); sw.grf = grfSummary(grf, sw, fps); }

    const stops = [];
    for (const side of ["right", "left"])
      for (const j of ["shoulder", "elbow", "knee"])
        for (const ev of detectAbruptStops(angles[`${side}_${j}`], fps)) {
          ev.joint = SIDE_NAMES_JA[side] + JOINT_NAMES_JA[j];
          stops.push(ev);
        }
    stops.sort((a, b) => a.time_s - b.time_s);

    const key = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, R_ELBOW, R_WRIST, R_KNEE, R_ANKLE];
    let nValid = 0;
    for (const row of img) for (const k of key) if (row[k][3] >= minVis) nValid++;

    return {
      fps, t, scale_m_per_px: sc, hand, pos, com, com_acc: comAcc, wrist_acc: wristAcc, signals,
      chain_signals: chain, swings, abrupt_stops: stops, symmetry: symmetryReport(angles),
      valid_ratio: nValid / (T * key.length), grf_ratio: grf, body_mass_kg: bodyMassKg,
    };
  }

  const r = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
  const judge = (k, v) => RISK_LABELS_JA[evaluateRule(POSTHOC_RULES[k], v)];

  // 人が読める要約表(区分・項目・値・単位・判定)。Python 版 summarize と同じ行を作る
  function summarize(bio) {
    const rows = [];
    const addRow = (cat, item, val, unit = "", jdg = "") => rows.push({ 区分: cat, 項目: item, 値: val, 単位: unit, 判定: jdg });
    const sig = bio.signals, fps = bio.fps;
    addRow("品質", "主要関節の有効フレーム率", r(100 * bio.valid_ratio, 1), "%");
    addRow("品質", "推定スケール", r(bio.scale_m_per_px * 1000, 3), "mm/px");
    if (fps < 100) addRow("品質", "フレームレート", r(fps, 1), "fps", "低い(速度が鈍る)");
    if (fps < MIN_FPS_FOR_STOPS) addRow("品質", "急停止の判定", "未実施", "", `${MIN_FPS_FOR_STOPS}fps未満のため`);

    addRow("速度", "重心の最大速度", r(max(sig.com_speed), 2), "m/s");
    addRow("速度", "重心の左右移動幅", r(ptp(bio.com.map((c) => c[0])), 2), "m");
    addRow("速度", "重心の上下移動幅", r(ptp(bio.com.map((c) => c[1])), 2), "m");
    addRow("速度", "重心の最大加速度", r(max(bio.com_acc), 1), "m/s²");

    if (!bio.swings.length) addRow("スイング", "検出したスイング数", 0, "回", "手首速度が低い/動画が短い");
    const orderTxt = CHAIN_ORDER.map((k) => CHAIN_NAMES_JA[k]).join(" → ");
    bio.swings.forEach((sw, i) => {
      const n = i + 1, ch = sw.chain;
      addRow("スイング", `#${n} 手首ピーク速度`, r(sw.peak_speed_mps, 2), "m/s");
      addRow("スイング", `#${n} インパクト時刻`, r(sw.impact_time_s, 2), "s");
      addRow("連動性", `#${n} 連鎖スコア(${orderTxt})`, r(ch.score, 2), "0〜1", ch.score === 1 ? "順序どおり" : "順序の乱れあり");
      addRow("連動性", `#${n} ピーク間隔(骨盤→体幹→肘→手首)`, ch.lags_ms.map((x) => x.toFixed(0)).join(" / "), "ms");
    });

    const tw = max(sig.twist.map(Math.abs));
    addRow("負担", "体幹の捻り(肩-骨盤)の最大", r(tw, 1), "°", judge("twist", tw));
    const tl = max(sig.trunk_tilt);
    addRow("軸", "体幹の傾きの最大", r(tl, 1), "°", judge("tilt", tl));
    addRow("軸", "体幹の傾きのばらつき(SD)", r(std(sig.trunk_tilt), 1), "°");
    addRow("軸", "頭の位置ずれのばらつき(胴長比)", r(std(sig.head_offset), 3), "");
    addRow("軸", "重心と足元中心のずれの最大(胴長比)", r(max(sig.com_offset), 2), "");
    addRow("脱力", "肩のすくみ指標の最小(小さいほどすくむ)", r(min(sig.shoulder_elev), 2), "胴長比");

    // 床反力: 閾値は未検証のため判定欄は空にする
    addRow("床反力", "注意", "推定値", "", "重心の加速度から逆算。体重比の形とタイミングの比較用");
    if (fps < MIN_FPS_FOR_STOPS) addRow("床反力", "フレームレート", r(fps, 1), "fps", "低い(踏み込みのピークが鈍る)");
    bio.swings.forEach((sw, i) => {
      const n = i + 1, g = sw.grf;
      addRow("床反力", `#${n} 上下ピーク`, r(g.vertical_peak_ratio, 2), "体重比");
      addRow("床反力", `#${n} 上下ピーク→インパクト`, r(g.vertical_peak_before_impact_s, 3), "s");
      addRow("床反力", `#${n} 水平ピーク`, r(g.horizontal_peak_ratio, 2), "体重比");
      addRow("床反力", `#${n} 水平ピーク→インパクト`, r(g.horizontal_peak_before_impact_s, 3), "s");
      if (bio.body_mass_kg) addRow("床反力", `#${n} 上下ピーク(N換算, 参考値)`, Math.round(g.vertical_peak_ratio * bio.body_mass_kg * G), "N");
    });

    addRow("負担", "関節の急停止イベント数", bio.abrupt_stops.length, "回", bio.abrupt_stops.length ? "要確認" : "");
    for (const ev of bio.abrupt_stops.slice(0, 5))
      addRow("負担", `急停止 ${ev.joint} @ ${ev.time_s.toFixed(2)}s`, `${ev.omega_before_dps.toFixed(0)}→${ev.omega_after_dps.toFixed(0)}`, "°/s",
        `減速${ev.decel_dps2.toFixed(0)}°/s², 角度${ev.angle_deg.toFixed(0)}°`);

    for (const [j, v] of Object.entries(bio.symmetry))
      addRow("左右差", `${JOINT_NAMES_JA[j]}の可動域(右/左)`, `${v.rom_right_deg.toFixed(0)} / ${v.rom_left_deg.toFixed(0)}`, "°", `差${v.rom_diff_pct.toFixed(0)}%`);
    return rows;
  }

  // 時系列を CSV にする(Python 版 timeseries_dataframe と同じ列)
  function timeseriesCsv(bio) {
    const cols = { time_sec: bio.t, com_x_m: bio.com.map((c) => c[0]), com_y_m: bio.com.map((c) => c[1]), com_acc_mps2: bio.com_acc, wrist_acc_mps2: bio.wrist_acc };
    Object.assign(cols, bio.signals);
    if (bio.body_mass_kg) {
      cols.grf_vertical_n = bio.grf_ratio.map((g) => g[1] * bio.body_mass_kg * G);
      cols.grf_horizontal_n = bio.grf_ratio.map((g) => Math.hypot(g[0], g[2]) * bio.body_mass_kg * G);
    }
    const names = Object.keys(cols);
    const lines = [names.join(",")];
    for (let i = 0; i < bio.t.length; i++) lines.push(names.map((k) => +cols[k][i].toFixed(6)).join(","));
    return lines.join("\n");
  }

  // ------------------------------------------------------------------
  // 8. 2本のスイングの比較(Python 版 normalize_swing / compare_swing_metrics と同じ)
  // ------------------------------------------------------------------
  const N_PRE = 50, N_POST = 50;
  function normalizeSwing(series, sw, nPre = N_PRE, nPost = N_POST) {
    const at = (x) => {
      const i = Math.floor(x);
      if (i < 0) return series[0];
      if (i >= series.length - 1) return series[series.length - 1];
      return series[i] + (series[i + 1] - series[i]) * (x - i);
    };
    const pre = range(nPre).map((k) => at(sw.start + ((sw.impact - sw.start) * k) / nPre));
    const post = range(nPost + 1).map((k) => at(sw.impact + ((sw.end - sw.impact) * k) / nPost));
    return pre.concat(post);
  }
  // 正規化した位置(0〜100, 50=インパクト)を、インパクトからの秒数に戻す
  function normIndexToTau(idx, sw, fps, nPre = N_PRE, nPost = N_POST) {
    const f = idx < nPre ? sw.start + ((sw.impact - sw.start) * idx) / nPre : sw.impact + ((sw.end - sw.impact) * (idx - nPre)) / nPost;
    return (f - sw.impact) / fps;
  }
  const COMPARE_KEYS = [["肘角度(利き腕)", "{hand}_elbow"], ["膝角度(利き腕側)", "{hand}_knee"], ["手首速度", "wrist_speed"],
    ["体幹の捻り", "twist"], ["体幹の傾き", "trunk_tilt"],
    ["床反力(上下, 体重比)", "grf_vertical_ratio"], ["床反力(水平, 体重比)", "grf_horizontal_ratio"]];
  const MIRROR_SIGN_KEYS = ["twist", "pelvis_yaw", "shoulder_yaw"];
  function swingSeries(bio, sw, key, mirror) {
    const y = normalizeSwing(bio.signals[key.replace("{hand}", bio.hand)], sw);
    return mirror && MIRROR_SIGN_KEYS.includes(key) ? y.map((v) => -v) : y;
  }
  function corrcoef(a, b) {
    const ma = mean(a), mb = mean(b);
    let sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; }
    return sab / Math.sqrt(saa * sbb);
  }
  function compareSwingMetrics(bioA, bioB, ia = 0, ib = 0, mirror = false) {
    const sa = bioA.swings[ia], sb = bioB.swings[ib];
    return COMPARE_KEYS.map(([label, key]) => {
      const a = swingSeries(bioA, sa, key, false), b = swingSeries(bioB, sb, key, mirror);
      const d = a.map((v, i) => v - b[i]);
      return {
        項目: label, RMSE: Math.sqrt(mean(d.map((x) => x * x))),
        相関: std(a) > 1e-9 && std(b) > 1e-9 ? corrcoef(a, b) : NaN, 最大差: max(d.map(Math.abs)),
      };
    });
  }

  // 「気になる差」の目安。この値で割った大きさで違いを並べる。仮の値で、専門家の検証を受けていない
  const COMPARE_THRESHOLDS = { angle: 15, twist: 10, tilt: 10, chain_ms: 30, com_m: 0.05, grf: 0.2 };
  const LM_HAND = (bio) => (bio.hand === "right"
    ? { shoulder: R_SHOULDER, elbow: R_ELBOW, wrist: R_WRIST, hip: R_HIP, knee: R_KNEE }
    : { shoulder: L_SHOULDER, elbow: L_ELBOW, wrist: L_WRIST, hip: L_HIP, knee: L_KNEE });
  const phaseText = (idx) => (idx < 44 ? "打つ前" : idx <= 56 ? "打つ瞬間" : "打ったあと");

  /*
   * 自分(A)と相手(B, お手本や過去の自分)のスイングを比べ、違いを大きい順に並べる。
   * 違いごとに、やさしい言葉の説明・原因の候補(断定しない)・問題の場面(インパクトからの秒数)・
   * 印を付ける関節を返す。比べられないときは comparable=false と理由を返し、違いは指摘しない。
   */
  function compareFindings(bioA, bioB, ia = 0, ib = 0, { mirror = false, refName = "お手本" } = {}) {
    const reasons = [];
    if (!bioA.swings.length) reasons.push("自分の動画でスイングを検出できませんでした。");
    if (!bioB.swings.length) reasons.push("比べる相手の動画でスイングを検出できませんでした。");
    if (bioA.valid_ratio < 0.8) reasons.push(`自分の動画で、主要な関節が見えているコマが${Math.round(bioA.valid_ratio * 100)}%しかありません(8割未満)。`);
    if (bioB.valid_ratio < 0.8) reasons.push(`比べる相手の動画で、主要な関節が見えているコマが${Math.round(bioB.valid_ratio * 100)}%しかありません(8割未満)。`);
    if (bioA.hand !== bioB.hand && !mirror) reasons.push("利き手が違います。左右を反転して比べてください。");
    if (reasons.length) return { comparable: false, reasons, findings: [] };

    const sa = bioA.swings[ia], sb = bioB.swings[ib], T = COMPARE_THRESHOLDS;
    const ser = (key) => [swingSeries(bioA, sa, key, false), swingSeries(bioB, sb, key, mirror)];
    const tauA = (idx) => normIndexToTau(idx, sa, bioA.fps), tauB = (idx) => normIndexToTau(idx, sb, bioB.fps);
    const la = LM_HAND(bioA), lb = LM_HAND(bioB);
    const findings = [];
    const push = (f) => findings.push(Object.assign(f, { ratio: Math.abs(f.diff) / f.threshold }));

    // 関節の角度: 一番ずれた瞬間で比べる
    const ANGLES = [
      { key: "{hand}_elbow", part: "elbow", label: "肘の角度", more: "肘がお手本より伸びています", less: "肘がお手本より曲がっています",
        causes: ["体の回転が小さく、腕の曲げ伸ばしで打っている", "打点が体に近すぎる、または遠すぎる"] },
      { key: "{hand}_shoulder", part: "shoulder", label: "腕の上がり(脇の開き)", more: "脇がお手本より開いています", less: "脇がお手本より閉じています",
        causes: ["打点の高さがお手本と違う", "体の回転の足りない分を腕で補っている"] },
      { key: "{hand}_knee", part: "knee", label: "膝の曲げ", more: "膝がお手本より伸びています(姿勢が高い)", less: "膝がお手本より曲がっています(姿勢が低い)",
        causes: ["構えの高さがお手本と違う", "踏み込みの深さが違う"] },
    ];
    for (const g of ANGLES) {
      const [a, b] = ser(g.key), d = a.map((v, i) => v - b[i]);
      const idx = argmax(d.map(Math.abs));
      push({ key: g.key, label: g.label, unit: "°", threshold: T.angle, diff: d[idx], mine: a[idx], model: b[idx],
        text: `${phaseText(idx)}、${d[idx] > 0 ? g.more : g.less}(差 ${Math.abs(d[idx]).toFixed(0)}°)。`,
        causes: g.causes, tauA: tauA(idx), tauB: tauB(idx), jointsA: [la[g.part]], jointsB: [lb[g.part]] });
    }

    // 体幹の捻り: スイング中の最大の大きさで比べる
    {
      const [a, b] = ser("twist"), pa = max(a.map(Math.abs)), pb = max(b.map(Math.abs)), d = pa - pb;
      const ia2 = argmax(a.map(Math.abs)), ib2 = argmax(b.map(Math.abs));
      push({ key: "twist", label: "体の捻り(肩と骨盤のずれ)", unit: "°", threshold: T.twist, diff: d, mine: pa, model: pb,
        text: d < 0 ? `体の捻りがお手本より小さめです(自分 ${pa.toFixed(0)}° / お手本 ${pb.toFixed(0)}°)。` : `体の捻りがお手本より大きめです(自分 ${pa.toFixed(0)}° / お手本 ${pb.toFixed(0)}°)。`,
        causes: d < 0 ? ["打つ前に肩が十分に入っていない", "骨盤と肩が一緒に回っている"] : ["腰や肩をひねりすぎて、戻すのが遅れている", "体幹への負担が大きくなっている可能性がある"],
        tauA: tauA(ia2), tauB: tauB(ib2), jointsA: [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP], jointsB: [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP] });
    }
    // 体幹の傾き
    {
      const [a, b] = ser("trunk_tilt"), d = a.map((v, i) => v - b[i]), idx = argmax(d.map(Math.abs));
      push({ key: "trunk_tilt", label: "上体の傾き", unit: "°", threshold: T.tilt, diff: d[idx], mine: a[idx], model: b[idx],
        text: `${phaseText(idx)}、上体の傾きがお手本より${d[idx] > 0 ? "大きい(前や横に倒れている)" : "小さい(起きている)"}です(差 ${Math.abs(d[idx]).toFixed(0)}°)。`,
        causes: ["構えの前傾の深さが違う", "打球に合わせて上体が突っ込んでいる、または起き上がっている"],
        tauA: tauA(idx), tauB: tauB(idx), jointsA: [L_SHOULDER, R_SHOULDER], jointsB: [L_SHOULDER, R_SHOULDER] });
    }

    // 運動連鎖: ピークの間隔と順番
    const ca = sa.chain, cb = sb.chain;
    const PAIRS = [
      { label: "骨盤 → 肩の回転のつながり", joint: "shoulder", causes: ["下半身が止まったまま、上体だけで回っている", "骨盤と肩が同時に回っている"] },
      { label: "肩 → 肘のつながり", joint: "elbow", causes: ["体が回る前に肘を先に出している", "腕だけで打っている"] },
      { label: "肘 → 手首のつながり", joint: "wrist", causes: ["手首を早く使いすぎている", "肘の伸ばしと手首の動きが一緒になっている"] },
    ];
    PAIRS.forEach((p, i) => {
      const lA = ca.lags_ms[i], lB = cb.lags_ms[i], d = lA - lB;
      const broken = !ca.pairs_ok[i] && cb.pairs_ok[i];
      const later = CHAIN_ORDER[i + 1];
      const f = { key: `chain_${i}`, label: p.label, unit: "ms", threshold: T.chain_ms, diff: d, mine: lA, model: lB,
        text: broken ? `${p.label}の順番が、お手本と逆になっています(自分は${CHAIN_NAMES_JA[later]}のピークが先)。`
          : `${p.label}の間隔が、お手本より${d < 0 ? "短い" : "長い"}です(自分 ${lA.toFixed(0)}ms / お手本 ${lB.toFixed(0)}ms)。`,
        causes: p.causes, tauA: ca.peak_time_rel_s[later], tauB: cb.peak_time_rel_s[later], jointsA: [la[p.joint]], jointsB: [lb[p.joint]] };
      push(f);
      if (broken) f.ratio = Math.max(f.ratio, 2); // 順番が逆なのは、間隔のずれより重く見る
    });

    // 重心の左右の移動(スイング中の幅)
    {
      const w = (bio, sw) => ptp(bio.com.slice(sw.start, sw.end + 1).map((c) => c[0]));
      const a = w(bioA, sa), b = w(bioB, sb), d = a - b;
      push({ key: "com_x", label: "重心の左右の移動", unit: "m", threshold: T.com_m, diff: d, mine: a, model: b,
        text: `スイング中の重心の左右の移動が、お手本より${d < 0 ? "小さい" : "大きい"}です(自分 ${(a * 100).toFixed(0)}cm / お手本 ${(b * 100).toFixed(0)}cm)。`,
        causes: d < 0 ? ["足を使わず、手で打っている", "踏み込みが小さい"] : ["体が流れて、軸がぶれている", "打ったあとに体勢を戻せていない"],
        tauA: 0, tauB: 0, jointsA: ["com"], jointsB: ["com"] });
    }
    // 床反力(推定)の上下ピーク
    {
      const a = sa.grf.vertical_peak_ratio, b = sb.grf.vertical_peak_ratio, d = a - b;
      push({ key: "grf_v", label: "踏み込みの強さ(床反力の推定)", unit: "体重比", threshold: T.grf, diff: d, mine: a, model: b,
        text: `踏み込みの強さ(推定)が、お手本より${d < 0 ? "弱い" : "強い"}です(自分 ${a.toFixed(2)} / お手本 ${b.toFixed(2)} 体重比)。`,
        causes: d < 0 ? ["足で床を押す動きが小さい", "重心の上下の動きが小さい"] : ["踏み込みが強く、膝や足首への負担が大きい可能性がある"],
        tauA: -sa.grf.vertical_peak_before_impact_s, tauB: -sb.grf.vertical_peak_before_impact_s, jointsA: [L_ANKLE, R_ANKLE], jointsB: [L_ANKLE, R_ANKLE] });
    }

    if (refName !== "お手本") for (const f of findings) f.text = f.text.split("お手本").join(refName);
    findings.sort((x, y) => y.ratio - x.ratio);
    return {
      comparable: true, reasons: [], findings, notable: findings.filter((f) => f.ratio >= 1).slice(0, 3),
      rows: compareSwingMetrics(bioA, bioB, ia, ib, mirror),
      curves: Object.fromEntries(["{hand}_elbow", "twist", "wrist_speed"].map((k) => [k, ser(k)])),
    };
  }

  // テスト用の合成スイング(tests/synthetic_pose.py と同じ動き。ノイズなし・急停止なし)。
  // 本物のお手本がないうちの「仮想お手本」に使う。実在の選手のデータではない
  function virtualModel() {
    const fps = 120, T = 600, IMPACTS = [1.0, 3.0], back = 0.45, PX = 500;
    const step = (t, t0, w) => 0.5 * (1 + Math.tanh((t - t0) / w));
    const rotY = (a, v) => [Math.cos(a) * v[0] + Math.sin(a) * v[2], v[1], -Math.sin(a) * v[0] + Math.cos(a) * v[2]];
    const unit = (v) => scale(v, 1 / (norm3(v) + 1e-12));
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const img = [], wld = [];
    for (let i = 0; i < T; i++) {
      const t = i / fps;
      let pelvis = 0, shoulder = 0, armFwd = 0, elbowDeg = 80;
      for (const imp of IMPACTS) {
        pelvis += (35 * Math.PI / 180) * (step(t, imp - 0.15, 0.05) - step(t, imp + back, 0.15));
        shoulder += (50 * Math.PI / 180) * (step(t, imp - 0.10, 0.05) - step(t, imp + back, 0.15));
        armFwd += (70 * Math.PI / 180) * (step(t, imp - 0.02, 0.04) - step(t, imp + back, 0.15));
        elbowDeg += 85 * (step(t, imp - 0.05, 0.08) - step(t, imp + back, 0.15));
      }
      const P = range(N_LM).map(() => [0, 0, 0]);
      P[L_HIP] = rotY(pelvis, [-0.10, 0, 0]); P[R_HIP] = rotY(pelvis, [0.10, 0, 0]);
      for (const [h, k, a, f] of [[L_HIP, L_KNEE, L_ANKLE, L_FOOT], [R_HIP, R_KNEE, R_ANKLE, R_FOOT]]) {
        P[k] = add(P[h], [0, 0.42, 0]); P[a] = add(P[h], [0, 0.85, 0]); P[f] = add(P[h], [0, 0.88, -0.15]);
      }
      P[L_SHOULDER] = rotY(shoulder, [-0.19, -0.50, 0]); P[R_SHOULDER] = rotY(shoulder, [0.19, -0.50, 0]);
      P[L_EAR] = [-0.08, -0.68, 0]; P[R_EAR] = [0.08, -0.68, 0]; P[0] = [0, -0.66, -0.08];
      const up = unit(rotY(shoulder, [0.2, 0.9, -Math.sin(armFwd)]));
      const elb = add(P[R_SHOULDER], scale(up, 0.30)), th = (elbowDeg * Math.PI) / 180;
      const side = rotY(shoulder, [0, 0, 1]), perp = unit(sub(side, scale(up, dot(side, up))));
      const fore = unit(add(scale(up, -Math.cos(th)), scale(perp, Math.sin(th))));
      const wr = add(elb, scale(fore, 0.26));
      P[R_ELBOW] = elb; P[R_WRIST] = wr; P[R_INDEX] = add(wr, scale(fore, 0.08)); P[R_PINKY] = add(add(wr, scale(fore, 0.07)), [0.01, 0, 0]);
      P[L_ELBOW] = add(P[L_SHOULDER], [-0.05, 0.28, 0.05]); P[L_WRIST] = add(P[L_ELBOW], [-0.02, 0.24, 0.10]);
      P[L_INDEX] = add(P[L_WRIST], [0, 0.08, 0.02]); P[L_PINKY] = add(P[L_WRIST], [0, 0.07, 0.02]);
      const hip = [0.25 * Math.sin((2 * Math.PI * t) / 4), 1.0 + 0.02 * Math.sin(2 * Math.PI * t * 1.5), 0];
      img.push(P.map((p) => { const q = add(p, hip); return [q[0] * PX + 640, q[1] * PX + 100, q[2] * PX, 0.95]; }));
      wld.push(P.map((p) => [p[0], p[1], p[2], 0.95]));
    }
    return { img, wld, fps, videoW: 1280, videoH: 1150 };
  }

  const api = {
    analyzeBiomech, summarize, timeseriesCsv,
    normalizeSwing, normIndexToTau, compareSwingMetrics, compareFindings, virtualModel, COMPARE_THRESHOLDS, savgol1, findPeaks, smooth, derivative, interpolateNans,
    estimateScaleMPerPx, buildMetricPositions, estimateCom, computeJointAngles, rotationSeries, axisMetrics,
    detectSwings, kineticChain, detectAbruptStops, estimateGrf, symmetryReport,
    CHAIN_ORDER, CHAIN_NAMES_JA, JOINT_NAMES_JA, GRF_NOTES, MIN_FPS_FOR_STOPS, POSTHOC_RULES,
    LM: { L_EAR, R_EAR, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE },
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Biomech = api;
})(typeof self !== "undefined" ? self : this);
