/*
 * ball.js
 * サーブの球の軌道と着地点。引き継ぎ「卓球フォーム解析」(2026-12-28)B の方法を、ブラウザで動くようにしたもの。
 *
 * 1. 卓球台の四隅(画面上の点)から射影変換を求め、台の上の点を台の座標(メートル)に直す。
 *    台の座標: X = 横(0〜1.525m、カメラから見て左が0)、Y = 縦(0〜2.74m、カメラに近い端が0)。ネットは Y = 1.37m。
 * 2. 各コマで「球の色で、前のコマから動いた小さなかたまり」を探し、つないで軌道にする。
 * 3. 画面の上で球が下向きから上向きに変わった所をバウンドとし、台の上なら着地点として台の座標に直す。
 *    バウンドは台の面の上で起きるので、1台のカメラでも位置が決まる(空中の球の高さは分からない)。
 * 4. 球が途切れた所でサーブを区切り、相手コートでのバウンドの回数から結果を分ける。
 *
 * 限界: カメラは固定。球が手やラケットに隠れたり、照明で色が変わると見失う。判定は確認する場所の候補。
 */
(function (root) {
  "use strict";
  const TABLE_W = 1.525, TABLE_L = 2.74, NET_Y = TABLE_L / 2;

  // ------------------------------------------------------------------
  // 射影変換(4点の対応から 3×3 の行列)
  // ------------------------------------------------------------------
  function solve(A, b) {
    const n = A.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-12) throw new Error("四隅の位置が一直線に並んでいます。もう一度合わせてください。");
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }
  function homography(src, dst) {
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [X, Y] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -x * X, -y * X]); b.push(X);
      A.push([0, 0, 0, x, y, 1, -x * Y, -y * Y]); b.push(Y);
    }
    const h = solve(A, b);
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
  }
  function applyH(H, [x, y]) {
    const w = H[2][0] * x + H[2][1] * y + H[2][2];
    return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
  }
  function invert3(m) {
    const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
    const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, det = a * A + b * B + c * C;
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
  }
  // 画面上の4点を、手前左・手前右・奥右・奥左の順に並べる(画面で下にある2点が手前)
  function orderCorners(pts) {
    const s = [...pts].sort((p, q) => q[1] - p[1]);
    const near = s.slice(0, 2).sort((p, q) => p[0] - q[0]), far = s.slice(2).sort((p, q) => p[0] - q[0]);
    return [near[0], near[1], far[1], far[0]];
  }
  function tableFromCorners(pts) {
    const c = orderCorners(pts);
    const H = homography(c, [[0, 0], [TABLE_W, 0], [TABLE_W, TABLE_L], [0, TABLE_L]]);
    return { corners: c, H, Hinv: invert3(H) };
  }
  const onTable = ([X, Y], margin = 0.03) => X >= -margin && X <= TABLE_W + margin && Y >= -margin && Y <= TABLE_L + margin;

  // ------------------------------------------------------------------
  // 球の候補を探す(1コマ分。rgba は縮小した画像の画素)
  // ------------------------------------------------------------------
  const COLOR = {
    white: (r, g, b) => r > 165 && g > 165 && b > 165 && Math.max(r, g, b) - Math.min(r, g, b) < 60,
    orange: (r, g, b) => r > 150 && g > 50 && g < 190 && b < 110 && r - g > 35 && r - b > 80,
  };
  function findBlobs(rgba, prev, w, h, { color = "white", roi = [0, 0, w, h], minArea = 2, maxArea = 400, motion = 40 } = {}) {
    const isBall = COLOR[color] || COLOR.white;
    const [x0, y0, x1, y1] = roi.map(Math.round), mask = new Uint8Array(w * h);
    for (let y = Math.max(0, y0); y < Math.min(h, y1); y++) for (let x = Math.max(0, x0); x < Math.min(w, x1); x++) {
      const i = y * w + x, k = i * 4;
      if (!isBall(rgba[k], rgba[k + 1], rgba[k + 2])) continue;
      if (prev) { // 動いていない白い物(台の線、壁など)は除く
        const d = Math.abs(rgba[k] - prev[k]) + Math.abs(rgba[k + 1] - prev[k + 1]) + Math.abs(rgba[k + 2] - prev[k + 2]);
        if (d < motion) continue;
      }
      mask[i] = 1;
    }
    const blobs = [], stack = [];
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] !== 1) continue;
      let n = 0, sx = 0, sy = 0, minx = w, maxx = 0, miny = h, maxy = 0;
      mask[i] = 2; stack.push(i);
      while (stack.length) {
        const j = stack.pop(), x = j % w, y = (j / w) | 0;
        n++; sx += x; sy += y;
        if (x < minx) minx = x; if (x > maxx) maxx = x; if (y < miny) miny = y; if (y > maxy) maxy = y;
        for (const q of [j - 1, j + 1, j - w, j + w]) if (q >= 0 && q < mask.length && mask[q] === 1 && Math.abs((q % w) - x) <= 1) { mask[q] = 2; stack.push(q); }
      }
      const bw = maxx - minx + 1, bh = maxy - miny + 1;
      // 球らしい形: 面積がほどよく、極端に細長くない(動きでぶれた分は許す)
      if (n >= minArea && n <= maxArea && Math.max(bw, bh) <= 4 * Math.min(bw, bh) + 2) blobs.push({ x: sx / n, y: sy / n, area: n });
    }
    return blobs;
  }

  // ------------------------------------------------------------------
  // 軌道にする: 前の動きから次の位置を予想し、近い候補をつなぐ
  // ------------------------------------------------------------------
  function track(blobsPerFrame, { maxJump = 40, maxGap = 3 } = {}) {
    const pts = [];
    let last = null, vel = [0, 0], gap = 0;
    blobsPerFrame.forEach((blobs, f) => {
      let best = null;
      if (last) {
        const g = f - last.f, px = last.x + vel[0] * g, py = last.y + vel[1] * g;
        let bd = maxJump * g;
        for (const b of blobs) { const d = Math.hypot(b.x - px, b.y - py); if (d < bd) { bd = d; best = b; } }
      }
      if (!best && blobs.length && (!last || gap > maxGap)) best = blobs.reduce((a, b) => (b.area > a.area ? b : a)); // 新しく見つけ直す
      if (best) {
        if (last && f - last.f <= maxGap + 1) vel = [(best.x - last.x) / (f - last.f), (best.y - last.y) / (f - last.f)];
        else vel = [0, 0];
        last = { f, x: best.x, y: best.y }; pts.push(last); gap = 0;
      } else gap++;
    });
    return pts;
  }

  // 球が途切れた所で区切る(サーブごと)
  function segment(pts, fps, gapSec = 0.4, minLen = 6) {
    const segs = [];
    let cur = [];
    for (const p of pts) {
      if (cur.length && p.f - cur[cur.length - 1].f > gapSec * fps) { if (cur.length >= minLen) segs.push(cur); cur = []; }
      cur.push(p);
    }
    if (cur.length >= minLen) segs.push(cur);
    return segs;
  }

  // バウンド: 画面の上で、球の縦の動きが急に上向きに変わった所(重力だけなら、なめらかに下向きへ変わる)。
  // 台の奥では、球が奥へ進むと画面の上へ動くので、「一番下の点」ではなく「動きの急な変化」で見る。
  // thr: 上向きへの変化の大きさ(ピクセル/コマ)。小さすぎると、ぶれをバウンドと取り違える
  function bounces(seg, { thr = 2, minSep = 4 } = {}) {
    const vy = (i, j) => (seg[j].y - seg[i].y) / (seg[j].f - seg[i].f);
    const kink = seg.map((p, i) => (i >= 2 && i < seg.length - 2 ? vy(i - 2, i) - vy(i, i + 2) : 0));
    const out = [];
    for (let i = 2; i < seg.length - 2; i++) {
      if (kink[i] < thr || kink[i] < kink[i - 1] || kink[i] < kink[i + 1]) continue;
      if (out.length && seg[i].f - out[out.length - 1].f < minSep) continue;
      out.push(seg[i]);
    }
    return out;
  }

  /*
   * サーブごとの結果。serverNear: サーブを打つ人がカメラに近い側なら true。
   * - 相手コートで1回バウンドして、そのまま台の外へ: 長い
   * - 相手コートで2回以上バウンド: 短い(台上で止まる)
   * - 相手コートにバウンドしない: ネット(入らない)
   * - 相手コートの最初のバウンドがネットから20cm以内: ネット際
   */
  // 台の真ん中あたりの 1m が画面で何ピクセルか(画面の大きさに合わせた目安に使う)
  function pxPerMeter(table) {
    const a = applyH(table.Hinv, [0, NET_Y]), b = applyH(table.Hinv, [TABLE_W, NET_Y]);
    return Math.hypot(b[0] - a[0], b[1] - a[1]) / TABLE_W;
  }
  // fps は実際の時間のフレームレート(スローなら倍率をかけたもの)。scale は検出した画像から元の画面への倍率
  function analyzeServes(pts, fps, table, serverNear, scale = 1) {
    const toTable = (p) => applyH(table.H, [p.x * scale, p.y * scale]);
    const thr = Math.max(1.5, (pxPerMeter(table) / scale) * 1.0 / fps); // 縦の速さが 1m/s 以上、急に上向きに変わったもの
    const receiverSide = ([, Y]) => (serverNear ? Y > NET_Y : Y < NET_Y);
    return segment(pts, fps).map((seg) => {
      const bs = bounces(seg, { thr }).map((p) => ({ ...p, table: toTable(p) })).filter((b) => onTable(b.table, 0.05));
      const recv = bs.filter((b) => receiverSide(b.table)), own = bs.filter((b) => !receiverSide(b.table));
      let result;
      if (!recv.length) result = "ネット(相手コートに入らない)";
      else if (recv.length >= 2) result = "短い(台上で2回以上バウンド)";
      else result = "長い(1バウンドで台の外へ)";
      const first = recv[0] || null;
      const nearNet = first && Math.abs(first.table[1] - NET_Y) < 0.2;
      return {
        start: seg[0].f, end: seg[seg.length - 1].f, points: seg, bounces: bs, ownBounces: own.length, recvBounces: recv.length,
        landing: first ? first.table : null, result: nearNet ? result + "・ネット際" : result,
        // 着地点を、相手のエンドラインとサイドラインからの距離(cm)で
        landing_cm: first ? { from_end: Math.round((serverNear ? TABLE_L - first.table[1] : first.table[1]) * 100), from_left: Math.round(first.table[0] * 100) } : null,
      };
    });
  }

  const api = { TABLE_W, TABLE_L, NET_Y, pxPerMeter, homography, applyH, invert3, orderCorners, tableFromCorners, onTable, findBlobs, track, segment, bounces, analyzeServes };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Ball = api;
})(typeof self !== "undefined" ? self : this);
