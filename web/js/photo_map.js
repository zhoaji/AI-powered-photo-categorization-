/**
 * Immich-Style Interactive Slippy Photo Map & Dynamic Spatial Marker Clustering Engine (v8)
 * - Powered by local NVMe-cached keyless multi-provider tile proxy (/api/v1/studio/map/tiles/{style}/{z}/{x}/{y}):
 *   1. gaode: 高德中文标准地图 (200ms 极速中文国界/省市/道路/POI + 自动 WGS-84 ↔ GCJ-02 纠偏，z<=2 无缝衔接全球底图)
 *   2. immich: 全球清新地图 (Immich 同款薄荷绿陆地 + 浅蓝海洋全球无缝地形街景)
 *   3. satellite: 高清卫星实景影像
 *   4. osm: OpenStreetMap 开源全球街景
 * - Dynamic viewport min-zoom & Mercator polar clamping so the map ALWAYS fills 100% of the canvas
 *   with zero blank top/bottom sky bands on any 1080p/2K/4K display.
 * - Built-in offline vector coastline fallback when completely air-gapped with empty tile cache.
 */
(() => {
  "use strict";

  const TILE_SIZE = 256;
  const ABS_MIN_ZOOM = 2.0;
  const MAX_ZOOM = 18;

  const TILE_STYLES = {
    gaode: {
      name: "中文地图",
      oceanBg: "#a3ccff",
      landStroke: "rgba(100, 116, 139, 0.35)",
      landFill: "#faf7f0",
      useGcj02: true,
    },
    immich: {
      name: "全球清新",
      oceanBg: "#b6ddf0",
      landStroke: "rgba(71, 135, 98, 0.35)",
      landFill: "#dcead5",
      useGcj02: false,
    },
    satellite: {
      name: "卫星实景",
      oceanBg: "#0b1d33",
      landStroke: "rgba(125, 211, 252, 0.28)",
      landFill: "#1a332a",
      useGcj02: false,
    },
    osm: {
      name: "开源街景",
      oceanBg: "#aad3df",
      landStroke: "rgba(100, 116, 139, 0.35)",
      landFill: "#f2efe9",
      useGcj02: false,
    },
  };

  // ==================== WGS-84 <-> GCJ-02 Datum Conversion (for Gaode Mainland China Alignment) ====================
  const PI = Math.PI;
  const AXIS = 6378245.0;
  const EE = 0.00669342162296594323;

  function isInMainlandChina(lat, lon) {
    // Coarse mainland bounding check excluding HK/Macau/Taiwan/overseas islands where WGS is needed or marginal
    if (lon < 73.66 || lon > 135.05 || lat < 18.15 || lat > 53.55) return false;
    // Exclude Taiwan island bbox so Taiwan markers stay exact
    if (lon >= 119.9 && lon <= 122.2 && lat >= 21.8 && lat <= 25.4) return false;
    return true;
  }

  function _transformLat(x, y) {
    let ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x));
    ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0;
    ret += ((20.0 * Math.sin(y * PI) + 40.0 * Math.sin((y / 3.0) * PI)) * 2.0) / 3.0;
    ret += ((160.0 * Math.sin((y / 12.0) * PI) + 320 * Math.sin((y * PI) / 30.0)) * 2.0) / 3.0;
    return ret;
  }

  function _transformLon(x, y) {
    let ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * Math.sqrt(Math.abs(x));
    ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0;
    ret += ((20.0 * Math.sin(x * PI) + 40.0 * Math.sin((x / 3.0) * PI)) * 2.0) / 3.0;
    ret += ((150.0 * Math.sin((x / 12.0) * PI) + 300.0 * Math.sin((x / 30.0) * PI)) * 2.0) / 3.0;
    return ret;
  }

  function wgs84ToGcj02(lat, lon) {
    if (!isInMainlandChina(lat, lon)) return [lat, lon];
    let dLat = _transformLat(lon - 105.0, lat - 35.0);
    let dLon = _transformLon(lon - 105.0, lat - 35.0);
    const radLat = (lat / 180.0) * PI;
    let magic = Math.sin(radLat);
    magic = 1 - EE * magic * magic;
    const sqrtMagic = Math.sqrt(magic);
    dLat = (dLat * 180.0) / (((AXIS * (1 - EE)) / (magic * sqrtMagic)) * PI);
    dLon = (dLon * 180.0) / ((AXIS / sqrtMagic) * Math.cos(radLat) * PI);
    return [lat + dLat, lon + dLon];
  }

  function gcj02ToWgs84(lat, lon) {
    if (!isInMainlandChina(lat, lon)) return [lat, lon];
    const [gLat, gLon] = wgs84ToGcj02(lat, lon);
    return [lat * 2 - gLat, lon * 2 - gLon];
  }

  // Simplified continental outlines for 100% air-gapped empty-cache fallback
  const OFFLINE_POLYGONS = [
    [[-10,36],[0,43],[10,54],[28,70],[65,72],[105,74],[140,68],[170,64],[145,46],[130,42],[122,39],[121,31],[114,22],[109,18],[104,10],[98,16],[88,22],[78,8],[68,24],[56,26],[44,12],[34,30],[26,37],[14,38],[-6,36]],
    [[-17,15],[-6,35],[12,37],[33,31],[43,12],[51,11],[41,-15],[32,-28],[19,-35],[12,-17],[9,4],[-8,5],[-17,15]],
    [[-166,64],[-140,70],[-95,72],[-62,60],[-55,47],[-75,35],[-81,25],[-97,26],[-105,19],[-83,9],[-79,9],[-92,15],[-110,24],[-124,40],[-135,56],[-162,59],[-166,64]],
    [[-79,9],[-62,10],[-50,0],[-35,-7],[-39,-20],[-53,-34],[-68,-54],[-75,-46],[-71,-18],[-81,-5],[-79,9]],
    [[114,-22],[130,-12],[142,-11],[153,-27],[147,-38],[131,-32],[115,-34],[114,-22]],
    [[130,31],[137,35],[141,41],[145,44],[140,36],[131,31]],
    [[120.1,22.0],[121.9,25.2],[121.5,22.5],[120.1,22.0]],
    [[108.6,18.2],[110.9,20.0],[110.4,18.4],[108.6,18.2]],
  ];

  function clampLat(lat) {
    return Math.max(-85.0511, Math.min(85.0511, Number(lat) || 0));
  }

  function lonToWorldX(lon, zoom) {
    const scale = TILE_SIZE * Math.pow(2, zoom);
    return ((Number(lon) + 180) / 360) * scale;
  }

  function latToWorldY(lat, zoom) {
    const clamped = clampLat(lat);
    const rad = (clamped * Math.PI) / 180;
    const scale = TILE_SIZE * Math.pow(2, zoom);
    return ((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * scale;
  }

  function worldXToLon(wx, zoom) {
    const scale = TILE_SIZE * Math.pow(2, zoom);
    let lon = (wx / scale) * 360 - 180;
    while (lon > 180) lon -= 360;
    while (lon < -180) lon += 360;
    return lon;
  }

  function worldYToLat(wy, zoom) {
    const scale = TILE_SIZE * Math.pow(2, zoom);
    const n = Math.PI - (2 * Math.PI * wy) / scale;
    return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
  }

  class StudioPhotoMap {
    constructor(opts) {
      this.container = opts.container;
      this.canvas = opts.canvas;
      this.markersLayer = opts.markersLayer;
      this.onSelectCluster = opts.onSelectCluster || (() => {});
      this.onPickCoordinate = opts.onPickCoordinate || (() => {});
      this.onStyleChange = opts.onStyleChange || (() => {});

      this.ctx = this.canvas.getContext("2d");
      this.styleKey = "gaode";
      this.centerLat = 32.5;
      this.centerLon = 107.5;
      this.zoom = 4.2;

      this.points = [];
      this.clusters = [];
      this.activeClusterKey = "";
      this.pinPickMode = false;

      this.tileCache = new Map();
      this.tileFailCount = 0;
      this.tileOkCount = 0;

      this._w = 800;
      this._h = 600;
      this._dpr = 1;
      this._dragging = false;
      this._dragMoved = false;
      this._lastX = 0;
      this._lastY = 0;
      this._rafId = 0;
      this._animFrame = 0;

      this._bindInteractions();
    }

    _getMinZoom() {
      // Ensure 256 * 2^zoom is ALWAYS >= viewport height so top/bottom never show empty space beyond +/-85.05 deg!
      const h = Math.max(360, this._h || this.container.clientHeight || 600);
      const needed = Math.log2(h / TILE_SIZE) + 0.04;
      return Math.max(ABS_MIN_ZOOM, Math.ceil(needed * 20) / 20);
    }

    _clampViewport() {
      const minZ = this._getMinZoom();
      if (this.zoom < minZ) this.zoom = minZ;
      if (this.zoom > MAX_ZOOM) this.zoom = MAX_ZOOM;

      const worldH = TILE_SIZE * Math.pow(2, this.zoom);
      const halfH = (this._h || 600) / 2;
      if (worldH <= this._h + 2) {
        this.centerLat = 0;
      } else {
        const wy = latToWorldY(this.centerLat, this.zoom);
        const clampedWy = Math.max(halfH, Math.min(worldH - halfH, wy));
        this.centerLat = clampLat(worldYToLat(clampedWy, this.zoom));
      }
      this.centerLon = worldXToLon(lonToWorldX(this.centerLon, this.zoom), this.zoom);
    }

    _projectPointLatLon(wgsLat, wgsLon) {
      const style = TILE_STYLES[this.styleKey];
      if (style && style.useGcj02 && Math.floor(this.zoom) >= 3) {
        return wgs84ToGcj02(wgsLat, wgsLon);
      }
      return [wgsLat, wgsLon];
    }

    _unprojectMapLatLon(mapLat, mapLon) {
      const style = TILE_STYLES[this.styleKey];
      if (style && style.useGcj02 && Math.floor(this.zoom) >= 3) {
        return gcj02ToWgs84(mapLat, mapLon);
      }
      return [mapLat, mapLon];
    }

    setStyle(styleKey) {
      if (!TILE_STYLES[styleKey]) return;
      this.styleKey = styleKey;
      this.tileFailCount = 0;
      this.onStyleChange(styleKey, TILE_STYLES[styleKey].name);
      this.requestRender(true);
    }

    cycleStyle() {
      const order = ["gaode", "immich", "satellite", "osm"];
      const next = order[(order.indexOf(this.styleKey) + 1) % order.length];
      this.setStyle(next);
      return TILE_STYLES[next].name;
    }

    setPinPickMode(enabled) {
      this.pinPickMode = Boolean(enabled);
      this.container.classList.toggle("map-pick-cursor", this.pinPickMode);
    }

    setPoints(points, autoFit = false) {
      this.points = Array.isArray(points) ? points : [];
      this._resizeCanvas();
      this._clampViewport();
      if (autoFit && this.points.length > 0) {
        this.fitAllPoints(false);
      } else {
        this.requestRender(true);
      }
    }

    fitAllPoints(animate = true) {
      this._resizeCanvas();
      const minZ = this._getMinZoom();
      if (!this.points.length) {
        this.flyTo(33.5, 106.5, Math.max(4.2, minZ), animate);
        return;
      }
      if (this.points.length === 1) {
        this.flyTo(this.points[0].lat, this.points[0].lon, 10.5, animate);
        return;
      }

      let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
      for (const p of this.points) {
        if (p.lat < minLat) minLat = p.lat;
        if (p.lat > maxLat) maxLat = p.lat;
        if (p.lon < minLon) minLon = p.lon;
        if (p.lon > maxLon) maxLon = p.lon;
      }

      const cLat = (minLat + maxLat) / 2;
      const cLon = (minLon + maxLon) / 2;
      const w = Math.max(320, this._w - 150);
      const h = Math.max(240, this._h - 150);

      let bestZ = minZ;
      for (let z = 13.5; z >= minZ; z -= 0.5) {
        const dx = Math.abs(lonToWorldX(maxLon, z) - lonToWorldX(minLon, z));
        const dy = Math.abs(latToWorldY(minLat, z) - latToWorldY(maxLat, z));
        if (dx <= w && dy <= h) {
          bestZ = z;
          break;
        }
      }
      this.flyTo(cLat, cLon, Math.min(12.5, Math.max(minZ, bestZ)), animate);
    }

    flyTo(lat, lon, targetZoom, animate = true) {
      cancelAnimationFrame(this._animFrame);
      this._resizeCanvas();
      const minZ = this._getMinZoom();
      const [projLat, projLon] = this._projectPointLatLon(clampLat(lat), Number(lon) || 0);
      const endZ = Math.max(minZ, Math.min(MAX_ZOOM, targetZoom));

      // Pre-clamp target lat at endZ so animation lands smoothly inside valid Mercator bounds
      const endWorldH = TILE_SIZE * Math.pow(2, endZ);
      const halfH = this._h / 2;
      const rawEndWy = latToWorldY(projLat, endZ);
      const clampedEndWy = endWorldH <= this._h + 2 ? endWorldH / 2 : Math.max(halfH, Math.min(endWorldH - halfH, rawEndWy));
      const endLat = clampLat(worldYToLat(clampedEndWy, endZ));
      const endLon = projLon;

      if (!animate) {
        this.centerLat = endLat;
        this.centerLon = endLon;
        this.zoom = endZ;
        this._clampViewport();
        this.requestRender(true);
        return;
      }

      const startLat = this.centerLat;
      const startLon = this.centerLon;
      const startZ = this.zoom;
      const t0 = performance.now();
      const dur = 340;

      const step = (now) => {
        const t = Math.min(1, (now - t0) / dur);
        const ease = 1 - Math.pow(1 - t, 3);
        this.centerLat = startLat + (endLat - startLat) * ease;
        this.centerLon = startLon + (endLon - startLon) * ease;
        this.zoom = startZ + (endZ - startZ) * ease;
        this._clampViewport();
        this._renderFrame(t >= 1);
        if (t < 1) {
          this._animFrame = requestAnimationFrame(step);
        }
      };
      this._animFrame = requestAnimationFrame(step);
    }

    zoomBy(delta) {
      this.flyTo(this.centerLat, this.centerLon, this.zoom + delta, true);
    }

    resize() {
      this._resizeCanvas();
      this._clampViewport();
      this.requestRender(true);
    }

    requestRender(rebuildMarkers = true) {
      if (this._rafId) cancelAnimationFrame(this._rafId);
      this._rafId = requestAnimationFrame(() => {
        this._rafId = 0;
        this._renderFrame(rebuildMarkers);
      });
    }

    _resizeCanvas() {
      const w = this.container.clientWidth || 800;
      const h = this.container.clientHeight || 600;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
        this.canvas.width = Math.floor(w * dpr);
        this.canvas.height = Math.floor(h * dpr);
        this.canvas.style.width = `${w}px`;
        this.canvas.style.height = `${h}px`;
      }
      this._dpr = dpr;
      this._w = w;
      this._h = h;
    }

    _bindInteractions() {
      this.canvas.addEventListener("mousedown", (e) => {
        if (e.button !== 0) return;
        cancelAnimationFrame(this._animFrame);
        this._dragging = true;
        this._dragMoved = false;
        this._lastX = e.clientX;
        this._lastY = e.clientY;
      });

      window.addEventListener("mousemove", (e) => {
        if (!this._dragging) return;
        const dx = e.clientX - this._lastX;
        const dy = e.clientY - this._lastY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) this._dragMoved = true;
        this._lastX = e.clientX;
        this._lastY = e.clientY;

        const cx = lonToWorldX(this.centerLon, this.zoom) - dx;
        const cy = latToWorldY(this.centerLat, this.zoom) - dy;
        this.centerLon = worldXToLon(cx, this.zoom);
        this.centerLat = clampLat(worldYToLat(cy, this.zoom));
        this._clampViewport();
        this._renderFrame(true);
      });

      window.addEventListener("mouseup", (e) => {
        if (!this._dragging) return;
        const wasClick = !this._dragMoved && e.target === this.canvas;
        this._dragging = false;

        if (wasClick && this.pinPickMode) {
          const rect = this.container.getBoundingClientRect();
          const sx = e.clientX - rect.left;
          const sy = e.clientY - rect.top;
          const wx = lonToWorldX(this.centerLon, this.zoom) + (sx - this._w / 2);
          const wy = latToWorldY(this.centerLat, this.zoom) + (sy - this._h / 2);
          const rawLat = clampLat(worldYToLat(wy, this.zoom));
          const rawLon = worldXToLon(wx, this.zoom);
          const [wgsLat, wgsLon] = this._unprojectMapLatLon(rawLat, rawLon);
          this.onPickCoordinate(Number(wgsLat.toFixed(5)), Number(wgsLon.toFixed(5)));
        }
      });

      this.container.addEventListener(
        "wheel",
        (e) => {
          if (
            e.target.closest(".map-photo-drawer") ||
            e.target.closest(".map-pin-drawer") ||
            e.target.closest(".map-style-bar")
          ) {
            return;
          }
          e.preventDefault();
          cancelAnimationFrame(this._animFrame);
          this._resizeCanvas();
          const rect = this.container.getBoundingClientRect();
          const mx = e.clientX - rect.left;
          const my = e.clientY - rect.top;

          const minZ = this._getMinZoom();
          const oldZ = this.zoom;
          const step = e.deltaY < 0 ? 0.5 : -0.5;
          const newZ = Math.max(minZ, Math.min(MAX_ZOOM, +(oldZ + step).toFixed(2)));
          if (newZ === oldZ) return;

          const cursorWxOld = lonToWorldX(this.centerLon, oldZ) + (mx - this._w / 2);
          const cursorWyOld = latToWorldY(this.centerLat, oldZ) + (my - this._h / 2);
          const cursorLat = worldYToLat(cursorWyOld, oldZ);
          const cursorLon = worldXToLon(cursorWxOld, oldZ);

          const newCenterWx = lonToWorldX(cursorLon, newZ) - (mx - this._w / 2);
          const newCenterWy = latToWorldY(cursorLat, newZ) - (my - this._h / 2);

          this.zoom = newZ;
          this.centerLon = worldXToLon(newCenterWx, newZ);
          this.centerLat = clampLat(worldYToLat(newCenterWy, newZ));
          this._clampViewport();
          this.requestRender(true);
        },
        { passive: false }
      );
    }

    _getTileImage(styleKey, z, x, y) {
      const n = Math.pow(2, z);
      const wrappedX = ((x % n) + n) % n;
      if (y < 0 || y >= n) return null;

      // gaode z<=2 shares immich global tiles
      const effStyle = styleKey === "gaode" && z <= 2 ? "immich" : styleKey;
      const key = `${effStyle}:${z}:${wrappedX}:${y}`;
      let entry = this.tileCache.get(key);
      if (entry) return entry;

      const url = `/api/v1/studio/map/tiles/${effStyle}/${z}/${wrappedX}/${y}`;
      const img = new Image();
      img.decoding = "async";
      entry = { img, loaded: false, failed: false };
      img.onload = () => {
        entry.loaded = true;
        this.tileOkCount++;
        this.requestRender(false);
      };
      img.onerror = () => {
        entry.failed = true;
        this.tileFailCount++;
        this.requestRender(false);
      };
      img.src = url;

      if (this.tileCache.size > 560) {
        const firstKey = this.tileCache.keys().next().value;
        this.tileCache.delete(firstKey);
      }
      this.tileCache.set(key, entry);
      return entry;
    }

    _tryDrawParentPlaceholder(ctx, styleKey, intZ, tx, ty, dx, dy, scaledTile) {
      for (let delta = 1; delta <= 2; delta++) {
        const pZ = intZ - delta;
        if (pZ < 2) break;
        const div = 1 << delta;
        const pN = 1 << pZ;
        const pTx = (((Math.floor(tx / div) % pN) + pN) % pN);
        const pTy = Math.floor(ty / div);
        if (pTy < 0 || pTy >= pN) continue;
        const effStyle = styleKey === "gaode" && pZ <= 2 ? "immich" : styleKey;
        const pEntry = this.tileCache.get(`${effStyle}:${pZ}:${pTx}:${pTy}`);
        if (pEntry && pEntry.loaded) {
          const subSize = TILE_SIZE / div;
          const subX = (((tx % div) + div) % div) * subSize;
          const subY = (((ty % div) + div) % div) * subSize;
          ctx.drawImage(
            pEntry.img,
            subX,
            subY,
            subSize,
            subSize,
            dx,
            dy,
            scaledTile + 0.7,
            scaledTile + 0.7
          );
          return true;
        }
      }
      return false;
    }

    _drawOfflineVectorFallback(ctx, w, h, centerWx, centerWy) {
      const style = TILE_STYLES[this.styleKey] || TILE_STYLES.gaode;
      ctx.fillStyle = style.landFill;
      ctx.strokeStyle = style.landStroke;
      ctx.lineWidth = 1.2;

      const worldWidth = TILE_SIZE * Math.pow(2, this.zoom);
      for (const wrapOffset of [-worldWidth, 0, worldWidth]) {
        for (const poly of OFFLINE_POLYGONS) {
          ctx.beginPath();
          poly.forEach(([lon, lat], idx) => {
            const sx = lonToWorldX(lon, this.zoom) - centerWx + w / 2 + wrapOffset;
            const sy = latToWorldY(lat, this.zoom) - centerWy + h / 2;
            if (idx === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
      }
    }

    _renderFrame(rebuildMarkers = true) {
      this._resizeCanvas();
      this._clampViewport();
      const ctx = this.ctx;
      const dpr = this._dpr;
      const w = this._w;
      const h = this._h;
      const style = TILE_STYLES[this.styleKey] || TILE_STYLES.gaode;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.fillStyle = style.oceanBg;
      ctx.fillRect(0, 0, w, h);

      const intZ = Math.max(2, Math.min(MAX_ZOOM, Math.floor(this.zoom)));
      const scaleFactor = Math.pow(2, this.zoom - intZ);
      const scaledTile = TILE_SIZE * scaleFactor;

      const centerWxInt = lonToWorldX(this.centerLon, intZ) * scaleFactor;
      const centerWyInt = latToWorldY(this.centerLat, intZ) * scaleFactor;

      const topLeftWx = centerWxInt - w / 2;
      const topLeftWy = centerWyInt - h / 2;

      const startTileX = Math.floor(topLeftWx / scaledTile);
      const endTileX = Math.floor((topLeftWx + w) / scaledTile);
      const startTileY = Math.floor(topLeftWy / scaledTile);
      const endTileY = Math.floor((topLeftWy + h) / scaledTile);

      let anyTileDrawn = false;
      const maxTileIdx = Math.pow(2, intZ);

      for (let tx = startTileX; tx <= endTileX; tx++) {
        for (let ty = startTileY; ty <= endTileY; ty++) {
          if (ty < 0 || ty >= maxTileIdx) continue;
          const dx = tx * scaledTile - topLeftWx;
          const dy = ty * scaledTile - topLeftWy;
          const entry = this._getTileImage(this.styleKey, intZ, tx, ty);

          if (entry && entry.loaded) {
            ctx.drawImage(entry.img, dx, dy, scaledTile + 0.65, scaledTile + 0.65);
            anyTileDrawn = true;
          } else if (this._tryDrawParentPlaceholder(ctx, this.styleKey, intZ, tx, ty, dx, dy, scaledTile)) {
            anyTileDrawn = true;
          }
        }
      }

      if (!anyTileDrawn && this.tileFailCount > 4 && this.tileOkCount === 0) {
        const cWx = lonToWorldX(this.centerLon, this.zoom);
        const cWy = latToWorldY(this.centerLat, this.zoom);
        this._drawOfflineVectorFallback(ctx, w, h, cWx, cWy);
      }

      ctx.restore();

      if (rebuildMarkers) {
        this._rebuildAndMountClusters();
      } else {
        this._repositionMountedClusters();
      }
    }

    _computeScreenPos(wgsLat, wgsLon) {
      const [mLat, mLon] = this._projectPointLatLon(wgsLat, wgsLon);
      const cWx = lonToWorldX(this.centerLon, this.zoom);
      const cWy = latToWorldY(this.centerLat, this.zoom);
      const worldW = TILE_SIZE * Math.pow(2, this.zoom);

      let dx = lonToWorldX(mLon, this.zoom) - cWx;
      if (dx > worldW / 2) dx -= worldW;
      if (dx < -worldW / 2) dx += worldW;

      const x = this._w / 2 + dx;
      const y = this._h / 2 + (latToWorldY(mLat, this.zoom) - cWy);
      return { x, y };
    }

    _rebuildAndMountClusters() {
      const radiusPx = this.zoom >= 13 ? 34 : 58;
      const rSq = radiusPx * radiusPx;
      const clusters = [];

      for (const pt of this.points) {
        const pos = this._computeScreenPos(pt.lat, pt.lon);
        if (pos.x < -90 || pos.x > this._w + 90 || pos.y < -90 || pos.y > this._h + 90) {
          continue;
        }
        let bestCluster = null;
        let bestDistSq = rSq;
        for (const cl of clusters) {
          const ddx = pos.x - cl.x;
          const ddy = pos.y - cl.y;
          const d2 = ddx * ddx + ddy * ddy;
          if (d2 <= bestDistSq) {
            bestDistSq = d2;
            bestCluster = cl;
          }
        }
        if (bestCluster) {
          const n = bestCluster.items.length;
          bestCluster.x = (bestCluster.x * n + pos.x) / (n + 1);
          bestCluster.y = (bestCluster.y * n + pos.y) / (n + 1);
          bestCluster.lat = (bestCluster.lat * n + pt.lat) / (n + 1);
          bestCluster.lon = (bestCluster.lon * n + pt.lon) / (n + 1);
          bestCluster.items.push(pt);
          bestCluster.locationNames.add(pt.location_name || "地点");
        } else {
          clusters.push({
            key: `cl_${pt.id}`,
            x: pos.x,
            y: pos.y,
            lat: pt.lat,
            lon: pt.lon,
            cover: pt,
            items: [pt],
            locationNames: new Set([pt.location_name || "地点"]),
          });
        }
      }

      this.clusters = clusters;
      this.markersLayer.innerHTML = "";
      const frag = document.createDocumentFragment();

      clusters.forEach((cl) => {
        const count = cl.items.length;
        const locList = Array.from(cl.locationNames);
        const titleLabel =
          locList.length === 1 ? locList[0] : `${locList[0]} 等 ${locList.length} 处`;
        const isActive = this.activeClusterKey === cl.key;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.dataset.clkey = cl.key;
        btn.style.left = `${Math.round(cl.x)}px`;
        btn.style.top = `${Math.round(cl.y)}px`;

        const showPhotoAvatar = count === 1 || isActive || (locList.length === 1 && count <= 3);

        if (showPhotoAvatar) {
          btn.className = `immich-marker immich-avatar-marker ${isActive ? "active" : ""}`;
          btn.innerHTML = `
            <div class="immich-avatar-ring">
              <img src="${cl.cover.thumbnail_url}" loading="lazy" alt="" />
            </div>
            ${count > 1 ? `<span class="immich-corner-count">${count}</span>` : ""}
            <div class="immich-marker-tooltip">${titleLabel} · ${count} 张</div>
          `;
        } else {
          let sizePx = Math.min(58, 36 + Math.round(Math.log10(count + 1) * 14));
          if (sizePx % 2 !== 0) sizePx += 1;
          btn.className = `immich-marker immich-count-marker ${isActive ? "active" : ""}`;
          btn.style.width = `${sizePx}px`;
          btn.style.height = `${sizePx}px`;
          btn.innerHTML = `
            <span class="immich-count-num">${count}</span>
            <div class="immich-hover-card">
              <img src="${cl.cover.thumbnail_url}" loading="lazy" alt="" />
              <div class="ihc-meta">
                <strong>${titleLabel}</strong>
                <span>${count} 张照片 · 点击查看</span>
              </div>
            </div>
          `;
        }

        btn.addEventListener("click", (e) => {
          e.stopPropagation();
          this.activeClusterKey = cl.key;
          this.markersLayer.querySelectorAll(".immich-marker").forEach((m) => {
            m.classList.toggle("active", m.dataset.clkey === cl.key);
          });
          this.onSelectCluster({
            key: cl.key,
            title: titleLabel,
            locationNames: locList,
            lat: cl.lat,
            lon: cl.lon,
            count,
            items: cl.items,
            currentZoom: this.zoom,
          });
        });

        frag.appendChild(btn);
      });

      this.markersLayer.appendChild(frag);
    }

    _repositionMountedClusters() {
      for (const cl of this.clusters) {
        const pos = this._computeScreenPos(cl.lat, cl.lon);
        const node = this.markersLayer.querySelector(`[data-clkey="${CSS.escape(cl.key)}"]`);
        if (node) {
          node.style.left = `${Math.round(pos.x)}px`;
          node.style.top = `${Math.round(pos.y)}px`;
        }
      }
    }
  }

  window.StudioPhotoMap = StudioPhotoMap;
})();
