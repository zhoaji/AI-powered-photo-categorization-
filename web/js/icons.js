/**
 * Unified High-Precision Vector Icon System (Apple SF-Symbols & macOS Tahoe optical geometry)
 * - Integer-snapped key coordinates & smooth Bezier arcs eliminate 1x-DPI staircase aliasing at 11-16px.
 * - Optical stroke-width scaling keeps small badges crisp and large navigation glyphs refined.
 * - Pure vector Apple Photos multicolor pinwheel mark for infinite-DPI brand rendering.
 */
(() => {
  "use strict";

  const BRAND_PINWHEEL_SVG = `<svg class="brand-pinwheel-svg brand-logo-img" viewBox="0 0 64 64" width="36" height="36" aria-hidden="true" shape-rendering="geometricPrecision">
    <defs>
      <linearGradient id="ag-bg" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#ffffff"/>
        <stop offset="100%" stop-color="#f2f2f7"/>
      </linearGradient>
    </defs>
    <rect x="1" y="1" width="62" height="62" rx="14.5" fill="url(#ag-bg)" stroke="rgba(0,0,0,0.08)" stroke-width="1"/>
    <g transform="translate(32,32)">
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#FF9500" fill-opacity="0.88" transform="rotate(0)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#FFCC00" fill-opacity="0.88" transform="rotate(45)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#34C759" fill-opacity="0.86" transform="rotate(90)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#00C7BE" fill-opacity="0.86" transform="rotate(135)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#007AFF" fill-opacity="0.86" transform="rotate(180)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#5856D6" fill-opacity="0.86" transform="rotate(225)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#AF52DE" fill-opacity="0.86" transform="rotate(270)"/>
      <rect x="-6.5" y="-23" width="13" height="20.5" rx="6.5" fill="#FF3B30" fill-opacity="0.88" transform="rotate(315)"/>
      <circle cx="0" cy="0" r="3.1" fill="#ffffff"/>
    </g>
  </svg>`;

  const ICON_PATHS = {
    // Brand & AI
    logo: `<rect x="3" y="3" width="18" height="18" rx="5"/><circle cx="8.5" cy="8.5" r="1.75"/><path d="M21 15l-4.5-4.5a2 2 0 0 0-2.8 0L5 19"/>`,
    sparkles: `<path d="M12 3l1.9 5.3a2 2 0 0 0 1.2 1.2L20.5 11.4l-5.4 1.9a2 2 0 0 0-1.2 1.2L12 19.8l-1.9-5.3a2 2 0 0 0-1.2-1.2L3.5 11.4l5.4-1.9a2 2 0 0 0 1.2-1.2L12 3Z"/><path d="M19 3v4"/><path d="M21 5h-4"/>`,

    // Library Overview (SF-Symbols crisp geometry, zero jagged micro-dashes)
    grid: `<rect width="7" height="7" x="3" y="3" rx="1.8"/><rect width="7" height="7" x="14" y="3" rx="1.8"/><rect width="7" height="7" x="14" y="14" rx="1.8"/><rect width="7" height="7" x="3" y="14" rx="1.8"/>`,
    live: `<circle cx="12" cy="12" r="2.8"/><circle cx="12" cy="12" r="6.3" stroke-opacity="0.72"/><circle cx="12" cy="12" r="9.8" stroke-opacity="0.38"/>`,
    heic: `<rect width="16" height="18" x="4" y="3" rx="3"/><circle cx="9" cy="9" r="1.5"/><path d="M20 15l-4-4a2 2 0 0 0-2.8 0L6 18"/>`,
    camera: `<path d="M14.5 4h-5L7.5 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3.5L14.5 4Z"/><circle cx="12" cy="13" r="3.25"/>`,
    aperture: `<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v5.3"/><path d="M12 16.2v5.3"/><path d="M2.5 12h5.3"/><path d="M16.2 12h5.3"/>`,
    tag: `<path d="M12.6 2.6A2 2 0 0 0 11.2 2H4a2 2 0 0 0-2 2v7.2a2 2 0 0 0 .6 1.4l8.6 8.6a2.4 2.4 0 0 0 3.4 0l6.6-6.6a2.4 2.4 0 0 0 0-3.4l-8.6-8.6Z"/><circle cx="7.5" cy="7.5" r="1.1" fill="currentColor" stroke="none"/>`,
    untagged: `<circle cx="12" cy="12" r="9.5"/><path d="M9.6 9.4a2.5 2.5 0 0 1 4.9.8c0 1.6-2.5 2.1-2.5 3.6"/><circle cx="12" cy="17.2" r="1" fill="currentColor" stroke="none"/>`,
    trash: `<path d="M4 6h16"/><path d="M18 6v13a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V6"/><path d="M9 6V4a1.5 1.5 0 0 1 1.5-1.5h3A1.5 1.5 0 0 1 15 4v2"/><path d="M10 11v5"/><path d="M14 11v5"/>`,

    // AI Taxonomy Categories
    user: `<circle cx="12" cy="8" r="3.8"/><path d="M5.5 19.5a6.5 6.5 0 0 1 13 0"/>`,
    users: `<circle cx="9" cy="8" r="3.3"/><path d="M3 19.5a6 6 0 0 1 12 0"/><circle cx="16.5" cy="8.5" r="2.6"/><path d="M16.5 14a4.8 4.8 0 0 1 4.5 5.5"/>`,
    smartphone: `<rect width="13" height="19" x="5.5" y="2.5" rx="2.8"/><path d="M10.5 18h3"/>`,
    fileText: `<path d="M14.5 2.5H6a2 2 0 0 0-2 2v15a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8l-5.5-5.5Z"/><path d="M14 2.5V8h5.5"/><path d="M8 13h8"/><path d="M8 17h5.5"/>`,
    mountain: `<path d="M8.5 4.5 14 14l3-4 4.5 9.5h-19L8.5 4.5Z"/>`,
    paw: `<circle cx="8.5" cy="6.5" r="1.6"/><circle cx="15.5" cy="6.5" r="1.6"/><circle cx="5" cy="11" r="1.5"/><circle cx="19" cy="11" r="1.5"/><path d="M12 11.5c2.5 0 4.6 2 4.6 4.4 0 1.7-1.3 3-3 3-1 0-1.6-.4-1.6-.4s-.6.4-1.6.4c-1.7 0-3-1.3-3-3 0-2.4 2.1-4.4 4.6-4.4Z"/>`,
    leaf: `<path d="M11 20A7 7 0 0 1 9.8 6.2C15.2 5.1 17 4.5 19 2.5c1 2 2 4.1 2 7.8 0 5.4-4.6 9.7-10 9.7Z"/><path d="M3 20.5c.4-2.8 2.2-5 5.2-5.7 2.2-.5 4.3-1.8 5.3-2.8"/>`,
    cloud: `<path d="M17.5 18.5H8.5a6 6 0 1 1 5.8-7.6h1.2a4.2 4.2 0 1 1 2 7.6Z"/>`,
    plane: `<path d="M21 15.5v-2l-7.5-4.5V4a1.5 1.5 0 0 0-3 0v5L3 13.5v2l7.5-2.2V18l-2.2 1.6V21l3.7-1.1 3.7 1.1v-1.4L13.5 18v-4.7L21 15.5Z"/>`,
    utensils: `<path d="M4 3v6a3 3 0 0 0 3 3v9"/><path d="M7 3v6"/><path d="M10 3v6a3 3 0 0 1-3 3"/><path d="M17 3c-2 0-3.5 2-3.5 5v5h3.5v8"/><path d="M17 3v18"/>`,

    // Locations & Folders
    map: `<path d="M3 6.2 9 3.5l6 2.7 6-2.7v14.3l-6 2.7-6-2.7-6 2.7V6.2Z"/><path d="M9 3.5v14.3"/><path d="M15 6.2v14.3"/>`,
    globe: `<circle cx="12" cy="12" r="9.5"/><ellipse cx="12" cy="12" rx="4.2" ry="9.5"/><path d="M2.8 12h18.4"/>`,
    crosshair: `<circle cx="12" cy="12" r="8.5"/><path d="M21.5 12h-3.5"/><path d="M6 12H2.5"/><path d="M12 6V2.5"/><path d="M12 21.5V18"/>`,
    bot: `<rect width="16" height="12" x="4" y="8" rx="3.2"/><path d="M12 4v4"/><circle cx="12" cy="3.5" r="1"/><path d="M2 14h2"/><path d="M20 14h2"/><path d="M9.2 13v2"/><path d="M14.8 13v2"/>`,
    power: `<path d="M12 3v9"/><path d="M18 6.8a8.5 8.5 0 1 1-12 0"/>`,
    mapPin: `<path d="M19.5 10c0 5-6 10-7.5 11.4C10.5 20 4.5 15 4.5 10a7.5 7.5 0 1 1 15 0Z"/><circle cx="12" cy="10" r="2.6"/>`,
    home: `<path d="M3.5 10 12 3l8.5 7v9.5a1.8 1.8 0 0 1-1.8 1.8H5.3a1.8 1.8 0 0 1-1.8-1.8V10Z"/><path d="M9.5 21.3v-7h5v7"/>`,
    compass: `<circle cx="12" cy="12" r="9.5"/><polygon points="15.8 8.2 13.8 13.8 8.2 15.8 10.2 10.2 15.8 8.2"/>`,
    folder: `<path d="M20 19.5a2 2 0 0 0 2-2V8.5a2 2 0 0 0-2-2h-7.8a2 2 0 0 1-1.6-.8L9.5 4.3A2 2 0 0 0 7.9 3.5H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16Z"/>`,
    folderPlus: `<path d="M20 19.5a2 2 0 0 0 2-2V8.5a2 2 0 0 0-2-2h-7.8a2 2 0 0 1-1.6-.8L9.5 4.3A2 2 0 0 0 7.9 3.5H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16Z"/><path d="M12 10.2v5.6"/><path d="M9.2 13h5.6"/>`,
    hardDrive: `<rect x="2.5" y="5.5" width="19" height="13" rx="2.5"/><path d="M2.5 13h19"/><circle cx="6.5" cy="16" r="1" fill="currentColor" stroke="none"/><circle cx="10" cy="16" r="1" fill="currentColor" stroke="none"/>`,

    // Controls, Actions & Navigation (Smooth macOS geometry — zero gear micro-tooth aliasing)
    search: `<circle cx="10.8" cy="10.8" r="7.2"/><path d="M20.2 20.2 16 16"/>`,
    sliders: `<path d="M4 6h10"/><path d="M18 6h2"/><circle cx="16" cy="6" r="2"/><path d="M4 12h4"/><path d="M12 12h8"/><circle cx="10" cy="12" r="2"/><path d="M4 18h10"/><path d="M18 18h2"/><circle cx="16" cy="18" r="2"/>`,
    settings: `<circle cx="12" cy="12" r="3.2"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.2a1.7 1.7 0 0 0-1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.2a1.7 1.7 0 0 0 1.5-1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3h.1a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.2a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8v.1a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.2a1.7 1.7 0 0 0-1.4 1Z"/>`,
    cpu: `<rect width="15" height="15" x="4.5" y="4.5" rx="2.5"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M9 2v2.5"/><path d="M15 2v2.5"/><path d="M9 19.5V22"/><path d="M15 19.5V22"/><path d="M2 9h2.5"/><path d="M2 15h2.5"/><path d="M19.5 9H22"/><path d="M19.5 15H22"/>`,
    play: `<polygon points="6.5 4 19.5 12 6.5 20 6.5 4"/>`,
    stop: `<rect width="13" height="13" x="5.5" y="5.5" rx="2.2"/>`,
    zap: `<path d="M13 2.5 4.5 13.5H12l-1 8 8.5-11H12l1-8Z"/>`,
    refresh: `<path d="M20.5 11a8.5 8.5 0 0 0-14.8-5.7L3.5 7.5"/><path d="M3.5 3.5v4h4"/><path d="M3.5 13a8.5 8.5 0 0 0 14.8 5.7l2.2-2.2"/><path d="M20.5 20.5v-4h-4"/>`,
    merge: `<path d="M8 6.5 12 2.5l4 4"/><path d="M12 2.5V13a4 4 0 0 1-1.2 2.8L4.5 21.5"/><path d="M19.5 21.5 14.8 17"/>`,
    copy: `<rect width="13" height="13" x="8" y="8" rx="2.4"/><path d="M5 15.5H4.5a2 2 0 0 1-2-2v-9a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2V5"/>`,
    layers: `<polygon points="12 3 21 7.5 12 12 3 7.5 12 3"/><path d="M3 12.5 12 17l9-4.5"/><path d="M3 17 12 21.5 21 17"/>`,
    edit: `<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7.5 18.5l-4 1 1-4L16.5 3.5Z"/>`,
    plus: `<path d="M5 12h14"/><path d="M12 5v14"/>`,
    minus: `<path d="M5 12h14"/>`,
    check: `<path d="M19.5 6.5 9.2 16.8 4.5 12.1"/>`,
    close: `<path d="M17.5 6.5 6.5 17.5"/><path d="M6.5 6.5l11 11"/>`,
    ban: `<circle cx="12" cy="12" r="9.5"/><path d="M5.3 5.3l13.4 13.4"/>`,
    lock: `<rect width="16" height="10.5" x="4" y="10.5" rx="2.2"/><path d="M7.5 10.5V7a4.5 4.5 0 0 1 9 0v3.5"/>`,
    undo: `<path d="M3.5 7.5v5.5H9"/><path d="M20.5 17a8.5 8.5 0 0 0-14.2-6.2L3.5 13"/>`,
    info: `<circle cx="12" cy="12" r="9.5"/><path d="M12 16v-4.2"/><circle cx="12" cy="8" r="1" fill="currentColor" stroke="none"/>`,
    sun: `<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2"/><path d="M12 19.5v2"/><path d="M5.3 5.3l1.4 1.4"/><path d="M17.3 17.3l1.4 1.4"/><path d="M2.5 12h2"/><path d="M19.5 12h2"/><path d="M6.7 17.3l-1.4 1.4"/><path d="M18.7 5.3l-1.4 1.4"/>`,
    moon: `<path d="M12.5 3a6.5 6.5 0 0 0 8.5 8.5A9 9 0 1 1 12.5 3Z"/>`,
    chevronLeft: `<path d="M14.5 18 8.5 12l6-6"/>`,
    chevronRight: `<path d="M9.5 18l6-6-6-6"/>`,
    chevronUp: `<path d="M18 14.5 12 8.5l-6 6"/>`,
    chevronDown: `<path d="M6 9.5l6 6 6-6"/>`,
    maximize: `<path d="M8 3.5H5.5a2 2 0 0 0-2 2V8"/><path d="M20.5 8V5.5a2 2 0 0 0-2-2H16"/><path d="M3.5 16v2.5a2 2 0 0 0 2 2H8"/><path d="M16 20.5h2.5a2 2 0 0 0 2-2V16"/>`,
    shieldCheck: `<path d="M19.5 12.5c0 4.8-3.4 7.3-7.5 8.8-4.1-1.5-7.5-4-7.5-8.8V5.8L12 2.8l7.5 3v6.7Z"/><path d="M9 12.2l2 2 4.2-4.2"/>`,
    key: `<circle cx="8" cy="15.5" r="5"/><path d="M20.5 3 11.5 12"/><path d="M15.5 8l3 3 2-2-3-3"/>`,
    logOut: `<path d="M9 20.5H5.5a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2H9"/><path d="M16 16.8 20.8 12 16 7.2"/><path d="M20.5 12H9"/>`,
    upload: `<path d="M20.5 15v3.5a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2V15"/><path d="M16.8 8 12 3.2 7.2 8"/><path d="M12 3.5v11.5"/>`,
    userPlus: `<circle cx="9" cy="8" r="3.6"/><path d="M3 19.5a6 6 0 0 1 12 0"/><path d="M19 8.5v5"/><path d="M16.5 11h5"/>`,
    mail: `<rect width="19" height="15" x="2.5" y="4.5" rx="2.2"/><path d="M3 7l9 6 9-6"/>`,
    download: `<path d="M20.5 15v3.5a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2V15"/><path d="M7.2 10.2 12 15l4.8-4.8"/><path d="M12 14.8V3.5"/>`,
  };

  // Map backend taxonomy category keys -> modern icon key & concise UI display label
  const CATEGORY_META = {
    "人物": { icon: "user", label: "人物", tone: "blue" },
    "合照": { icon: "users", label: "合照", tone: "indigo" },
    "是否手机截图": { icon: "smartphone", label: "手机截图", tone: "slate" },
    "文档": { icon: "fileText", label: "文档", tone: "amber" },
    "风景": { icon: "mountain", label: "风景", tone: "emerald" },
    "宠物": { icon: "paw", label: "宠物", tone: "orange" },
    "植物": { icon: "leaf", label: "植物", tone: "green" },
    "天空": { icon: "cloud", label: "天空", tone: "sky" },
    "旅游照片": { icon: "plane", label: "旅行", tone: "cyan" },
    "美食/饮品": { icon: "utensils", label: "美食饮品", tone: "rose" },
  };

  function opticalStrokeWidth(px) {
    if (px <= 12) return "2.05";
    if (px <= 15) return "1.9";
    if (px <= 20) return "1.78";
    return "1.65";
  }

  function svgIcon(name, size = 16, extraClass = "") {
    if (name === "brandPinwheel") {
      return BRAND_PINWHEEL_SVG;
    }
    const px = Math.max(10, Math.round(Number(size) || 16));
    const body = ICON_PATHS[name] || ICON_PATHS.tag;
    const cls = extraClass ? `ui-svg-icon ${extraClass}` : "ui-svg-icon";
    const sw = opticalStrokeWidth(px);
    return `<svg class="${cls}" width="${px}" height="${px}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" shape-rendering="geometricPrecision" aria-hidden="true">${body}</svg>`;
  }

  function categoryIconSvg(catName, size = 15) {
    const meta = CATEGORY_META[catName];
    return svgIcon(meta ? meta.icon : "tag", size);
  }

  function categoryDisplayLabel(catName) {
    const meta = CATEGORY_META[catName];
    return meta ? meta.label : catName;
  }

  function categoryTone(catName) {
    const meta = CATEGORY_META[catName];
    return meta ? meta.tone : "blue";
  }

  // Hydrate static HTML elements bearing data-icon="name"
  function hydrateStaticIcons(root = document) {
    root.querySelectorAll("[data-icon]").forEach((node) => {
      const name = node.getAttribute("data-icon");
      const size = Number(node.getAttribute("data-icon-size") || 16);
      node.innerHTML = svgIcon(name, size);
    });
  }

  window.StudioIcons = {
    svg: svgIcon,
    catSvg: categoryIconSvg,
    catLabel: categoryDisplayLabel,
    catTone: categoryTone,
    hydrate: hydrateStaticIcons,
  };
})();
