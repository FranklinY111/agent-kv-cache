const paths = {
  music: '<path d="M9 18V5l11-2v13M9 9l11-2"/><ellipse cx="6" cy="18" rx="3" ry="2.5"/><ellipse cx="17" cy="16" rx="3" ry="2.5"/>',
  queue: '<path d="M3 6h13M3 12h8M3 18h6M17 18V9l4-1"/><ellipse cx="14" cy="18" rx="3" ry="2.5"/>',
  enqueue: '<path d="M3 6h15M3 12h9M3 18h6M18 12v9m-4.5-4.5h9"/>',
  previous: '<path d="m19 6-9 6 9 6zM6 6v12"/>',
  pause: '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2"/>',
  heart: '<path d="M12 20 4 12a5 5 0 0 1 7-7l1 1 1-1a5 5 0 0 1 7 7z"/>',
  volume: '<path d="M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8m3-11q6 7 0 14"/>',
  muted: '<path d="M3 9h4l5-5v16l-5-5H3zM16 9l6 6m0-6-6 6"/>',
  voice: '<path d="M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4"/>',
  database: '<ellipse cx="12" cy="5.5" rx="8" ry="3.1"/><path d="M4 5.5v13c0 4 16 4 16 0v-13M4 12c0 4 16 4 16 0"/>',
  terminal: '<rect x="2.5" y="4" width="19" height="16" rx="3"/><path d="m7 9 3 3-3 3m6 0h4"/>',
  gauge: '<path d="M3 17a10 10 0 1 1 18 0H3ZM12 14l4-6M6 12h1M12 6v1M18 12h-1"/>',
  expand: '<path d="M4 9V4h5M4 15v5h5M20 9V4h-5M20 15v5h-5"/>',
  upload: '<path d="M12 15V3m-5 5 5-5 5 5M4 16v4h16v-4"/>',
  checklist: '<path d="M11 6h10M11 12h10M11 18h10M3 6l1 1 3-3M3 12l1 1 3-3M3 18l1 1 3-3"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  brand: '<path d="M4.5 16.5 8 7.2a2 2 0 0 1 1.9-1.3h4.2a2 2 0 0 1 1.9 1.3l3.5 9.3M6.4 13h11.2M9.5 18.5h5"/><circle cx="12" cy="4" r="1.2"/>',
  grid: '<rect x="3.5" y="3.5" width="7" height="7" rx="1.4"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.4"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.4"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.4"/>',
  navigation: '<path d="m20.5 3.5-5.7 17-3.9-7.4-7.4-4z"/>',
  car: '<path d="M5 17v2m14-2v2M5 11l2-5h10l2 5m-14 0h14c1.1 0 2 1 2 2.1V17H3v-3.9C3 12 3.9 11 5 11Zm1 3h2m8 0h2"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  code: '<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-14-4 16"/>',
  reset: '<path d="M3 11a9 9 0 1 1 2 6m-2-6V5m0 6h6"/>',
  pin: '<path d="M19 10c0 5-7 10.5-7 10.5S5 15 5 10a7 7 0 1 1 14 0Z"/><circle cx="12" cy="10" r="2.3"/>',
  traffic: '<path d="M5 17v-3m4 3v-7m4 7V7m4 10V4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  minus: '<path d="M5 12h14"/>',
  focus: '<circle cx="12" cy="12" r="6.5"/><circle cx="12" cy="12" r="2.4"/><path d="M12 2v3.5m0 13V22M2 12h3.5m13 0H22"/>',
  route: '<circle cx="6" cy="17" r="2.5"/><circle cx="18" cy="7" r="2.5"/><path d="M8.5 17h8.2a2.5 2.5 0 0 0 0-5H7.3a2.5 2.5 0 0 1 0-5h8.2"/>',
  bolt: '<path d="m13.5 2-8 11H11l-.5 9 8-11H13l.5-9Z"/>',
  parking: '<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M10 16V8h3a2.5 2.5 0 0 1 0 5h-3"/>',
  coffee: '<path d="M3 11h14v3a6 6 0 0 1-6 6H9a6 6 0 0 1-6-6zm14 0h2a2.5 2.5 0 0 1 0 5h-2M6 4v3m4-4v4m4-3v3"/>',
  workflow: '<rect x="8" y="3" width="8" height="6" rx="2"/><rect x="3" y="15" width="7" height="6" rx="2"/><rect x="14" y="15" width="7" height="6" rx="2"/><path d="M12 9v3m-5 3v-3h10v3"/>',
  flag: '<path d="M5 21V4m.2 1c5-4 8 4 14 0v11c-6 4-9-4-14 0"/>',
  chevron: '<path d="m7 10 5 5 5-5"/>',
  arrow: '<path d="m10 6 6 6-6 6"/>',
  "arrow-up-right": '<path d="M6 18 18 6M7 6h11v11"/>',
  play: '<path d="m8 5 12 7-12 7Z" fill="currentColor" stroke="none"/>',
  step: '<path d="m5 6 9 6-9 6zM18 6v12"/>',
  search: '<circle cx="10.5" cy="10.5" r="5.5"/><path d="m15 15 5 5"/>',
  battery: '<rect x="2.5" y="7" width="17" height="10" rx="2"/><path d="M22 10v4M6 10h8v4H6z"/>',
  thermo: '<path d="M10 14.5V6a2 2 0 0 1 4 0v8.5a4 4 0 1 1-4 0Zm2-5v8"/>',
  cloud: '<path d="M6 18a4 4 0 1 1 .8-7.9A5.5 5.5 0 0 1 17 11.3 3.5 3.5 0 1 1 1.4 6.7H6Z"/>',
  sliders: '<path d="M6 3v7m0 4v7m6-18v11m0 4v3m6-18v3m0 4v11"/><circle cx="6" cy="12" r="2"/><circle cx="12" cy="16" r="2"/><circle cx="18" cy="8" r="2"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 16v4h16v-4"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  calendar: '<rect x="4" y="5" width="16" height="16" rx="2"/><path d="M8 3v4m8-4v4M4 10h16m-11 5h2m3 0h2"/>',
  fan: '<circle cx="12" cy="12" r="2"/><path d="M12 10c-2-3-1-7 2-7 4 0 4 5 0 8m0 1c4-1 7 1 6 4-1 3-6 3-8-2m-1 0c-2 4-6 5-7 2-2-3 2-6 6-5"/>',
  window: '<path d="M4 18h16l-2.5-11H8zM5.5 14h13"/>',
  light: '<path d="M13 5c-5 0-7 3-7 7s2 7 7 7zM17 6l4-2m-4 6 4-1m-4 5 4 1m-4 3 4 2"/>',
  seats: '<path d="M7 4h4l2 10h5l2 5H8L5 8z"/>',
};

export function drawIcon(element, name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = paths[name] || paths.pin;
  element.replaceChildren(svg);
  return element;
}

export function icon(name) {
  const element = document.createElement("i");
  element.className = "icon";
  return drawIcon(element, name);
}
