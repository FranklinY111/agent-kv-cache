import {drawIcon, icon} from "./icons.js";
import {download} from "./testing.js";

const $ = id => document.getElementById(id);
const time = seconds => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

function label(button, text, glyph) {
  button.title = text;
  button.setAttribute("aria-label", text);
  if (glyph) drawIcon(button.querySelector("i"), glyph);
}

export function installMedia({tool, perform, showToast, showJson, selectOptions, el}) {
  let state, library, tracks, source, playlist, hits;
  const list = $("track-list");
  // Slider changes can arrive while the preceding tool is still in flight.
  let pending = Promise.resolve();
  function enqueue(operation) {
    pending = pending.then(() => perform(operation));
    return pending;
  }
  const send = (name, args) => enqueue(() => tool(name, args));
  const control = (action, media_id) => send("control_media", {action, media_id});

  function clearSearch() {
    hits = null;
    $("media-query").value = "";
    list.scrollTop = 0;
  }

  function reset(data) {
    library = data;
    tracks = new Map(data.tracks.map(track => [track.media_id, track]));
    source = "all";
    playlist = [...tracks.keys()];
    const options = data.playlists.map(({playlist_id, name}) => [playlist_id, name]);
    options.splice(1, 0, ["queue", "播放队列"]);
    selectOptions($("media-source"), options);
    clearSearch();
  }

  function chooseSource(key) {
    return enqueue(async () => {
      const result = key === "queue" ? await tool("get_media_queue")
        : await tool("get_media_playlists", {playlist_id: key});
      playlist = result.tracks.map(track => track.media_id);
      source = key;
      clearSearch();
    });
  }

  function row(key, index) {
    const track = tracks.get(key);
    const current = key === state.media_id;
    const favorite = state.media_favorites.includes(key);
    const name = `${track.artist}的《${track.title}》`;
    const entry = el("div", "track-row");
    entry.dataset.current = current;
    const play = el("button", "track-play");
    label(play, `播放${name} · ${key}`);
    play.onclick = () => {
      if (source === "queue" || source === "all") control("play", key);
      else send("play_media_playlist", {playlist_id: source, media_id: key});
    };
    const title = el("span", "track-name");
    title.append(el("strong", "", track.title), el("small", "", track.artist));
    play.append(current ? icon(state.media === "playing" ? "voice" : "music") : el("span", "serial", String(index + 1).padStart(2, "0")),
      title, el("span", "track-style", `${track.genre} · ${track.mood}`), el("code", "", key), el("small", "", time(track.duration_s)));
    const heart = el("button", "track-heart");
    heart.append(icon("heart"));
    heart.setAttribute("aria-pressed", favorite);
    label(heart, (favorite ? "取消收藏" : "收藏") + name);
    heart.onclick = () => send("set_media_favorite", {favorite: !favorite, media_id: key});
    const edit = el("button", "track-edit");
    const remove = source === "queue";
    edit.append(icon(remove ? "close" : "enqueue"));
    label(edit, (remove ? "从队列移除" : "下一首播放") + name);
    edit.disabled = current;
    edit.onclick = () => enqueue(async () => {
      await tool("update_media_queue", {action: remove ? "remove" : "play_next", media_id: key});
      showToast(remove ? `已移除《${track.title}》` : `已把《${track.title}》排在当前曲目之后`);
    });
    entry.append(play, heart, edit);
    return entry;
  }

  function renderList() {
    // Queue and favorites can change through other tools while this list is open.
    let keys = source === "queue" ? state.media_queue : source === "favorites" ? state.media_favorites : playlist;
    if (hits) keys = keys.filter(key => hits.has(key));
    $("media-source").value = source;
    $("media-count").textContent = `${keys.length} 首`;
    $("media-clear").hidden = !hits;
    $("media-play-list").hidden = !!hits || source === "queue" || !keys.length;
    $("media-caption").textContent = source === "queue" ? "按切歌顺序排列" : "点击曲目播放";
    const focused = document.activeElement;
    const active = list.contains(focused) ? focused.getAttribute("aria-label") : null;
    list.replaceChildren(...keys.map(row));
    if (active) [...list.querySelectorAll("button")].find(b => b.getAttribute("aria-label") === active)?.focus({preventScroll:true});
    if (!keys.length) list.append(el("p", "empty", hits ? "当前列表没有匹配的曲目。" : "还没有收藏，点击曲目旁的爱心即可添加。"));
  }

  function render(current) {
    state = current;
    const {track, media, media_queue: queue, media_muted: muted} = state;
    const playing = media === "playing";
    const favorite = state.media_favorites.includes(track.media_id);
    $("media-state").textContent = {playing: "正在播放", paused: "已暂停", stopped: "已停止"}[media];
    $("track-title").textContent = track.title;
    $("track-artist").textContent = `${track.artist} · ${track.album}`;
    $("track-tags").textContent = `${track.genre} · ${track.mood} · ${track.media_id}`;
    $("media-seek").disabled = media === "stopped";
    $("media-seek").max = track.duration_s - 1;
    $("media-seek").value = state.media_position_s;
    $("track-position").textContent = time(state.media_position_s);
    $("track-duration").textContent = time(track.duration_s);
    $("media-volume").value = state.media_volume;
    $("volume-label").textContent = `${state.media_volume}%`;
    $("media-mode").value = state.media_mode;
    $("media-mute").setAttribute("aria-pressed", muted);
    $("media-favorite").setAttribute("aria-pressed", favorite);
    label($("media-favorite"), favorite ? "取消收藏当前曲目" : "收藏当前曲目");
    label($("media-mute"), muted ? "取消静音" : "静音", muted ? "muted" : "volume");
    label($("media-toggle"), playing ? "暂停" : "继续播放", playing ? "pause" : "play");
    const next = tracks.get(queue[(queue.indexOf(track.media_id) + 1) % queue.length]);
    $("media-upcoming").querySelector("span").textContent = `下一首 · ${next.title} / ${next.artist}`;
    renderList();
  }

  $("media-toggle").onclick = () => enqueue(() => tool("control_media", {action: state.media === "playing" ? "pause" : "resume"}));
  for (const action of ["previous", "next", "stop"]) $("media-" + action).onclick = () => control(action);
  $("media-favorite").onclick = () => enqueue(() => tool("set_media_favorite", {favorite: !state.media_favorites.includes(state.media_id)}));
  $("media-status").onclick = () => enqueue(async () => showJson("播放状态", await tool("get_media_status")));
  $("media-mode").onchange = e => send("set_playback_mode", {mode: e.target.value});
  $("media-mute").onclick = () => enqueue(() => tool("set_media_volume", {muted: !state.media_muted}));
  $("media-volume").oninput = e => { $("volume-label").textContent = e.target.value + "%"; };
  $("media-volume").onchange = e => send("set_media_volume", {volume: e.target.valueAsNumber});
  $("media-seek").oninput = e => { $("track-position").textContent = time(e.target.valueAsNumber); };
  $("media-seek").onchange = e => send("seek_media", {position_s: e.target.valueAsNumber});
  $("media-upcoming").onclick = async () => {
    await chooseSource("queue");
    list.querySelector('[data-current="true"]')?.scrollIntoView({block:"nearest"});
  };
  $("media-source").onchange = e => chooseSource(e.target.value);
  $("media-play-list").onclick = () => send("play_media_playlist", {playlist_id: source});
  $("media-download").onclick = () => download("media-library.json", library.tracks);
  $("media-clear").onclick = () => { clearSearch(); renderList(); };
  $("media-query").oninput = e => { if (hits && !e.target.value) $("media-clear").click(); };
  $("media-search").onsubmit = event => {
    event.preventDefault();
    const query = $("media-query").value.trim();
    if (!query) return $("media-clear").click();
    enqueue(async () => {
      const {matches} = await tool("search_media", {query});
      hits = new Set(matches.map(track => track.media_id));
      list.scrollTop = 0;
    });
  };
  return {reset, render};
}
