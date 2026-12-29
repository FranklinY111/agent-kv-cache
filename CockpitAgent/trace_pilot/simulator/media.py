"""Session-local playback for Beijing and the opt-in CAR-bench media extension."""

from random import Random

from .catalog import MEDIA_TOOLS, ToolError, validate_value
from .media_library import PLAYLISTS, TRACKS


INITIAL_FIELDS = {
    "media": {"type": "string", "enum": ["playing", "paused", "stopped"]},
    "media_id": {"type": "string", "enum": list(TRACKS)},
    "media_position_s": {"type": "integer", "minimum": 0},
    "media_volume": {"type": "integer", "minimum": 0, "maximum": 100},
    "media_muted": {"type": "boolean"},
    "media_mode": MEDIA_TOOLS["set_playback_mode"]["parameters"]["properties"]["mode"],
    "media_favorites": {"type": "array", "items": {"type": "string", "enum": list(TRACKS)}},
}


def summary(key):
    return {field: TRACKS[key][field] for field in ("media_id", "title", "artist")}


def search_media(query=None, artist=None, genre=None, mood=None, detailed_information=False):
    words = (query or "").casefold().split()
    singer = (artist or "").strip().casefold()
    if ((query is not None and not words) or (artist is not None and not singer)
            or not (words or singer or genre or mood)):
        raise ToolError("invalid_media_query", "请提供非空关键词、歌手、曲风或心情。")
    matches = []
    for key, track in TRACKS.items():
        if singer and singer != track["artist"].casefold():
            continue
        if (genre and track["genre"] != genre) or (mood and track["mood"] != mood):
            continue
        fields = ("title", "artist", "album", "genre", "mood")
        text = " ".join(track[field] for field in fields).casefold()
        if all(word in text for word in words):
            matches.append(dict(track) if detailed_information else summary(key))
    return {"matches": matches}


class MediaPlayer:
    def __init__(self, state, initial=None):
        self.state = state
        state.update(media="playing", media_id="song01", media_position_s=0, media_volume=35,
                     media_muted=False, media_mode="repeat_all", media_favorites=[])
        if initial:
            try:
                validate_value(initial, {"type": "object", "properties": INITIAL_FIELDS,
                                         "additionalProperties": False}, "initial")
            except ToolError as exc:
                raise ToolError("invalid_initial", str(exc)) from exc
            state.update(initial)
            state["media_favorites"] = list(dict.fromkeys(state["media_favorites"]))
            if state["media_position_s"] >= self.duration or (state["media"] == "stopped" and state["media_position_s"]):
                raise ToolError("invalid_initial", "初始进度应在曲目时长内，停止状态需从零开始。")
        self._fraction = 0
        self._load("all")

    @property
    def current(self):
        return self.state["media_id"]

    @property
    def duration(self):
        return TRACKS[self.current]["duration_s"]

    @property
    def queue(self):
        return self.state["media_queue"]

    def _playlist(self, key):
        return self.state["media_favorites"] if key == "favorites" else PLAYLISTS[key][1]

    def _load(self, key):
        self.state["media_playlist"] = key
        self._ordered = list(self._playlist(key))
        self._order_queue()

    def _order_queue(self):
        self.state["media_queue"] = self._ordered.copy()
        if self.state["media_mode"] == "shuffle":
            # A local seed keeps replay repeatable without touching other sessions.
            Random(42).shuffle(self.queue)

    def _neighbor(self, step):
        return self.queue[(self.queue.index(self.current) + step) % len(self.queue)]

    def _start(self, key):
        self.state.update(media="playing", media_id=key, media_position_s=0)
        self._fraction = 0

    def advance(self, elapsed):
        """Only the simulated driving clock advances playback. Retain sub-second steps."""
        if self.state["media"] != "playing" or not elapsed:
            return
        seconds = round(self._fraction + elapsed, 6)
        self._fraction = seconds - int(seconds)
        position = self.state["media_position_s"] + int(seconds)
        if self.state["media_mode"] == "repeat_one":
            position %= self.duration
        while position >= self.duration:
            position -= self.duration
            self.state["media_id"] = self._neighbor(1)
        self.state["media_position_s"] = position

    def call(self, name, args):
        if "media_id" in args and args["media_id"] not in TRACKS:
            raise ToolError("unknown_media_id", "曲库中没有这个曲目 ID。")
        handlers = {
            "search_media": search_media, "get_media_status": self.status,
            "control_media": self.control, "set_media_volume": self.volume,
            "seek_media": self.seek, "set_playback_mode": self.mode,
            "get_media_playlists": self.playlists, "play_media_playlist": self.play_playlist,
            "get_media_queue": self.queue_view, "update_media_queue": self.edit_queue,
            "set_media_favorite": self.favorite,
        }
        return handlers[name](**args)

    def status(self):
        state = self.state
        return {"player_state": state["media"], "media_id": self.current, "track": dict(TRACKS[self.current]),
                "position_s": state["media_position_s"], "volume": state["media_volume"],
                "muted": state["media_muted"], "mode": state["media_mode"],
                "favorite": self.current in state["media_favorites"], "playlist_id": state["media_playlist"]}

    def control(self, action, media_id=None):
        if (action == "play") != (media_id is not None):
            raise ToolError("invalid_media_action", "仅 play 操作需要同时提供 media_id。")
        if action == "play":
            if media_id not in self.queue:
                self._load("all")
            self._start(media_id)
        elif action in ("next", "previous"):
            self._start(self._neighbor(1 if action == "next" else -1))
        elif action == "stop":
            self.state.update(media="stopped", media_position_s=0)
            self._fraction = 0
        elif action == "pause" and self.state["media"] == "stopped":
            raise ToolError("missing_media_session", "播放已停止，请先播放一首歌。")
        else:
            self.state["media"] = "paused" if action == "pause" else "playing"
        return {"player_state": self.state["media"], "media_id": self.current}

    def volume(self, volume=None, delta=None, muted=None):
        if (volume is not None and delta is not None) or (volume is None and delta is None and muted is None):
            raise ToolError("invalid_arguments", "请设置音量、音量增减值或静音。音量和增减值不能同时填写。")
        target = self.state["media_volume"] + (delta or 0) if volume is None else volume
        if not 0 <= target <= 100:
            raise ToolError("invalid_arguments", "调整后音量须在 0 至 100 之间。")
        self.state["media_volume"] = target
        if muted is not None:
            self.state["media_muted"] = muted
        return {"volume": target, "muted": self.state["media_muted"]}

    def seek(self, position_s=None, offset_s=None):
        if (position_s is None) == (offset_s is None):
            raise ToolError("invalid_arguments", "请只提供 position_s 或 offset_s 其中一个。")
        if self.state["media"] == "stopped":
            raise ToolError("missing_media_session", "播放已停止，请先播放一首歌。")
        target = self.state["media_position_s"] + offset_s if position_s is None else position_s
        if not 0 <= target < self.duration:
            raise ToolError("invalid_media_position", f"播放位置须在 0 至 {self.duration - 1} 秒之间。")
        self.state["media_position_s"] = target
        self._fraction = 0
        return {"media_id": self.current, "position_s": target, "duration_s": self.duration}

    def mode(self, mode):
        if mode != self.state["media_mode"]:
            self.state["media_mode"] = mode
            self._order_queue()
        return {"mode": mode}

    def playlists(self, playlist_id=None):
        if playlist_id is not None:
            return {"playlist_id": playlist_id, "name": PLAYLISTS[playlist_id][0],
                    "tracks": [summary(key) for key in self._playlist(playlist_id)]}
        return {"playlists": [{"playlist_id": key, "name": item[0], "count": len(self._playlist(key))}
                              for key, item in PLAYLISTS.items()]}

    def play_playlist(self, playlist_id, media_id=None):
        tracks = self._playlist(playlist_id)
        if not tracks:
            raise ToolError("empty_playlist", "歌单为空，请先收藏曲目。")
        if media_id is not None and media_id not in tracks:
            raise ToolError("track_not_in_playlist", "起始曲目不在所选歌单中。")
        self._load(playlist_id)
        self._start(media_id or self.queue[0])
        return {"playlist_id": playlist_id, "media_id": self.current, "count": len(self.queue)}

    def queue_view(self):
        return {"playlist_id": self.state["media_playlist"], "current_index": self.queue.index(self.current),
                "tracks": [summary(key) for key in self.queue]}

    def edit_queue(self, action, media_id):
        if media_id == self.current:
            raise ToolError("current_track", "请先切换歌曲，再编辑这首歌的位置。")
        if action == "remove" and media_id not in self.queue:
            raise ToolError("track_not_in_queue", "该曲目不在当前播放队列中。")
        # Apply edits to both orders so leaving shuffle never discards user changes.
        for queue in (self._ordered, self.queue):
            if media_id in queue:
                queue.remove(media_id)
            if action == "play_next":
                queue.insert(queue.index(self.current) + 1, media_id)
            elif action == "append":
                queue.append(media_id)
        self.state["media_playlist"] = "custom"
        return {"count": len(self.queue), "next_media_id": self._neighbor(1)}

    def favorite(self, favorite, media_id=None):
        key = media_id or self.current
        items = self.state["media_favorites"]
        if favorite and key not in items:
            items.append(key)
        elif not favorite and key in items:
            items.remove(key)
        return {"media_id": key, "favorite": favorite, "count": len(items)}
