import unittest

from trace_pilot.world import MEDIA_LIBRARY
from trace_pilot.simulator.catalog import MEDIA_TOOLS, REGISTERED_TOOLS, ToolError
from trace_pilot.simulator.media_library import PLAYLISTS, TRACKS
from trace_pilot.simulator.profiles import ChineseWorld, functions
from trace_pilot.simulator.world import Simulation


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.world = Simulation()

    def call(self, tool, **args):
        receipt = self.world.call(tool, args)
        self.assertTrue(receipt["ok"], receipt)
        return receipt["result"]

    def test_profile_boundaries(self):
        def names(profile):
            return {item["function"]["name"] for item in functions(profile)}

        self.assertEqual(len(MEDIA_TOOLS), 11)
        self.assertEqual(names("car_bench"), REGISTERED_TOOLS)
        self.assertEqual(names("car_bench_media"), REGISTERED_TOOLS | MEDIA_TOOLS.keys())
        self.assertEqual(names("beijing") & MEDIA_TOOLS.keys(), MEDIA_TOOLS.keys())
        self.assertEqual(names("zh") & MEDIA_TOOLS.keys(), {"search_media", "control_media"})
        legacy = ChineseWorld({"media_id": "song03"})
        self.assertEqual(legacy.call("control_media", {"action": "next"})["result"]["media_id"], "song01")
        self.assertFalse(legacy.call("control_media", {"action": "previous"})["ok"])
        self.assertFalse(legacy.call("search_media", {"genre": "摇滚"})["ok"])
        self.assertEqual(legacy.call("search_media", {"query": "清晨"})["result"]["matches"], [])

    def test_library_ids_and_search(self):
        before = self.world.snapshot()
        self.assertEqual(len(TRACKS), 36)
        self.assertEqual(self.call("get_media_playlists", playlist_id="all")["tracks"][:3], MEDIA_LIBRARY)
        for key, (_, ids) in PLAYLISTS.items():
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(set(ids) <= TRACKS.keys())
            self.assertEqual([t["media_id"] for t in self.call("get_media_playlists", playlist_id=key)["tracks"]], list(ids))
        self.assertEqual(self.call("search_media", query="星河")["matches"], MEDIA_LIBRARY[:2])
        self.assertEqual(self.call("search_media", query="清晨", artist="沈禾")["matches"][0]["media_id"], "song32")
        result = self.call("search_media", query="after rain", genre="电子", mood="提神", detailed_information=True)
        self.assertEqual(result["matches"], [TRACKS["song23"]])
        self.assertEqual(self.call("search_media", query="不存在的歌曲"), {"matches": []})
        result["matches"][0]["artist"] = "changed"
        self.assertEqual(TRACKS["song23"]["artist"], "Echo Bay")
        self.assertEqual(self.world.snapshot(), before)

    def test_transport_and_drive_time(self):
        self.call("control_media", action="previous")
        self.assertEqual(self.world.state["media_id"], "song36")
        self.call("control_media", action="next")
        self.call("seek_media", position_s=227)
        self.world.player.advance(0.75)
        self.call("control_media", action="pause")
        self.world.player.advance(500)
        self.assertEqual(self.call("get_media_status")["position_s"], 227)
        self.call("control_media", action="resume")
        self.world.player.advance(0.25)
        self.assertEqual(self.world.state["media_id"], "song02")
        self.assertEqual(self.world.state["media_position_s"], 0)
        self.call("set_playback_mode", mode="repeat_one")
        self.world.player.advance(2 * TRACKS["song02"]["duration_s"] + 7)
        self.assertEqual(self.world.state["media_id"], "song02")
        self.assertEqual(self.world.state["media_position_s"], 7)
        self.call("control_media", action="next")
        self.assertEqual(self.world.state["media_id"], "song03")
        self.call("control_media", action="stop")
        self.world.player.advance(5)
        self.assertEqual(self.world.state["media_position_s"], 0)
        self.assertEqual(self.world.call("seek_media", {"position_s": 1})["error"], "missing_media_session")

    def test_shuffle_and_queue_edits(self):
        self.call("play_media_playlist", playlist_id="night", media_id="song11")
        self.call("set_playback_mode", mode="shuffle")
        shuffled = self.world.snapshot()["media_queue"]
        self.assertCountEqual(shuffled, PLAYLISTS["night"][1])
        self.assertNotEqual(shuffled, list(PLAYLISTS["night"][1]))
        self.call("control_media", action="next")
        self.call("control_media", action="previous")
        self.assertEqual(self.world.state["media_id"], "song11")
        self.call("play_media_playlist", playlist_id="night", media_id="song11")
        self.assertEqual(shuffled, self.world.state["media_queue"])
        self.call("update_media_queue", action="append", media_id="song12")
        self.assertEqual(self.world.state["media_queue"][-1], "song12")
        self.call("update_media_queue", action="play_next", media_id="song12")
        self.call("update_media_queue", action="remove", media_id="song23")
        self.call("set_playback_mode", mode="repeat_all")
        self.assertEqual(self.world.state["media_queue"].count("song12"), 1)
        self.assertNotIn("song23", self.world.state["media_queue"])
        self.assertEqual(self.call("control_media", action="next")["media_id"], "song12")
        self.call("control_media", action="play", media_id="song01")
        self.assertEqual(self.world.state["media_queue"], list(TRACKS))

    def test_favorites_and_volume_are_session_local(self):
        other = Simulation()
        for _ in range(2):
            self.assertEqual(self.call("set_media_favorite", favorite=True)["count"], 1)
        self.call("play_media_playlist", playlist_id="favorites")
        self.call("set_media_favorite", favorite=False)
        self.assertEqual(self.call("get_media_playlists", playlist_id="favorites")["tracks"], [])
        self.assertEqual(self.world.state["media_queue"], ["song01"])
        self.call("set_media_volume", muted=True)
        self.assertEqual(self.call("set_media_volume", delta=5), {"volume": 40, "muted": True})
        self.assertEqual(self.call("set_media_volume", muted=False), {"volume": 40, "muted": False})
        self.call("set_media_favorite", favorite=True, media_id="song10")
        self.assertEqual(other.state["media_favorites"], [])
        self.assertEqual(other.state["media_volume"], 35)
        self.assertEqual(other.state["media_queue"], list(TRACKS))

    def test_invalid_calls_are_atomic(self):
        self.call("play_media_playlist", playlist_id="focus")
        before = self.world.snapshot()
        for name, args, error in [
            ("control_media", {"action": "play"}, "invalid_media_action"),
            ("control_media", {"action": "pause", "media_id": "song11"}, "invalid_media_action"),
            ("search_media", {"query": "   "}, "invalid_media_query"),
            ("set_media_volume", {"volume": 20, "delta": 3}, "invalid_arguments"),
            ("set_media_volume", {"volume": True}, "invalid_arguments"),
            ("set_media_volume", {"delta": 99, "muted": True}, "invalid_arguments"),
            ("seek_media", {"offset_s": -1}, "invalid_media_position"),
            ("seek_media", {"position_s": 186}, "invalid_media_position"),
            ("seek_media", {"position_s": 0, "offset_s": 3}, "invalid_arguments"),
            ("play_media_playlist", {"playlist_id": "night", "media_id": "song04"}, "track_not_in_playlist"),
            ("play_media_playlist", {"playlist_id": "favorites"}, "empty_playlist"),
            ("update_media_queue", {"action": "remove", "media_id": "song05"}, "current_track"),
            ("update_media_queue", {"action": "remove", "media_id": "song01"}, "track_not_in_queue"),
            ("set_media_favorite", {"favorite": True, "media_id": "bad"}, "unknown_media_id"),
        ]:
            with self.subTest(name=name, args=args):
                self.assertEqual(self.world.call(name, args)["error"], error)
                self.assertEqual(self.world.snapshot(), before)

    def test_invalid_initial_state(self):
        for initial in ({"media_id": "song99"}, {"media_position_s": 228}, {"media_favorites": ["bad"]},
                        {"media_mode": "bad"}, {"media_volume": True}, {"media": "stopped", "media_position_s": 1}):
            with self.subTest(initial=initial), self.assertRaises(ToolError) as error:
                Simulation(media_initial=initial)
            self.assertEqual(error.exception.code, "invalid_initial")
