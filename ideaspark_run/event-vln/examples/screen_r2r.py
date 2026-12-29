"""Filter explicit linguistic cues in R2R-CE v1-3. Descriptive only, not ground truth.
Usage: python screen_r2r.py [path/to/R2R_VLNCE_v1-3.zip]
Public archive from https://github.com/jacobkrantz/VLN-CE (Episodes / Room-to-Room).
No private material, network access, extraction, or dependencies. Test set excluded.
"""
import argparse, csv, gzip, hashlib, json, re, zipfile
from pathlib import Path

RULES = {
    "prior_crossing_or_place": r"\b(?:door(?:way)?s?|stairs?|staircase|entrance|archway|room|hallway|gate|structure|one)\s+(?:(?:that|which)\s+)?you\s+(?:(?:just|first|previously|originally|initially|already|had)\s+){0,2}(?:walked|came|went|entered|exited|passed|took|climbed|crossed|left|used|descended)\b",
    "start_reference": r"\b(?:from where you (?:began|started)|your starting (?:point|position|location)|where you (?:originally )?(?:started|began))\b",
    "conditional": r"\bif (?:you|there|it)\b",
}
SPLITS = ("train", "val_seen", "val_unseen")
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?",
                        default=HERE.parent / "context/R2R_VLNCE_v1-3.zip")
    archive = parser.parse_args().archive
    summary = {"sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
               "unit": "episode_id within split", "rules": RULES, "counts": {}}
    rows, pairs = [], []
    with zipfile.ZipFile(archive) as z:
        for split in SPLITS:
            path = f"R2R_VLNCE_v1-3/{split}/{split}.json.gz"
            episodes = json.loads(gzip.decompress(z.read(path)))["episodes"]
            assert len({str(e["episode_id"]) for e in episodes}) == len(episodes)
            counter = dict.fromkeys(RULES, 0)
            any_hit = set()
            for e in episodes:
                for label, pattern in RULES.items():
                    hit = re.search(pattern, e["instruction"]["instruction_text"], re.I)
                    if hit:
                        counter[label] += 1
                        any_hit.add(e["episode_id"])
                        rows.append([split, e["episode_id"], e["trajectory_id"], label])
            # Select only real alternate instructions on an exact path and identical start.
            groups = {}
            for e in episodes:
                path_key = (e["scene_id"], str(e["trajectory_id"]),
                            json.dumps([e["start_position"], e["start_rotation"],
                                        e["reference_path"], e["goals"]], sort_keys=True))
                groups.setdefault(path_key, []).append(e["episode_id"])
            for (_, trajectory, _), ids in groups.items():
                for i in ids:
                    if i in any_hit:
                        for j in ids:
                            if j not in any_hit:
                                pairs.append([split, trajectory, i, j])
            summary["counts"][split] = dict(episodes=len(episodes), any_rule=len(any_hit), **counter)
    summary["unique_hits"] = sum(x["any_rule"] for x in summary["counts"].values())
    summary["episodes"] = sum(x["episodes"] for x in summary["counts"].values())
    summary["warning"] = ("Exploratory, manually chosen patterns. They miss paraphrases and may match "
                          "irrelevant language. Text hits do not establish task difficulty, frequency "
                          "of required memory use, or navigation performance.")
    with (HERE / "cue_ids.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "episode_id", "trajectory_id", "cue"])
        w.writerows(rows)
    with (HERE / "cue_pairs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "trajectory_id", "cue_episode", "other_episode"])
        w.writerows(pairs)
    summary["ordered_cue_control_pairs"] = len(pairs)
    summary["matched_episodes"] = len(set((p[0], p[2]) for p in pairs))
    summary["path_groups"] = len(set((p[0], p[1]) for p in pairs))
    (HERE / "cue_counts.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary["counts"], summary["unique_hits"], "/", summary["episodes"])


if __name__ == "__main__":
    main()

