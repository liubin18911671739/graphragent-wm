#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build chapter-level reader knowledge states for 4 novels."""
import json
import random
import numpy as np
from config import CORPUS_DIR, NOVELS, SEED

random.seed(SEED)
np.random.seed(SEED)


def simulate_chapter_state(novel, chap_idx, n_chapters):
    """Simulate reader knowledge state vector components."""
    progress = chap_idx / n_chapters
    # role understanding grows with progress + noise
    role_u = min(1.0, 0.15 + progress * 0.7 + np.random.normal(0, 0.05))
    # culture schema slower for cross-cultural texts
    cult_boost = 0.12 if novel["lang"] != "zh" else 0.08
    culture_s = min(1.0, cult_boost + progress * 0.55 + np.random.normal(0, 0.06))
    # boundary intensity peaks mid-novel
    boundary = 0.3 + 0.4 * np.sin(np.pi * progress) + np.random.normal(0, 0.08)
    boundary = float(np.clip(boundary, 0, 1))
    # narrative grasp
    narrative = min(1.0, 0.1 + progress * 0.75 + np.random.normal(0, 0.04))
    return {
        "chapter": chap_idx,
        "progress": round(progress, 4),
        "role_understanding": round(float(role_u), 4),
        "culture_schema": round(float(culture_s), 4),
        "boundary_intensity": round(float(boundary), 4),
        "narrative_grasp": round(float(narrative), 4),
        "boundary_type": random.choices(
            ["language", "culture", "cognition", "none"],
            weights=[0.25, 0.35, 0.25, 0.15]
        )[0],
    }


def main():
    print("=" * 60)
    print("Step 1: Build reading state sequences (4 novels)")
    print("=" * 60)

    all_states = []
    for novel in NOVELS:
        seq = []
        for c in range(1, novel["chapters"] + 1):
            st = simulate_chapter_state(novel, c, novel["chapters"])
            st["novel_id"] = novel["id"]
            st["novel_title"] = novel["title"]
            seq.append(st)
            all_states.append(st)
        print(f"  {novel['title']}: {len(seq)} chapters")

    # QA pairs for evaluation (role + culture questions per chapter)
    qa_pairs = []
    templates = [
        ("这个角色此时的心理动机是什么？", "role"),
        ("这一事件反映了怎样的社会制度背景？", "culture"),
        ("叙述视角如何影响读者对角色的判断？", "cognition"),
    ]
    for st in all_states:
        if st["boundary_type"] != "none" and random.random() < 0.3:
            q, qtype = random.choice(templates)
            qa_pairs.append({
                "novel_id": st["novel_id"],
                "chapter": st["chapter"],
                "question": q,
                "type": qtype,
                "relevance": round(st["role_understanding"] * 0.4 + st["culture_schema"] * 0.6, 3),
                "state": st,
            })

    out_states = CORPUS_DIR / "reading_states.json"
    out_qa = CORPUS_DIR / "qa_pairs.json"
    with open(out_states, "w", encoding="utf-8") as f:
        json.dump(all_states, f, ensure_ascii=False, indent=2)
    with open(out_qa, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    stats = {
        "total_states": len(all_states),
        "total_qa": len(qa_pairs),
        "novels": {n["id"]: n["chapters"] for n in NOVELS},
    }
    with open(CORPUS_DIR / "corpus_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved {len(all_states)} states, {len(qa_pairs)} QA pairs")


if __name__ == "__main__":
    main()