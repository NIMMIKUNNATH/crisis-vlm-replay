"""Build unified, time-ordered post tables for CrisisMMD and HumAID.

Posting time is recovered from the tweet identifier (snowflake):
    t_ms = (id >> 22) + 1288834974657
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MMD = os.path.join(ROOT, "data", "crisismmd", "CrisisMMD_v2.0")
HUM = os.path.join(ROOT, "data", "humaid")
OUT = os.path.join(ROOT, "data")

CLASSES = ["not_humanitarian", "infrastructure_damage", "affected_injured_dead",
           "missing_found", "rescue_donation", "caution_advice", "other_relevant"]

MMD_MAP = {
    "not_humanitarian": 0, "not_informative": 0, "dont_know_or_cant_judge": 0,
    "infrastructure_and_utility_damage": 1, "vehicle_damage": 1,
    "affected_individuals": 2, "injured_or_dead_people": 2,
    "missing_or_found_people": 3,
    "rescue_volunteering_or_donation_effort": 4,
    "other_relevant_information": 6,
}
HUM_MAP = {
    "not_humanitarian": 0, "dont_know_cant_judge": 0, "dont_know_or_cant_judge": 0,
    "infrastructure_and_utility_damage": 1,
    "injured_or_dead_people": 2, "displaced_people_and_evacuations": 2,
    "missing_or_found_people": 3,
    "rescue_volunteering_or_donation_effort": 4, "requests_or_urgent_needs": 4,
    "caution_and_advice": 5,
    "other_relevant_information": 6, "sympathy_and_support": 6,
}
MMD_TYPE = {"california_wildfires": "wildfire", "hurricane_harvey": "hurricane",
            "hurricane_irma": "hurricane", "hurricane_maria": "hurricane",
            "iraq_iran_earthquake": "earthquake", "mexico_earthquake": "earthquake",
            "srilanka_floods": "flood"}


def snow_ms(i):
    return (int(i) >> 22) + 1288834974657


def etype(name):
    for k in ("wildfire", "earthquake", "flood", "hurricane", "cyclone"):
        if k in name:
            return "hurricane" if k == "cyclone" else k
    raise ValueError(name)


def build_mmd():
    rows = []
    for ev in MMD_TYPE:
        df = pd.read_csv(os.path.join(MMD, "annotations", f"{ev}_final_data.tsv"), sep="\t",
                         dtype={"tweet_id": str, "image_id": str}, quoting=3,
                         encoding="utf-8", keep_default_na=False)
        df["event"] = ev
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df["img_idx"] = df["image_id"].str.split("_").str[1].astype(int)
    n_pairs = len(df)
    df = df.sort_values(["tweet_id", "img_idx"]).drop_duplicates("tweet_id", keep="first")

    def lab(s):
        s = s if s not in ("", "nan") else "not_humanitarian"
        return MMD_MAP[s]

    df["y_text"] = df["text_human"].map(lab)
    df["y_image"] = df["image_human"].map(lab)
    tc = pd.to_numeric(df["text_human_conf"], errors="coerce").fillna(
        pd.to_numeric(df["text_info_conf"], errors="coerce")).fillna(0.0)
    ic = pd.to_numeric(df["image_human_conf"], errors="coerce").fillna(
        pd.to_numeric(df["image_info_conf"], errors="coerce")).fillna(0.0)
    yt, yi = df["y_text"].values, df["y_image"].values
    # post-level label: a post is humanitarian if either modality is; if both are
    # humanitarian but differ, the label with the higher annotator confidence wins
    y = np.where(yt == yi, yt,
                 np.where(yt == 0, yi,
                          np.where(yi == 0, yt,
                                   np.where(ic.values > tc.values, yi, yt))))
    df["y"] = y
    df["t_ms"] = df["tweet_id"].map(snow_ms)
    df["etype"] = df["event"].map(MMD_TYPE)
    df["image_file"] = df["image_path"].map(lambda p: os.path.join(MMD, p.replace("/", os.sep)))
    df["text"] = df["tweet_text"]
    out = df[["event", "etype", "tweet_id", "image_id", "t_ms", "text", "image_file",
              "y", "y_text", "y_image"]].sort_values(["event", "t_ms"]).reset_index(drop=True)
    miss = (~out["image_file"].map(os.path.exists)).sum()
    print(f"CrisisMMD: {n_pairs} pairs -> {len(out)} posts (first image per tweet); missing images {miss}")
    return out


def build_hum():
    rows = []
    for ev in sorted(os.listdir(HUM)):
        d = os.path.join(HUM, ev)
        if not os.path.isdir(d):
            continue
        for s in ("train", "dev", "test"):
            with open(os.path.join(d, f"{s}.json"), encoding="utf-8") as f:
                for r in json.load(f):
                    rows.append((ev, str(r["tweet_id"]), r["tweet_text"], r["class_label"]))
    df = pd.DataFrame(rows, columns=["event", "tweet_id", "text", "label"])
    n0 = len(df)
    df = df.drop_duplicates(["event", "tweet_id"])
    unk = set(df["label"]) - set(HUM_MAP)
    assert not unk, unk
    df["y"] = df["label"].map(HUM_MAP)
    df["t_ms"] = df["tweet_id"].map(snow_ms)
    df["etype"] = df["event"].map(etype)
    out = df[["event", "etype", "tweet_id", "t_ms", "text", "y"]].sort_values(
        ["event", "t_ms"]).reset_index(drop=True)
    print(f"HumAID: {n0} rows -> {len(out)} posts")
    return out


def describe(df, name):
    print(f"\n==== {name}")
    for ev, g in df.groupby("event"):
        t = g["t_ms"].values
        h = ((t - t.min()) // 3600000).astype(int)
        cnt = np.bincount(h)
        first = pd.to_datetime(t.min(), unit="ms")
        cum = [int((h < k).sum()) for k in (1, 6, 12, 24, 48, 72, 168)]
        print(f"{ev:32s} n={len(g):5d} start={first} span_h={h.max()+1:5d} "
              f"nonempty_h={int((cnt>0).sum()):4d} cum@1/6/12/24/48/72/168h={cum} "
              f"classes={np.bincount(g['y'].values, minlength=7).tolist()}")


if __name__ == "__main__":
    mmd = build_mmd()
    hum = build_hum()
    mmd.to_pickle(os.path.join(OUT, "crisismmd_posts.pkl"))
    hum.to_pickle(os.path.join(OUT, "humaid_posts.pkl"))
    describe(mmd, "CrisisMMD")
    print("text/image label agreement:", float((mmd.y_text == mmd.y_image).mean()),
          "one-sided humanitarian:", float(((mmd.y_text == 0) ^ (mmd.y_image == 0)).mean()),
          "both hum. but differ:", float(((mmd.y_text != mmd.y_image) & (mmd.y_text > 0) & (mmd.y_image > 0)).mean()))
    describe(hum, "HumAID")
