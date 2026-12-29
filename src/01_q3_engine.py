#!/usr/bin/env python3
"""
Stage 00-03 Econometric Engine & Publication Asset Generator (v3.2) for:
"Lucky Losers and Close Calls: Does Grand Slam Main-Draw Entry Change Tennis Careers,
or Just Ranking Points?" (SSRN / JSE / JQAS track).

Updates in v3.2 (SSRN Preprint & Empirical Audit Fixes):
  - Bug fix #1: Condition Year-1 Top-100/104 outcomes on 12-month ranking follow-up
    (dt + 365 <= rk_max_dt) rather than 24-month match activity, restoring 2024 Slams.
  - Bug fix #2: Subtract each lucky loser's own main-draw point increment (net_delta =
    opp_delta - own_ll_delta) to eliminate double-counting in the 52-week counterfactual.
  - Add first-stage main-draw entry compliance rates (ITT -> Wald/LATE scaling).
  - Add log(52-week lagged rank) balance/controls + raw lagged-rank median/sign diagnostics.
  - Add ATP vs. WTA mechanical decomposition (Panel D of Table 2) and baseline descriptors.
  - Replace internal pipeline labels ("Arm 2"/"Arm 1") with Design 1 / Design 2 across
    all tables and figures; add player-clustered 95% CIs to Observed bars in Figure 2.

Generates deterministic outputs:
  - data/expected_input_hashes.json & data/MANIFEST.json (verified on EVERY run)
  - data/engine_results.json, data/slot_audit.json, data/power.json
  - paper/numbers.tex (100% deterministic macro definitions)
  - paper/tables/tab1_design_balance.tex, tab2_mechanical_simulator.tex,
    tab3_primary_outcomes.tex, tab4_schedules_and_ladder.tex
  - paper/figures/fig1_balance_and_slots.pdf, fig2_mechanical_decomposition.pdf,
    fig3_dynamic_effects.pdf, fig4_bw_sensitivity.pdf
"""
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1] if (PAPER_DIR.parent.name == "papers") else PAPER_DIR
FROZEN_DIR = Path(os.environ.get("Q3_FROZEN_DIR", str(REPO_ROOT / ".frozen" / "gs-q3-paycheck-rd")))
OUT_DIR = PAPER_DIR / "data"
FIG_DIR = PAPER_DIR / "paper" / "figures"
TAB_DIR = PAPER_DIR / "paper" / "tables"
for d in (FROZEN_DIR, OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

PINNED_SACKMANN_SHA = "83733587353df8a41f2fd4f516147d5aa83f5a8d"
MIRROR_RAW_BASE = f"https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/{PINNED_SACKMANN_SHA}"

GS_PAT = ("australian open", "aus open", "roland garros", "french open", "wimbledon", "us open")
HOST_IOC = {"AO": "AUS", "RG": "FRA", "WIM": "GBR", "USO": "USA"}
SLAM_ORD = {"AO": 1, "RG": 2, "WIM": 3, "USO": 4}
ROUND_ORD_ELO = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4,
    "RR": 10, "R128": 11, "R64": 12, "R32": 13, "R16": 14, "QF": 15, "SF": 16, "BR": 17, "F": 18,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_slam(name: str) -> str:
    """
    Map Grand Slam tournament names cleanly to {AO, RG, WIM, USO}.
    B8 FIX: Check 'australian' / 'aus open' BEFORE word-bounded 'us open' so offshore
    2021 AO qualifying ('Doha Aus Open Qualies', 'Dubai Aus Open Qualies') maps to AO.
    """
    n = str(name or "").lower()
    if "australian" in n or "aus open" in n:
        return "AO"
    if "roland" in n or "french" in n:
        return "RG"
    if "wimbledon" in n:
        return "WIM"
    if re.search(r"\bus open\b", n):
        return "USO"
    return "OTHER"


def parse_score_clean(sc: str) -> dict:
    """Parse match score strictly, excluding W/O, DEF, RET, ABD, UNF from valid completed matches."""
    if not isinstance(sc, str) or not sc.strip():
        return {"valid": False, "went_decider": False, "final_set_close2": False, "final_set_tb": False, "game_diff": np.nan}
    u = sc.upper()
    if any(tok in u for tok in ("RET", "W/O", "DEF", "ABD", "UNF", "WALKOVER")):
        return {"valid": False, "went_decider": False, "final_set_close2": False, "final_set_tb": False, "game_diff": np.nan}
    sets = re.findall(r"(\d+)-(\d+)(?:\((\d+)\))?", sc)
    if not sets:
        return {"valid": False, "went_decider": False, "final_set_close2": False, "final_set_tb": False, "game_diff": np.nan}
    w_sets = sum(1 for a, b, _ in sets if int(a) > int(b))
    l_sets = sum(1 for a, b, _ in sets if int(b) > int(a))
    if w_sets <= l_sets:
        return {"valid": False, "went_decider": False, "final_set_close2": False, "final_set_tb": False, "game_diff": np.nan}
    decider = (w_sets == l_sets + 1) and (l_sets >= 1)
    fa, fb, tb = sets[-1]
    f_diff = abs(int(fa) - int(fb))
    f_tb = (tb != "") or (int(fa) == 7 and int(fb) == 6) or (int(fa) == 6 and int(fb) == 7) or (int(fa) >= 10 and f_diff <= 2)
    tot_gdiff = sum(int(a) - int(b) for a, b, _ in sets)
    return {
        "valid": True,
        "went_decider": decider,
        "final_set_close2": bool(decider and f_diff <= 2),
        "final_set_tb": bool(decider and f_tb),
        "game_diff": float(tot_gdiff),
    }


def tex_num(val: float | None, fmt: str = "+.1f") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "---"
    s = format(val, fmt)
    if s.startswith("-"):
        return f"$-${s[1:]}"
    if s.startswith("+"):
        return f"$+${s[1:]}"
    return s


def tex_ci(ci: list | None, scale: float = 100.0, fmt: str = "+.1f") -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "---"
    return f"[{tex_num(ci[0] * scale, fmt)}, {tex_num(ci[1] * scale, fmt)}]"


def tex_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "---"
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


# Inferred 2009-2024 Grand Slam Ranking-Point Schedules (total points earned for reaching round r,
# where r=1: lost R128, r=2: lost R64, ..., r=7: lost F, r=8: Champion).
# Inferred from and cross-checked against post-Slam weekly ranking-point increments in atp_rankings / wta_rankings;
# rule-book page citations remain an open pre-submission item (Section 6).
# Note: Primary K2 simulator runs STRICTLY on 2009-2024 (B9 fix); pre-2009 values are excluded from primary K2 tests.
ATP_TOTAL_PTS_QUAL = {
    "2009_2023": {"q3": 16, 1: 35, 2: 70, 3: 115, 4: 205, 5: 385, 6: 745, 7: 1225, 8: 2025},   # Q bonus 25 + MD round
    "2024_plus": {"q3": 16, 1: 40, 2: 80, 3: 130, 4: 230, 5: 430, 6: 830, 7: 1330, 8: 2030},   # Q bonus 30 + MD round (2024 ATP revision)
}
ATP_TOTAL_PTS_LL = {
    "2009_2023": {"q3": 16, 1: 26, 2: 61, 3: 106, 4: 196, 5: 376, 6: 736, 7: 1216, 8: 2016},   # 16 Q3 + MD round
    "2024_plus": {"q3": 16, 1: 26, 2: 66, 3: 116, 4: 216, 5: 416, 6: 816, 7: 1316, 8: 2016},
}
WTA_TOTAL_PTS_QUAL = {
    # WTA 2009-2013: Q3=50; Q-R128=60 (empirically verified mode 59); Q-R64=160 (60+100, mode 158); Q-R32=220 (60+160)
    "2009_2013": {"q3": 50, 1: 60, 2: 160, 3: 220, 4: 340, 5: 560, 6: 960, 7: 1460, 8: 2060},
    # WTA 2014-2024: Q3=30; Q-R128=40 (empirically verified mode 39, +10 over Q3); Q-R64=110 (40+70, mode 108/109); Q-R32=170 (40+130)
    "2014_plus": {"q3": 30, 1: 40, 2: 110, 3: 170, 4: 280, 5: 470, 6: 820, 7: 1340, 8: 2040},
}
WTA_TOTAL_PTS_LL = {
    # WTA LL losing R128 receives Q3 points (+0 incremental); R64+ receives Q3 + MD round
    "2009_2013": {"q3": 50, 1: 50, 2: 150, 3: 210, 4: 330, 5: 550, 6: 950, 7: 1450, 8: 2050},
    "2014_plus": {"q3": 30, 1: 30, 2: 100, 3: 160, 4: 270, 5: 460, 6: 810, 7: 1330, 8: 2030},
}


def slam_points_delta_2009_plus(tour: str, yr: int, md_max_round: int, is_ll: bool = False) -> float | None:
    """
    Incremental 52-week ranking points gained relative to a Q3 loss for 2009-2024 Slams.
    Returns None for yr < 2009 so pre-2009 Slams never silently enter the primary K2 simulator (B9 fix).
    """
    if yr < 2009:
        return None
    rnd = max(1, min(8, int(md_max_round)))
    if tour == "ATP":
        era = "2009_2023" if yr <= 2023 else "2024_plus"
        tbl = ATP_TOTAL_PTS_LL[era] if is_ll else ATP_TOTAL_PTS_QUAL[era]
    else:
        era = "2009_2013" if yr <= 2013 else "2014_plus"
        tbl = WTA_TOTAL_PTS_LL[era] if is_ll else WTA_TOTAL_PTS_QUAL[era]
    return float(tbl[rnd] - tbl["q3"])


def verify_and_freeze_inputs() -> tuple[str, dict]:
    """
    Gate 3 strict freeze (B12 fix):
    Verifies EVERY single frozen file against committed `data/expected_input_hashes.json` on EVERY run!
    If `expected_input_hashes.json` does not exist yet (first-ever bootstrap), fetches directly from
    hardcoded PINNED_SACKMANN_SHA and writes `expected_input_hashes.json`.
    """
    print(f"=== [Step 0] Verifying Every Frozen File Against Pinned SHA ({PINNED_SACKMANN_SHA[:10]}) ===")
    sha = PINNED_SACKMANN_SHA
    expected_path = OUT_DIR / "expected_input_hashes.json"

    jobs: list[tuple[str, str]] = []
    for yr in range(1995, 2026):
        jobs.append((f"{MIRROR_RAW_BASE}/atp/atp_matches_{yr}.csv", f"sm_atp_main_{yr}.csv"))
        jobs.append((f"{MIRROR_RAW_BASE}/atp/atp_matches_qual_chall_{yr}.csv", f"sm_atp_qc_{yr}.csv"))
        jobs.append((f"{MIRROR_RAW_BASE}/atp/atp_matches_futures_{yr}.csv", f"sm_atp_fut_{yr}.csv"))
        jobs.append((f"{MIRROR_RAW_BASE}/wta/wta_matches_{yr}.csv", f"sm_wta_main_{yr}.csv"))
        jobs.append((f"{MIRROR_RAW_BASE}/wta/wta_matches_qual_itf_{yr}.csv", f"sm_wta_qi_{yr}.csv"))
    for dec in ["90s", "00s", "10s", "20s", "current"]:
        jobs.append((f"{MIRROR_RAW_BASE}/atp/atp_rankings_{dec}.csv", f"sm_atp_rank_{dec}.csv"))
        jobs.append((f"{MIRROR_RAW_BASE}/wta/wta_rankings_{dec}.csv", f"sm_wta_rank_{dec}.csv"))

    expected_hashes: dict[str, str] | None = None
    if expected_path.exists():
        expected_hashes = json.loads(expected_path.read_text())

    # Fetch any missing file from hardcoded pinned SHA
    missing_jobs = [(u, n) for u, n in jobs if not (FROZEN_DIR / n).exists()]
    if missing_jobs:
        def get_one(item: tuple[str, str]) -> tuple[str, bool]:
            url, name = item
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200 and len(resp.content) > 50:
                (FROZEN_DIR / name).write_bytes(resp.content)
                return name, True
            return name, False

        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(get_one, missing_jobs))

    records = []
    actual_hashes = {}
    for _, name in sorted(jobs, key=lambda x: x[1]):
        p = FROZEN_DIR / name
        if p.exists() and p.stat().st_size > 50:
            h = sha256_file(p)
            actual_hashes[name] = h
            records.append({"file": name, "bytes": p.stat().st_size, "sha256": h})

    if expected_hashes is not None:
        mismatches = []
        for fname, exp_h in expected_hashes.items():
            if actual_hashes.get(fname) != exp_h:
                mismatches.append(fname)
        if mismatches:
            raise RuntimeError(f"Gate 3 SHA-256 verification FAILED for {len(mismatches)} files: {mismatches[:5]}")
        print(f"  PASS: Verified all {len(expected_hashes)} frozen files byte-for-byte against expected_input_hashes.json.")
    else:
        expected_path.write_text(json.dumps(actual_hashes, indent=2, sort_keys=True) + "\n")
        print(f"  Initialized expected_input_hashes.json with {len(actual_hashes)} SHA-256 checksums at commit {sha[:10]}.")

    manifest = {
        "paper": "gs-q3-paycheck-rd",
        "working_title": "Lucky Losers and Close Calls: Does Grand Slam Main-Draw Entry Change Tennis Careers, or Just Ranking Points?",
        "version": "v3.2",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_attribution": "Jeff Sackmann / Tennis Abstract (tennis_atp, tennis_wta)",
        "mirror_repo": "https://github.com/Aneeshers/tennis-sackmann-archive",
        "pinned_commit_sha": sha,
        "hash_verification": "Verified byte-for-byte against data/expected_input_hashes.json on every execution",
        "code_license": "MIT",
        "derived_data_license": "CC BY-NC-SA 4.0",
        "changes_made": "Constructed Grand Slam Q3 matched-pair and lucky-loser lottery panels, leak-free all-level Elo ratings, and 52-week ranking-point counterfactual simulations.",
        "file_count": len(records),
        "files": records,
        "output_files": [],
    }
    return sha, manifest


def load_rankings_with_points(tour: str) -> tuple[pd.DataFrame, dict, np.ndarray]:
    dfs = []
    for dec in ["90s", "00s", "10s", "20s", "current"]:
        p = FROZEN_DIR / f"sm_{tour}_rank_{dec}.csv"
        if p.exists():
            df = pd.read_csv(p, low_memory=False)
            df.columns = [c.lower().strip() for c in df.columns]
            keep = [c for c in ["ranking_date", "rank", "player", "points"] if c in df.columns]
            dfs.append(df[keep])
    rk = pd.concat(dfs, ignore_index=True)
    for c in ["ranking_date", "rank", "player", "points"]:
        rk[c] = pd.to_numeric(rk[c], errors="coerce") if c in rk.columns else np.nan
    rk = rk.dropna(subset=["ranking_date", "rank", "player"]).copy()
    rk["dt"] = pd.to_datetime(rk["ranking_date"].astype(int).astype(str), format="%Y%m%d", errors="coerce")
    rk = rk.dropna(subset=["dt"]).drop_duplicates(subset=["player", "ranking_date"]).copy()
    rk["pid"] = rk["player"].astype(int).astype(str)
    rk["year"] = rk["dt"].dt.year

    depth = {}
    for yr, g in rk[rk["year"] >= 1995].groupby("year"):
        depth[str(int(yr))] = {
            "max_rank": int(g["rank"].max()),
            "weeks": int(g["ranking_date"].nunique()),
            "pct_pts_nonnull": round(float(g["points"].notna().mean()), 3),
        }
    all_rk_dates = np.unique(np.sort(rk["dt"].values.astype("datetime64[D]")))
    return rk[["pid", "dt", "ranking_date", "rank", "points"]].sort_values(["pid", "dt"]), depth, all_rk_dates


def build_all_level_elo(tour: str) -> tuple[pd.DataFrame, dict]:
    """
    Build strictly leak-free sequential All-Level Elo (Main + Qual/Chall + ITF Futures, 1995-2025).
    Orders Grand Slam qualifying BEFORE both Grand Slam main draw AND any same-Monday Challenger/ITF event!
    """
    prefs = [("sm_atp_main", "main"), ("sm_atp_qc", "qc"), ("sm_atp_fut", "fut")] if tour == "atp" else [("sm_wta_main", "main"), ("sm_wta_qi", "qi")]
    frames = []
    cols_keep = {"tourney_id", "tourney_name", "tourney_level", "tourney_date", "match_num", "round", "winner_id", "loser_id", "winner_rank", "loser_rank", "winner_entry", "loser_entry", "winner_ioc", "loser_ioc", "winner_age", "loser_age", "score", "w_svpt", "l_svpt", "w_1stWon", "w_2ndWon", "l_1stWon", "l_2ndWon"}
    for yr in range(1995, 2026):
        for pref, tier in prefs:
            p = FROZEN_DIR / f"{pref}_{yr}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p, usecols=lambda c: c in cols_keep, low_memory=False)
            df["_tier"] = tier
            df["_yr"] = yr
            frames.append(df)
    all_m = pd.concat(frames, ignore_index=True)
    all_m["td"] = pd.to_numeric(all_m["tourney_date"], errors="coerce")
    all_m["wid"] = pd.to_numeric(all_m["winner_id"], errors="coerce")
    all_m["lid"] = pd.to_numeric(all_m["loser_id"], errors="coerce")
    all_m = all_m.dropna(subset=["td", "wid", "lid"]).copy()
    all_m["wid_s"] = all_m["wid"].astype(int).astype(str)
    all_m["lid_s"] = all_m["lid"].astype(int).astype(str)
    all_m["mnum"] = pd.to_numeric(all_m.get("match_num", 0), errors="coerce").fillna(0)
    rnd_u = all_m["round"].fillna("").astype(str).str.upper().str.strip()
    all_m["_rnd_u"] = rnd_u
    is_gs_q = (all_m["_tier"] != "main") & (rnd_u.str.startswith("Q")) & (all_m["tourney_name"].astype(str).str.lower().apply(lambda s: any(p in s for p in GS_PAT)))
    # Order on same Monday: (0) Grand Slam qualifying (played week prior), (1) non-GS qual/chall/fut, (2) main draw
    all_m["_tier_ord"] = np.where(is_gs_q, 0, np.where(all_m["_tier"] == "main", 2, 1))
    all_m["_rnd_ord"] = rnd_u.map(ROUND_ORD_ELO).fillna(5).astype(int)

    all_m = all_m.sort_values(["td", "_tier_ord", "tourney_id", "_rnd_ord", "mnum"]).reset_index(drop=True)

    # Hard assertion: every GS Q3 row precedes every R128 row in the same tourney_id AND any same-day non-GS match!
    q3_max = all_m[is_gs_q.loc[all_m.index] if False else (all_m["_tier_ord"] == 0) & (all_m["_rnd_u"] == "Q3")].groupby("tourney_id").apply(lambda g: g.index.max(), include_groups=False)
    r128_min = all_m[(all_m["_tier"] == "main") & (all_m["_rnd_u"] == "R128")].groupby("tourney_id").apply(lambda g: g.index.min(), include_groups=False)
    shared = q3_max.index.intersection(r128_min.index)
    assert int((q3_max.loc[shared] >= r128_min.loc[shared]).sum()) == 0, "B1 chronology assertion failed!"
    print(f"  [{tour.upper()}] B1 Strict Chronology PASS: 0/{len(shared)} Slams had Q3 after R128 (GS Qual sorted before all same-Monday events).")

    elo: dict[str, float] = {}
    n_matches: dict[str, int] = {}
    w_elo_pre = np.empty(len(all_m), dtype=np.float64)
    l_elo_pre = np.empty(len(all_m), dtype=np.float64)
    w_exp = np.empty(len(all_m), dtype=np.float64)

    wids, lids, tiers = all_m["wid_s"].values, all_m["lid_s"].values, all_m["_tier"].values
    scores = all_m["score"].fillna("").astype(str).str.upper().values
    for i in range(len(all_m)):
        w, l = wids[i], lids[i]
        ew = elo.get(w, 1500.0)
        el = elo.get(l, 1500.0)
        w_elo_pre[i] = ew
        l_elo_pre[i] = el
        exp_w = 1.0 / (1.0 + 10.0 ** ((el - ew) / 400.0))
        w_exp[i] = exp_w
        if "W/O" not in scores[i] and "DEF" not in scores[i]:
            nw, nl = n_matches.get(w, 0), n_matches.get(l, 0)
            tm = 0.75 if tiers[i] == "fut" else 1.0
            elo[w] = ew + tm * (250.0 / ((nw + 5.0) ** 0.4)) * (1.0 - exp_w)
            elo[l] = el - tm * (250.0 / ((nl + 5.0) ** 0.4)) * (1.0 - exp_w)
            n_matches[w], n_matches[l] = nw + 1, nl + 1

    all_m["w_elo_pre"] = w_elo_pre
    all_m["l_elo_pre"] = l_elo_pre
    all_m["w_elo_exp"] = w_exp
    all_m["dt"] = pd.to_datetime(all_m["td"].astype(int).astype(str), format="%Y%m%d", errors="coerce")
    all_m["dt64"] = all_m["dt"].values.astype("datetime64[D]")
    return all_m, elo


def run_tour_analysis(tour: str) -> tuple[pd.DataFrame, dict, tuple]:
    rk, rk_depth, all_rk_dates = load_rankings_with_points(tour)
    all_m, _ = build_all_level_elo(tour)

    rk_max_dt = rk["dt"].max()
    rk_by_pid = {pid: (g["dt"].values.astype("datetime64[D]"), g["rank"].values, g["points"].values) for pid, g in rk.groupby("pid", sort=False)}
    wk_top100_cut, wk_top104_cut = {}, {}
    for d, g in rk.dropna(subset=["points"]).groupby("dt"):
        d64 = np.datetime64(pd.Timestamp(d).date(), "D")
        g100, g104 = g[g["rank"] <= 100], g[g["rank"] <= 104]
        if len(g100):
            wk_top100_cut[d64] = float(g100["points"].min())
        if len(g104):
            wk_top104_cut[d64] = float(g104["points"].min())

    gs_main = all_m[(all_m["_tier"] == "main") & (all_m["tourney_level"].astype(str) == "G")].copy()
    gs_main["slam"] = gs_main["tourney_name"].apply(norm_slam)
    gs_main["year"] = gs_main["_yr"].astype(int)
    round_ord = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "F": 7}
    md_info: dict[tuple[int, str, str], dict] = {}
    for _, r in gs_main.iterrows():
        key_base = (int(r["year"]), r["slam"])
        ro = round_ord.get(str(r["round"]).upper(), 1)
        for side, bonus in [("winner", 1), ("loser", 0)]:
            pid = r[f"{side}_id"]
            if pd.isna(pid):
                continue
            k = (key_base[0], key_base[1], str(int(pid)))
            ent = str(r.get(f"{side}_entry", "") or "").upper().strip()
            if ent == "NAN":
                ent = ""
            prev = md_info.get(k)
            if prev is None:
                md_info[k] = {"entry": ent, "max_round": ro + bonus, "dt64": np.datetime64(pd.Timestamp(r["dt"]).date(), "D")}
            else:
                prev["max_round"] = max(prev["max_round"], ro + bonus)
                if ent and not prev["entry"]:
                    prev["entry"] = ent

    w_hist = pd.DataFrame({
        "pid": all_m["wid_s"], "dt64": all_m["dt64"], "won": 1.0,
        "self_elo_pre": all_m["w_elo_pre"], "opp_elo_pre": all_m["l_elo_pre"],
        "exp_dyn": all_m["w_elo_exp"], "is_main": (all_m["_tier"] == "main").astype(int),
        "is_wo": all_m["score"].fillna("").astype(str).str.upper().str.contains("W/O|DEF", na=False).astype(int),
    })
    l_hist = pd.DataFrame({
        "pid": all_m["lid_s"], "dt64": all_m["dt64"], "won": 0.0,
        "self_elo_pre": all_m["l_elo_pre"], "opp_elo_pre": all_m["w_elo_pre"],
        "exp_dyn": 1.0 - all_m["w_elo_exp"], "is_main": (all_m["_tier"] == "main").astype(int),
        "is_wo": all_m["score"].fillna("").astype(str).str.upper().str.contains("W/O|DEF", na=False).astype(int),
    })
    p_hist_by_pid = {pid: g.sort_values("dt64") for pid, g in pd.concat([w_hist, l_hist], ignore_index=True).groupby("pid", sort=False)}

    da_dates_by_pid: dict[str, np.ndarray] = {}
    da_rows = [(pid, info["dt64"]) for (_, _, pid), info in md_info.items() if info["entry"] == ""]
    if da_rows:
        for pid, g in pd.DataFrame(da_rows, columns=["pid", "dt64"]).groupby("pid", sort=False):
            da_dates_by_pid[pid] = np.sort(g["dt64"].values.astype("datetime64[D]"))

    q_tier = "qc" if tour == "atp" else "qi"
    gs_q = all_m[(all_m["_tier"] == q_tier) & (all_m["tourney_name"].astype(str).str.lower().apply(lambda s: any(p in s for p in GS_PAT)))].copy()
    gs_q["slam"] = gs_q["tourney_name"].apply(norm_slam)
    gs_q["year"] = gs_q["_yr"].astype(int)
    q3 = gs_q[(gs_q["round"].astype(str).str.upper() == "Q3") & (gs_q["slam"] != "OTHER")].copy()

    cov_counts, anomalies = {}, []
    for yr in range(1995, 2025):
        yr_d = {}
        for sl in ("AO", "RG", "WIM", "USO"):
            cnt = int(((q3["year"] == yr) & (q3["slam"] == sl)).sum())
            yr_d[sl] = cnt
            if yr >= 2006 and not (yr == 2020 and sl in ("WIM", "USO")):
                if cnt not in (12, 16):
                    anomalies.append({"tour": tour.upper(), "year": yr, "slam": sl, "q3_matches": cnt})
        cov_counts[str(yr)] = yr_d
    print(f"  [{tour.upper()}] B8 Verification 2021 Q3 counts: {cov_counts['2021']} (anomalies 2006-2024: {len(anomalies)})")

    parsed = pd.DataFrame([parse_score_clean(s) for s in q3["score"]])
    for col in parsed.columns:
        q3[col] = parsed[col].values
    for c in ["winner_rank", "loser_rank", "winner_age", "loser_age", "w_svpt", "l_svpt", "w_1stWon", "w_2ndWon", "l_1stWon", "l_2ndWon"]:
        q3[c] = pd.to_numeric(q3[c], errors="coerce") if c in q3.columns else np.nan

    w_pts = q3["w_1stWon"] + q3["w_2ndWon"] + (q3["l_svpt"] - q3["l_1stWon"] - q3["l_2ndWon"])
    l_pts = q3["l_1stWon"] + q3["l_2ndWon"] + (q3["w_svpt"] - q3["w_1stWon"] - q3["w_2ndWon"])
    tot_pts = w_pts + l_pts
    q3["pt_share_w"] = np.where(tot_pts > 0, w_pts / tot_pts, np.nan)

    rows = []
    for idx, r in q3.dropna(subset=["dt"]).iterrows():
        yr, sl = int(r["year"]), r["slam"]
        dt64 = np.datetime64(pd.Timestamp(r["dt"]).date(), "D")
        cov24 = int((dt64 + np.timedelta64(730, "D") >= np.datetime64("2020-03-01")) and (dt64 <= np.datetime64("2021-08-31")))
        cov36 = int((dt64 + np.timedelta64(1095, "D") >= np.datetime64("2020-03-01")) and (dt64 <= np.datetime64("2021-08-31")))
        cov60 = int((dt64 + np.timedelta64(1825, "D") >= np.datetime64("2020-03-01")) and (dt64 <= np.datetime64("2021-08-31")))
        is_wim22 = int(yr == 2022 and sl == "WIM")
        host_ioc = HOST_IOC.get(sl, "")

        w_info = md_info.get((yr, sl, r["wid_s"]))
        l_info = md_info.get((yr, sl, r["lid_s"]))
        opp_md_round_for_loser = w_info["max_round"] if w_info else 1
        has_arch_m24 = bool(((all_rk_dates >= dt64 + np.timedelta64(700, "D")) & (all_rk_dates <= dt64 + np.timedelta64(760, "D"))).any())

        for side, won in [("winner", 1), ("loser", 0)]:
            pid = r["wid_s"] if won else r["lid_s"]
            r0, age0 = r[f"{side}_rank"], r[f"{side}_age"]
            ioc = str(r.get(f"{side}_ioc", "") or "").upper()
            elo0 = float(r["w_elo_pre"] if won else r["l_elo_pre"])
            elo_exp = float(r["w_elo_exp"] if won else (1.0 - r["w_elo_exp"]))
            pt_share = float(r["pt_share_w"] if won else (1.0 - r["pt_share_w"])) if pd.notna(r["pt_share_w"]) else np.nan
            info = w_info if won else l_info
            in_md = int(info is not None)
            entry_tag = info["entry"] if info else ""
            md_max_round = info["max_round"] if info else 0
            strict_ll = int((won == 0) and (in_md == 1) and (entry_tag == "LL"))

            rk_arr = rk_by_pid.get(pid)
            r_pre_mon = r_lag52 = pts_m24 = best_r_yr1 = best_r_yr2 = np.nan
            mech_r1_100 = mech_full_100 = mech_full_104 = np.nan
            has_yr1_rk = bool(r["dt"] + pd.Timedelta(days=365) <= rk_max_dt)
            opp_delta = slam_points_delta_2009_plus(tour.upper(), yr, opp_md_round_for_loser, is_ll=False) if (won == 0 and not is_wim22) else None
            r1_delta = slam_points_delta_2009_plus(tour.upper(), yr, 1, is_ll=False) if (won == 0 and not is_wim22) else None
            # v3.2 fix: subtract loser's own lucky-loser increment if they entered main draw, eliminating double-counting
            own_ll_delta = (
                slam_points_delta_2009_plus(tour.upper(), yr, max(1, int(md_max_round)), is_ll=True)
                if (won == 0 and not is_wim22 and in_md == 1 and opp_delta is not None)
                else 0.0
            )
            net_opp_delta = (opp_delta - own_ll_delta) if opp_delta is not None else None
            net_r1_delta = (r1_delta - own_ll_delta) if r1_delta is not None else None

            if rk_arr is not None:
                dts, rks, ptss = rk_arr
                idx_pre = np.searchsorted(dts, dt64, side="right") - 1
                if idx_pre >= 0 and (dt64 - dts[idx_pre]) <= np.timedelta64(28, "D"):
                    r_pre_mon = float(rks[idx_pre])
                idx_lag = np.searchsorted(dts, dt64 - np.timedelta64(365, "D"), side="right") - 1
                if idx_lag >= 0 and abs((dt64 - np.timedelta64(365, "D") - dts[idx_lag]).astype(int)) <= 35:
                    r_lag52 = float(rks[idx_lag])

                if r["dt"] + pd.Timedelta(days=760) <= rk_max_dt and has_arch_m24:
                    m24 = (dts >= dt64 + np.timedelta64(700, "D")) & (dts <= dt64 + np.timedelta64(760, "D"))
                    if m24.any():
                        med_p = np.nanmedian(ptss[m24])
                        pts_m24 = float(med_p) if pd.notna(med_p) else np.nan
                    else:
                        pts_m24 = 0.0

                if has_yr1_rk:
                    m1 = (dts >= dt64 + np.timedelta64(28, "D")) & (dts <= dt64 + np.timedelta64(365, "D"))
                    if m1.any():
                        best_r_yr1 = float(rks[m1].min())
                    # Verified 2009-2024 schedules only, net of own lucky-loser increment
                    if won == 0 and net_opp_delta is not None and net_r1_delta is not None:
                        s_r1_100 = s_full_100 = s_full_104 = 0
                        if m1.any():
                            for d_wk, p_wk in zip(dts[m1], ptss[m1]):
                                if pd.isna(p_wk):
                                    continue
                                c100, c104 = wk_top100_cut.get(d_wk), wk_top104_cut.get(d_wk)
                                if c100 is not None:
                                    if (p_wk + net_r1_delta) >= c100:
                                        s_r1_100 = 1
                                    if (p_wk + net_opp_delta) >= c100:
                                        s_full_100 = 1
                                if c104 is not None and (p_wk + net_opp_delta) >= c104:
                                    s_full_104 = 1
                        mech_r1_100, mech_full_100, mech_full_104 = float(s_r1_100), float(s_full_100), float(s_full_104)

                if r["dt"] + pd.Timedelta(days=745) <= rk_max_dt:
                    m2 = (dts >= dt64 + np.timedelta64(380, "D")) & (dts <= dt64 + np.timedelta64(745, "D"))
                    if m2.any():
                        best_r_yr2 = float(rks[m2].min())

            ph = p_hist_by_pid.get(pid)
            active_24m = active_36m = active_60m = np.nan
            elo_adj_frozen = elo_adj_dyn = raw_win_12m = main_sh_12m = elo_delta_12m = np.nan
            if ph is not None:
                pdts = ph["dt64"].values.astype("datetime64[D]")
                if r["dt"] + pd.Timedelta(days=730) <= pd.Timestamp("2025-12-31"):
                    active_24m = float(int(((pdts >= dt64 + np.timedelta64(548, "D")) & (pdts <= dt64 + np.timedelta64(730, "D"))).any()))
                if r["dt"] + pd.Timedelta(days=1095) <= pd.Timestamp("2025-12-31"):
                    active_36m = float(int(((pdts >= dt64 + np.timedelta64(913, "D")) & (pdts <= dt64 + np.timedelta64(1095, "D"))).any()))
                if r["dt"] + pd.Timedelta(days=1825) <= pd.Timestamp("2025-12-31"):
                    active_60m = float(int(((pdts >= dt64 + np.timedelta64(1643, "D")) & (pdts <= dt64 + np.timedelta64(1825, "D"))).any()))
                if r["dt"] + pd.Timedelta(days=365) <= pd.Timestamp("2025-12-31"):
                    g1 = ph[(ph["dt64"] > dt64 + np.timedelta64(21, "D")) & (ph["dt64"] <= dt64 + np.timedelta64(365, "D")) & (ph["is_wo"] == 0)]
                    if len(g1) >= 5:
                        raw_win_12m = float(g1["won"].mean())
                        exp_fr = 1.0 / (1.0 + 10.0 ** ((g1["opp_elo_pre"].values - elo0) / 400.0))
                        elo_adj_frozen = float((g1["won"].values - exp_fr).mean())
                        elo_adj_dyn = float((g1["won"] - g1["exp_dyn"]).mean())
                        main_sh_12m = float(g1["is_main"].mean())
                    g_end = ph[(ph["dt64"] >= dt64 + np.timedelta64(300, "D")) & (ph["dt64"] <= dt64 + np.timedelta64(420, "D"))]
                    if len(g_end):
                        elo_delta_12m = float(g_end["self_elo_pre"].iloc[-1] - elo0)

            da_12m = da_24m = np.nan
            da_arr = da_dates_by_pid.get(pid)
            if r["dt"] + pd.Timedelta(days=365) <= pd.Timestamp("2025-12-31"):
                da_12m = 0.0 if da_arr is None else float(int(((da_arr > dt64 + np.timedelta64(21, "D")) & (da_arr <= dt64 + np.timedelta64(365, "D"))).any()))
            if r["dt"] + pd.Timedelta(days=730) <= pd.Timestamp("2025-12-31"):
                da_24m = 0.0 if da_arr is None else float(int(((da_arr > dt64 + np.timedelta64(21, "D")) & (da_arr <= dt64 + np.timedelta64(730, "D"))).any()))

            base_r = r_pre_mon if pd.notna(r_pre_mon) else r0
            # v3.2 fix: Year-1 Top-100/104 condition on 12-month ranking follow-up (has_yr1_rk), restoring 2024 Slams
            obs_t100_y1 = float(int(pd.notna(best_r_yr1) and best_r_yr1 <= 100)) if (pd.notna(base_r) and base_r > 100 and has_yr1_rk) else np.nan
            obs_t104_y1 = float(int(pd.notna(best_r_yr1) and best_r_yr1 <= 104)) if (pd.notna(base_r) and base_r > 104 and has_yr1_rk) else np.nan
            y_resid_full_100 = obs_t100_y1 if won == 1 else (mech_full_100 if (pd.notna(base_r) and base_r > 100 and has_yr1_rk) else np.nan)
            y_resid_r1_100 = obs_t100_y1 if won == 1 else (mech_r1_100 if (pd.notna(base_r) and base_r > 100 and has_yr1_rk) else np.nan)
            y_resid_full_104 = obs_t104_y1 if won == 1 else (mech_full_104 if (pd.notna(base_r) and base_r > 104 and has_yr1_rk) else np.nan)

            rows.append({
                "tour": tour.upper(), "match_key": f"{tour}_{idx}", "stratum": f"{tour}_{yr}_{sl}",
                "year": yr, "slam": sl, "slam_ord": SLAM_ORD.get(sl, 9), "dt64": dt64, "pid": pid,
                "won_q3": won, "in_md": in_md, "strict_ll": strict_ll, "entry_tag": entry_tag,
                "md_max_round": md_max_round, "valid_score": bool(r["valid"]),
                "went_decider": bool(r["went_decider"]), "final_set_close2": bool(r["final_set_close2"]),
                "game_diff": float(r["game_diff"] if won else -r["game_diff"]) if pd.notna(r["game_diff"]) else np.nan,
                "pt_share": pt_share, "abs_pt_dev": abs(pt_share - 0.5) if pd.notna(pt_share) else np.nan,
                "r0": float(r0) if pd.notna(r0) else np.nan, "r_pre_mon": float(r_pre_mon) if pd.notna(r_pre_mon) else np.nan,
                "base_r": float(base_r) if pd.notna(base_r) else np.nan,
                "log_r0": float(np.log(base_r)) if pd.notna(base_r) and base_r > 0 else np.nan,
                "r_lag52": float(r_lag52) if pd.notna(r_lag52) else np.nan,
                "log_r_lag52": float(np.log(r_lag52)) if pd.notna(r_lag52) and r_lag52 > 0 else np.nan,
                "age0": float(age0) if pd.notna(age0) else np.nan, "elo0": elo0, "elo_exp": elo_exp,
                "is_home": int(ioc == host_ioc and host_ioc != ""),
                "covid_overlap": cov24, "covid_overlap_36m": cov36, "covid_overlap_60m": cov60, "is_wim22": is_wim22,
                "P1_active_24m": active_24m,
                "P2_log_pts_24m": float(np.log1p(pts_m24)) if pd.notna(pts_m24) else np.nan,
                "P2_log_pts_24m_cond_active": float(np.log1p(pts_m24)) if (pd.notna(pts_m24) and active_24m == 1.0) else np.nan,
                "P3_top100_yr2": float(int(pd.notna(best_r_yr2) and best_r_yr2 <= 100)) if (pd.notna(base_r) and base_r > 100 and pd.notna(active_24m)) else np.nan,
                "P4_elo_adj_win_12m": elo_adj_frozen,
                "sec_elo_adj_dyn_12m": elo_adj_dyn, "sec_elo_delta_12m": elo_delta_12m,
                "sec_raw_win_12m": raw_win_12m, "sec_main_sh_12m": main_sh_12m,
                "sec_active_36m": active_36m, "sec_active_60m": active_60m,
                "sec_top100_yr1": obs_t100_y1, "sec_top104_yr1": obs_t104_y1,
                "y_resid_r1_100": y_resid_r1_100, "y_resid_full_100": y_resid_full_100, "y_resid_full_104": y_resid_full_104,
                "sec_da_12m": da_12m, "sec_da_24m": da_24m,
            })

    panel = pd.DataFrame(rows).sort_values(["pid", "dt64", "slam_ord"]).copy()
    panel["prior_q3_cnt"] = panel.groupby("pid").cumcount()

    in_md_losers = panel[(panel["won_q3"] == 0) & (panel["in_md"] == 1)]
    diag = {
        "rk_depth_all_years": rk_depth,
        "q3_coverage_by_year": cov_counts,
        "q3_coverage_anomalies_2006_2024": anomalies,
        "total_q3_rows": int(len(panel)),
        "ret_wo_q3_rows": int((~panel["valid_score"]).sum()),
        "pt_share_nonnull_rows": int(panel["pt_share"].notna().sum()),
        "in_md_losers_audit": {
            "total_in_md_losers": int(len(in_md_losers)),
            "by_entry_tag": in_md_losers["entry_tag"].value_counts(dropna=False).to_dict(),
        },
    }
    return panel, diag, (rk_by_pid, wk_top100_cut, wk_top104_cut)


def holm_adjust(pvals: dict[str, float | None]) -> dict[str, float | None]:
    valid = sorted([(k, v) for k, v in pvals.items() if v is not None], key=lambda x: x[1])
    m = len(valid)
    out: dict[str, float | None] = {k: None for k in pvals}
    rmax = 0.0
    for i, (k, p) in enumerate(valid):
        rmax = max(rmax, min(1.0, (m - i) * p))
        out[k] = round(rmax, 4)
    return out


def ri_within_stratum(
    df: pd.DataFrame, treat_col: str, outcome_col: str, stratum_col: str,
    n_perm: int = 10000, seed: int = 42, controls: list[str] | None = None,
) -> dict:
    req = [outcome_col, treat_col] + (controls or [])
    s = df.dropna(subset=req).copy()
    sv = s.groupby(stratum_col)[treat_col].nunique()
    s = s[s[stratum_col].isin(sv[sv == 2].index)].copy()
    if len(s) < 16:
        return {"n": int(len(s)), "n_strata": int(s[stratum_col].nunique()) if len(s) else 0, "coef": None, "p_ri": None}

    y_dm = s[outcome_col].values - s.groupby(stratum_col)[outcome_col].transform("mean").values
    t_dm = s[treat_col].values - s.groupby(stratum_col)[treat_col].transform("mean").values
    if controls:
        C_mat = np.column_stack([s[c].values - s.groupby(stratum_col)[c].transform("mean").values for c in controls])
        q_y, _, _, _ = np.linalg.lstsq(C_mat, y_dm, rcond=None)
        q_t, _, _, _ = np.linalg.lstsq(C_mat, t_dm, rcond=None)
        y_use, t_use, k_ctrl = y_dm - C_mat @ q_y, t_dm - C_mat @ q_t, len(controls)
    else:
        y_use, t_use, k_ctrl = y_dm, t_dm, 0

    denom = float(np.sum(t_use ** 2))
    obs = float(np.sum(t_use * y_use) / denom)

    s["_y_dm"] = y_use
    groups = [(g["_y_dm"].values, len(g), int(g[treat_col].sum())) for _, g in s.groupby(stratum_col, sort=False)]
    rng = np.random.default_rng(seed)
    if all(n_g == 2 and k == 1 for _, n_g, k in groups):
        y0 = np.array([y_arr[0] for y_arr, _, _ in groups], dtype=np.float64)
        perm_betas = (rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(y0))) @ y0) / denom
    else:
        perm_nums = np.zeros(n_perm, dtype=np.float64)
        for y_arr, n_g, k in groups:
            idx = np.argpartition(rng.random((n_perm, n_g)), k - 1, axis=1)[:, :k]
            perm_nums += y_arr[idx].sum(axis=1)
        perm_betas = perm_nums / denom

    p_ri = float((1 + np.sum(np.abs(perm_betas) >= abs(obs) - 1e-12)) / (n_perm + 1))
    se_ri = float(np.std(perm_betas, ddof=1))

    resid = y_use - obs * t_use
    cl_sums = pd.Series(t_use * resid).groupby(s["pid"].values).sum().values
    G, N, S = len(cl_sums), len(s), int(s[stratum_col].nunique())
    if G > 1 and N > S + 1 + k_ctrl:
        se_pid = float(np.sqrt((G / (G - 1)) * ((N - 1) / (N - S - 1 - k_ctrl)) * np.sum(cl_sums ** 2) / (denom ** 2)))
    else:
        se_pid = se_ri

    tost_p = None
    if s[outcome_col].dropna().isin([0.0, 1.0]).all() and se_pid > 0:
        tost_p = round(max(float(stats.norm.cdf((obs - 0.05) / se_pid)), float(1.0 - stats.norm.cdf((obs + 0.05) / se_pid))), 4)

    ctrl_mean = float(s[s[treat_col] == 0][outcome_col].mean())
    ctrl_sd = float(s[s[treat_col] == 0][outcome_col].std(ddof=1))
    return {
        "n": int(N), "n_strata": int(S), "n_treated": int(s[treat_col].sum()),
        "n_atp": int((s["tour"] == "ATP").sum()), "n_wta": int((s["tour"] == "WTA").sum()),
        "ctrl_mean": round(ctrl_mean, 4), "ctrl_mean_raw": ctrl_mean,
        "ctrl_sd": round(ctrl_sd, 4) if pd.notna(ctrl_sd) else None,
        "coef": round(obs, 4), "coef_raw": obs,
        "se_ri": round(se_ri, 4), "p_ri": round(p_ri, 4),
        "se_pid": round(se_pid, 4), "se_pid_raw": se_pid,
        "ci95": [round(obs - 1.96 * se_pid, 4), round(obs + 1.96 * se_pid, 4)],
        "ci95_raw": [obs - 1.96 * se_pid, obs + 1.96 * se_pid],
        "mde_80": round(2.802 * se_pid, 4), "mde_80_raw": 2.802 * se_pid,
        "tost_5pp_p": tost_p,
        "approx_residualized_ri": bool(controls is not None),
    }


def paired_decomp_uncertainty(
    w_df: pd.DataFrame, obs_col: str, resid_col: str, n_boot: int = 5000, seed: int = 2026
) -> dict:
    """
    Compute exact uncertainty for the paired Arm-2 counterfactual decomposition:
      1. Player-clustered SE & 95% CI on the explained component mean_m(tilde_y_l - y_l),
         clustered by loser pid.
      2. Paired bootstrap (B=5,000 resamples of matched pairs) 95% percentile CI on the
         accounting share = mean(expl) / mean(obs), conditional on positive denominator,
         plus the share of draws with non-positive denominator or residual <= 0 (share >= 100%).
    """
    s = w_df.dropna(subset=[obs_col, resid_col]).copy()
    sv = s.groupby("match_key")["won_q3"].nunique()
    s = s[s["match_key"].isin(sv[sv == 2].index)].copy()
    winners = s[s["won_q3"] == 1][["match_key", "pid", obs_col]]
    losers = s[s["won_q3"] == 0][["match_key", "pid", obs_col, resid_col]]
    pairs = winners.merge(losers, on="match_key", suffixes=("_w", "_l"))
    n_p = len(pairs)
    if n_p < 10:
        return {"n_pairs": int(n_p), "expl_pp": None, "expl_se_pid_pp": None, "expl_ci95_pp": None, "share_pct": None, "share_boot_ci95_pct": None}

    d_obs = pairs[f"{obs_col}_w"].values - pairs[f"{obs_col}_l"].values
    d_expl = pairs[resid_col].values - pairs[f"{obs_col}_l"].values
    d_res = pairs[f"{obs_col}_w"].values - pairs[resid_col].values
    m_obs = float(d_obs.mean())
    m_expl = float(d_expl.mean())
    m_res = float(d_res.mean())

    # Player-clustered SE on explained component (clustered by loser pid)
    cl_sums = pd.Series(d_expl - m_expl).groupby(pairs["pid_l"].values).sum().values
    G = len(cl_sums)
    se_expl_pid = float(np.sqrt((G / max(G - 1, 1)) * np.sum(cl_sums ** 2) / (n_p ** 2)))
    ci_expl = [m_expl - 1.96 * se_expl_pid, m_expl + 1.96 * se_expl_pid]

    # Paired bootstrap (B resamples of matched pairs)
    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n_p, size=(n_boot, n_p))
    b_obs = d_obs[idx_b].mean(axis=1)
    b_expl = d_expl[idx_b].mean(axis=1)
    b_res = d_res[idx_b].mean(axis=1)
    pos_mask = b_obs > 1e-9
    b_share = np.full(n_boot, np.nan, dtype=np.float64)
    b_share[pos_mask] = b_expl[pos_mask] / b_obs[pos_mask]
    share_ge100_all_mask = pos_mask & (b_share >= 1.0 - 1e-12)
    sh_lo, sh_hi = np.nanpercentile(b_share, [2.5, 97.5]) if pos_mask.any() else (np.nan, np.nan)
    sh_med = float(np.nanmedian(b_share)) if pos_mask.any() else np.nan
    eb_lo, eb_hi = np.percentile(b_expl, [2.5, 97.5])
    share_pt = (m_expl / m_obs) if abs(m_obs) > 1e-12 else np.nan
    return {
        "n_pairs": int(n_p),
        "n_loser_clusters": int(G),
        "obs_raw": m_obs,
        "expl_raw": m_expl,
        "resid_raw": m_res,
        "expl_pp": round(100.0 * m_expl, 2),
        "expl_se_pid_raw": se_expl_pid,
        "expl_se_pid_pp": round(100.0 * se_expl_pid, 2),
        "expl_ci95_raw": ci_expl,
        "expl_ci95_pp": [round(100.0 * ci_expl[0], 2), round(100.0 * ci_expl[1], 2)],
        "expl_boot_ci95_pp": [round(100.0 * float(eb_lo), 2), round(100.0 * float(eb_hi), 2)],
        "share_pct": round(100.0 * share_pt, 1) if pd.notna(share_pt) else None,
        "share_raw": float(share_pt) if pd.notna(share_pt) else None,
        "share_boot_n": int(n_boot),
        "share_boot_median_pct": round(100.0 * sh_med, 1) if pd.notna(sh_med) else None,
        "share_boot_ci95_pct": [round(100.0 * float(sh_lo), 1), round(100.0 * float(sh_hi), 1)] if pd.notna(sh_lo) else None,
        "share_boot_ci95_raw": [float(sh_lo), float(sh_hi)] if pd.notna(sh_lo) else None,
        "share_boot_pct_obs_le0": round(100.0 * float((~pos_mask).mean()), 2),
        "share_boot_pct_resid_le0": round(100.0 * float((b_res <= 0).mean()), 1),
        "share_boot_pct_share_ge100": round(100.0 * float(share_ge100_all_mask.mean()), 1),
        "share_boot_pct_share_ge100_cond_pos": round(100.0 * float((b_share[pos_mask] >= 1.0 - 1e-12).mean()), 1) if pos_mask.any() else None,
    }


def local_linear_smooth(df: pd.DataFrame, outcome_col: str, bw: float) -> dict:
    """Triangular-kernel local-linear regression on point share X = pt_share - 0.5 with player-clustered SE."""
    s = df.dropna(subset=[outcome_col, "pt_share", "won_q3"]).copy()
    s["x"] = s["pt_share"] - 0.5
    s = s[s["x"].abs() <= bw].copy()
    if len(s) < 40:
        return {"bw": bw, "n": int(len(s)), "coef": None}
    w = 1.0 - s["x"].abs().values / bw
    t, x, y = s["won_q3"].values.astype(float), s["x"].values.astype(float), s[outcome_col].values.astype(float)
    X = np.column_stack([np.ones(len(s)), t, x, t * x])
    W = w[:, None]
    XtWX = X.T @ (W * X)
    beta = np.linalg.solve(XtWX, X.T @ (w * y))
    resid = y - X @ beta
    cl_df = pd.DataFrame((W * X) * resid[:, None]).groupby(s["pid"].values).sum().values
    G, (N, K) = len(cl_df), X.shape
    meat = (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1)) * (cl_df.T @ cl_df)
    V = np.linalg.inv(XtWX) @ meat @ np.linalg.inv(XtWX)
    se = float(np.sqrt(max(V[1, 1], 0.0)))
    b = float(beta[1])
    return {
        "bw": bw, "n": int(N), "n_atp": int((s["tour"] == "ATP").sum()), "n_wta": int((s["tour"] == "WTA").sum()),
        "coef": round(b, 4), "se_pid": round(se, 4), "p": round(float(2 * (1 - stats.norm.cdf(abs(b) / max(se, 1e-12)))), 4),
        "ci95": [round(b - 1.96 * se, 4), round(b + 1.96 * se, 4)],
    }


def omnibus_balance_test(df: pd.DataFrame, treat_col: str, stratum_col: str, covs: list[str]) -> dict:
    s = df.dropna(subset=[treat_col] + covs).copy()
    sv = s.groupby(stratum_col)[treat_col].nunique()
    s = s[s[stratum_col].isin(sv[sv == 2].index)].copy()
    if len(s) < 30:
        return {"n": int(len(s)), "f_stat": None, "p_joint": None}
    t_dm = s[treat_col].values - s.groupby(stratum_col)[treat_col].transform("mean").values
    X_dm = np.column_stack([s[c].values - s.groupby(stratum_col)[c].transform("mean").values for c in covs])
    beta, _, _, _ = np.linalg.lstsq(X_dm, t_dm, rcond=None)
    resid = t_dm - X_dm @ beta
    N, K, S = X_dm.shape[0], X_dm.shape[1], int(s[stratum_col].nunique())
    rss0, rss1 = float(np.sum(t_dm ** 2)), float(np.sum(resid ** 2))
    df2 = max(N - S - K, 1)
    f_stat = ((rss0 - rss1) / K) / (rss1 / df2)
    return {"n": int(N), "n_strata": S, "covs": covs, "f_stat": round(float(f_stat), 3), "p_joint": round(float(1 - stats.f.cdf(f_stat, K, df2)), 4)}


def main() -> None:
    sha, manifest = verify_and_freeze_inputs()
    p_atp, diag_atp, rk_atp = run_tour_analysis("atp")
    p_wta, diag_wta, rk_wta = run_tour_analysis("wta")
    rk_caches = {"ATP": rk_atp, "WTA": rk_wta}
    panel = pd.concat([p_atp, p_wta], ignore_index=True)

    primary_outcomes = ["P1_active_24m", "P2_log_pts_24m", "P3_top100_yr2", "P4_elo_adj_win_12m"]
    secondary_outcomes = [
        "P2_log_pts_24m_cond_active", "sec_top100_yr1", "sec_top104_yr1", "sec_da_12m", "sec_da_24m",
        "sec_active_36m", "sec_active_60m", "sec_raw_win_12m", "sec_elo_adj_dyn_12m", "sec_elo_delta_12m", "sec_main_sh_12m",
    ]

    # =========================================================================
    # ARM 1: PURE TOP-4 LUCKY LOSER LOTTERY + B11 + B13 STRATA FUNNEL AUDIT
    # =========================================================================
    print("\n=== ARM 1: PURE TOP-4 LUCKY LOSER LOTTERY (B8/B11/B13 FIXED) ===")
    q3_losers_all06 = panel[(panel["won_q3"] == 0) & (panel["year"] >= 2006) & (panel["year"] <= 2024)].copy()
    q3_losers_all06["r_rank_key"] = q3_losers_all06["r_pre_mon"].fillna(q3_losers_all06["r0"]).fillna(9999.0)
    q3_losers_all06["slot_incl_ret"] = q3_losers_all06.groupby("stratum")["r_rank_key"].rank(method="first").astype(int)

    q3_losers = q3_losers_all06[q3_losers_all06["valid_score"]].copy()
    q3_losers["slot_mon"] = q3_losers.groupby("stratum")["r_rank_key"].rank(method="first").astype(int)
    q3_losers["K_tot"] = q3_losers.groupby("stratum")["in_md"].transform("sum")
    q3_losers["K_strict_ll"] = q3_losers.groupby("stratum")["strict_ll"].transform("sum")
    q3_losers["k4"] = q3_losers.groupby("stratum").apply(lambda g: g[g["slot_mon"] <= 4]["in_md"].sum(), include_groups=False).reindex(q3_losers["stratum"]).values

    # B13 FIX: Full transparent strata funnel audit explaining every excluded stratum!
    st_df = q3_losers.groupby("stratum").agg(
        K_tot=("in_md", "sum"), k4=("k4", "first"), K_strict=("strict_ll", "sum"),
        covid=("covid_overlap", "first"), wim22=("is_wim22", "first"),
    ).reset_index()
    strata_k4_1to3_Kge4 = sorted(st_df[(st_df["K_tot"] >= 4) & (st_df["k4"].isin([1, 2, 3]))]["stratum"].tolist())
    strata_Kge1_k4eq0 = sorted(st_df[(st_df["K_tot"] >= 1) & (st_df["k4"] == 0)]["stratum"].tolist())

    arm1_strata_funnel = {
        "total_2006_2024_strata": int(len(st_df)),
        "K_tot_eq_0": int((st_df["K_tot"] == 0).sum()),
        "K_tot_ge_1_and_k4_eq_0": len(strata_Kge1_k4eq0),
        "K_tot_ge_1_and_k4_eq_0_list": strata_Kge1_k4eq0,
        "K_tot_ge_4_and_k4_eq_4": int(((st_df["K_tot"] >= 4) & (st_df["k4"] == 4)).sum()),
        "K_tot_ge_4_and_k4_1to3_dropped_from_pure": len(strata_k4_1to3_Kge4),
        "K_tot_ge_4_and_k4_1to3_list": strata_k4_1to3_Kge4,
        "pure_all_K1to3_k4_1to3": int(((st_df["K_tot"].isin([1, 2, 3])) & (st_df["k4"].isin([1, 2, 3]))).sum()),
        "pure_clean_ex_covid_wim22": int(((st_df["K_tot"].isin([1, 2, 3])) & (st_df["k4"].isin([1, 2, 3])) & (st_df["covid"] == 0) & (st_df["wim22"] == 0)).sum()),
        "all_k4_1to3_v1_def": int((st_df["k4"].isin([1, 2, 3])).sum()),
    }
    print("  B13 Arm-1 Funnel:", {k: v for k, v in arm1_strata_funnel.items() if not k.endswith("_list")})

    pure_all = q3_losers[(q3_losers["slot_mon"] <= 4) & (q3_losers["K_tot"].isin([1, 2, 3])) & (q3_losers["k4"].isin([1, 2, 3]))].copy()
    pure_clean = pure_all[(pure_all["covid_overlap"] == 0) & (pure_all["is_wim22"] == 0)].copy()
    pure_v1def_clean = q3_losers[(q3_losers["slot_mon"] <= 4) & (q3_losers["k4"].isin([1, 2, 3])) & (q3_losers["covid_overlap"] == 0) & (q3_losers["is_wim22"] == 0)].copy()
    pure_strict_ll = pure_clean[pure_clean["K_strict_ll"].isin([1, 2, 3])].copy()
    pure_atp_clean = pure_clean[pure_clean["tour"] == "ATP"].copy()
    pure_incl_ret = q3_losers[(q3_losers["slot_incl_ret"] <= 4) & (q3_losers["K_tot"].isin([1, 2, 3])) & (q3_losers["covid_overlap"] == 0) & (q3_losers["is_wim22"] == 0)].copy()

    top4_all06 = q3_losers[q3_losers["slot_mon"] <= 4].sort_values(["pid", "dt64", "slam_ord"]).copy()
    top4_all06["pool_exp_all"] = top4_all06.groupby("pid").cumcount()
    pure_clean["pool_exp_num"] = top4_all06.loc[pure_clean.index, "pool_exp_all"]
    pure_first = pure_clean[pure_clean["pool_exp_num"] == 0].copy()

    slot_rates, ad_c, na_c = {}, [], []
    for sl_i in [1, 2, 3, 4]:
        g_s = pure_all[pure_all["slot_mon"] == sl_i]
        ad, na = int(g_s["in_md"].sum()), int(len(g_s) - g_s["in_md"].sum())
        ad_c.append(ad); na_c.append(na)
        p_hat = ad / max(len(g_s), 1)
        se_p = np.sqrt(p_hat * (1 - p_hat) / max(len(g_s), 1))
        slot_rates[f"slot_{sl_i}"] = {"n": len(g_s), "admitted": ad, "admit_pct": round(100 * p_hat, 2), "se_pct": round(100 * se_p, 2)}
    chi2_val, chi2_p, _, _ = stats.chi2_contingency([ad_c, na_c])
    slot_uniformity = {"chi2": round(float(chi2_val), 3), "df": 3, "p_value": round(float(chi2_p), 4)}

    # Era-split slot uniformity check (2006-2017 vs 2018-2024) for rule stability
    slot_rates_by_era = {}
    for era_lbl, emask in [("2006_2017", pure_all["year"] <= 2017), ("2018_2024", pure_all["year"] >= 2018)]:
        sub_e = pure_all[emask]
        erates, e_ad, e_na = {}, [], []
        for sl_i in [1, 2, 3, 4]:
            gs = sub_e[sub_e["slot_mon"] == sl_i]
            ad_e, na_e = int(gs["in_md"].sum()), int(len(gs) - gs["in_md"].sum())
            e_ad.append(ad_e); e_na.append(na_e)
            erates[f"slot_{sl_i}"] = round(100.0 * ad_e / max(len(gs), 1), 1)
        ec2, ep, _, _ = stats.chi2_contingency([e_ad, e_na])
        slot_rates_by_era[era_lbl] = {
            "n_strata": int(sub_e["stratum"].nunique()),
            "rates_pct": erates,
            "chi2": round(float(ec2), 2),
            "p_value": round(float(ep), 3),
        }

    ll_ge5 = q3_losers[(q3_losers["in_md"] == 1) & (q3_losers["slot_mon"] >= 5)]
    slot_audit = {
        "arm1_strata_funnel": arm1_strata_funnel,
        "slot_uniformity_chi2": slot_uniformity,
        "slot_uniformity_by_era": slot_rates_by_era,
        "ll_at_slot_ge5_total": int(len(ll_ge5)),
        "ll_at_slot_ge5_when_K_le_2": int(len(ll_ge5[ll_ge5["K_tot"] <= 2])),
        "ll_slot_ge5_max_slot": int(ll_ge5["slot_mon"].max()) if len(ll_ge5) else 0,
    }
    (OUT_DIR / "slot_audit.json").write_text(json.dumps(slot_audit, indent=2) + "\n")

    # Include log_r_lag52 (log scale matching log_r0) alongside r_lag52 in balance & controls
    bal_covs_arm1 = ["elo0", "log_r0", "log_r_lag52", "r_lag52", "age0", "game_diff", "prior_q3_cnt", "is_home"]
    arm1_balance = {c: ri_within_stratum(pure_clean, "in_md", c, "stratum", n_perm=5000) for c in bal_covs_arm1}
    arm1_omnibus = omnibus_balance_test(pure_clean, "in_md", "stratum", ["elo0", "log_r0", "log_r_lag52", "age0", "game_diff", "prior_q3_cnt"])
    print(f"  Design 2 Omnibus Balance (incl. log_r_lag52): F={arm1_omnibus['f_stat']}, p={arm1_omnibus['p_joint']}")

    arm1_results = {
        "strata_funnel": arm1_strata_funnel,
        "slot_rates": slot_rates,
        "slot_uniformity": slot_uniformity,
        "balance_clean": arm1_balance,
        "omnibus_balance_clean": arm1_omnibus,
        "estimates": {},
        "estimates_cov_adjusted": {},
        "holm_primaries": {},
        "holm_primaries_cov_adjusted": {},
        "arm1_mechanical_sim_2009_2024": {},
    }

    for sub_name, sub_df, tr_col in [
        ("Clean_ExCOVID", pure_clean, "in_md"),
        ("All_2006_2024", pure_all, "in_md"),
        ("Clean_v1Def_k4_1to3", pure_v1def_clean, "in_md"),
        ("Clean_FirstPoolOnly", pure_first, "in_md"),
        ("Clean_RankInclRet", pure_incl_ret, "in_md"),
        ("Clean_StrictLLTag", pure_strict_ll, "strict_ll"),
        ("Clean_ATP_Only", pure_atp_clean, "in_md"),
    ]:
        p_raw_map = {}
        for y in primary_outcomes + secondary_outcomes:
            df_y = sub_df
            if "Clean" in sub_name and y == "sec_active_36m":
                df_y = sub_df[sub_df["covid_overlap_36m"] == 0]
            elif "Clean" in sub_name and y == "sec_active_60m":
                df_y = sub_df[sub_df["covid_overlap_60m"] == 0]
            res = ri_within_stratum(df_y, tr_col, y, "stratum", n_perm=10000)
            arm1_results["estimates"][f"{sub_name}|{y}"] = res
            if y in primary_outcomes:
                p_raw_map[y] = res.get("p_ri")
        arm1_results["holm_primaries"][sub_name] = holm_adjust(p_raw_map)

    # Design 2 covariate-adjusted estimates controlling for log_r_lag52, age0, elo0
    p_adj_arm1 = {}
    for y in primary_outcomes + ["sec_top100_yr1", "sec_da_24m", "sec_main_sh_12m"]:
        res_adj = ri_within_stratum(
            pure_clean, "in_md", y, "stratum", n_perm=2000, controls=["log_r_lag52", "age0", "elo0"]
        )
        arm1_results["estimates_cov_adjusted"][f"Clean_ExCOVID|{y}"] = res_adj
        if y in primary_outcomes:
            p_adj_arm1[y] = res_adj.get("p_ri")
    arm1_results["holm_primaries_cov_adjusted"]["Clean_ExCOVID"] = holm_adjust(p_adj_arm1)

    # Design 2 Mechanical Simulator (2009-2024 verified schedules only, crediting non-admitted pool members with stratum-mean LL points)
    a1_09 = pure_clean[(pure_clean["year"] >= 2009) & (pure_clean["sec_top100_yr1"].notna())].copy()
    ll_rows_09 = pure_clean[(pure_clean["year"] >= 2009) & (pure_clean["in_md"] == 1)].copy()
    ll_rows_09["_d_ll"] = ll_rows_09.apply(lambda r: slam_points_delta_2009_plus(r["tour"], int(r["year"]), int(r["md_max_round"]), is_ll=True), axis=1)
    ll_pts_by_st = ll_rows_09.groupby("stratum")["_d_ll"].mean().to_dict()
    sim_vals = []
    for _, r in a1_09.iterrows():
        if r["in_md"] == 1:
            sim_vals.append(float(r["sec_top100_yr1"]))
        else:
            d_ll = ll_pts_by_st.get(r["stratum"], 0.0)
            by_p, cuts100, _ = rk_caches[r["tour"]]
            arr = by_p.get(r["pid"])
            if arr is None or pd.isna(d_ll):
                sim_vals.append(np.nan); continue
            dts_p, _, ptss_p = arr
            dt64 = np.datetime64(pd.Timestamp(r["dt64"]).date(), "D")
            m1 = (dts_p >= dt64 + np.timedelta64(28, "D")) & (dts_p <= dt64 + np.timedelta64(365, "D"))
            hit = 0
            for dw, pw in zip(dts_p[m1], ptss_p[m1]):
                c100 = cuts100.get(dw)
                if pd.notna(pw) and c100 is not None and (pw + d_ll) >= c100:
                    hit = 1; break
            sim_vals.append(float(hit))
    a1_09["y_resid_arm1_t100"] = sim_vals
    obs_a1 = ri_within_stratum(a1_09, "in_md", "sec_top100_yr1", "stratum", n_perm=10000)
    res_a1 = ri_within_stratum(a1_09, "in_md", "y_resid_arm1_t100", "stratum", n_perm=10000)
    a1_09["y_expl_arm1_diff"] = a1_09["sec_top100_yr1"] - a1_09["y_resid_arm1_t100"]
    expl_a1_est = ri_within_stratum(a1_09, "in_md", "y_expl_arm1_diff", "stratum", n_perm=2000)
    a1_obs_raw = obs_a1.get("coef_raw", 0.0) or 0.0
    a1_res_raw = res_a1.get("coef_raw", 0.0) or 0.0
    a1_expl_raw = a1_obs_raw - a1_res_raw
    arm1_results["arm1_mechanical_sim_2009_2024"] = {
        "obs_itt": obs_a1, "residual_after_ll_pts": res_a1, "explained_component_est": expl_a1_est,
        "observed_itt_pp": round(100 * a1_obs_raw, 2),
        "explained_pp": round(100 * a1_expl_raw, 2),
        "explained_ci95_pp": [round(100 * expl_a1_est["ci95_raw"][0], 2), round(100 * expl_a1_est["ci95_raw"][1], 2)] if expl_a1_est.get("ci95_raw") else None,
        "explained_ci95_raw": expl_a1_est.get("ci95_raw"),
        "residual_pp": round(100 * a1_res_raw, 2),
    }

    # =========================================================================
    # DESIGN 1 (CODE KEY: arm2_q3_itt): CLOSE-MATCH MATCHED-PAIR DESIGN (PRIMARY)
    # =========================================================================
    print("\n=== DESIGN 1: CLOSE-MATCH MATCHED-PAIR DESIGN (v3.2) ===")
    q3_valid = panel[(panel["valid_score"]) & (panel["year"] <= 2024)].copy()
    q3_clean = q3_valid[(q3_valid["covid_overlap"] == 0) & (q3_valid["is_wim22"] == 0)].copy()
    q3_clean_09 = q3_clean[q3_clean["year"] >= 2009].copy()

    # Serve-stats coverage audit by year (explains exact point-share span: 2010-2015, 2018 AO, 2022-2024)
    serve_cov = {}
    for yr in range(2009, 2025):
        sub_yr = q3_valid[q3_valid["year"] == yr]
        serve_cov[str(yr)] = {
            "atp_with_stats": int(sub_yr[(sub_yr["tour"] == "ATP") & (sub_yr["pt_share"].notna())]["match_key"].nunique()),
            "atp_total": int(sub_yr[sub_yr["tour"] == "ATP"]["match_key"].nunique()),
            "wta_with_stats": int(sub_yr[(sub_yr["tour"] == "WTA") & (sub_yr["pt_share"].notna())]["match_key"].nunique()),
            "wta_total": int(sub_yr[sub_yr["tour"] == "WTA"]["match_key"].nunique()),
        }

    arm2_results = {
        "serve_stats_coverage_2009_2024": serve_cov,
        "first_stage": {},
        "lag_rank_skew_diagnostics": {},
        "baseline_descriptives_primary": {},
        "balance": {}, "omnibus_balance": {}, "estimates": {}, "holm_primaries": {},
        "estimates_cov_adjusted": {}, "holm_primaries_cov_adjusted": {},
        "mechanical_simulator_2009_2024": {},
        "tour_split_primary_2009_2024": {},
        "local_linear_smooth_2009_2024": {}, "wim22_all_31_pairs": {},
    }

    bal_covs_arm2 = ["elo_exp", "elo0", "log_r0", "log_r_lag52", "r_lag52", "age0", "prior_q3_cnt", "is_home"]
    windows = [
        ("PtShare_2.5pct_Clean", q3_clean[q3_clean["abs_pt_dev"] <= 0.025]),
        ("PtShare_2.5pct_Clean_2009_2024", q3_clean_09[q3_clean_09["abs_pt_dev"] <= 0.025]),
        ("PtShare_3.5pct_Clean_2009_2024", q3_clean_09[q3_clean_09["abs_pt_dev"] <= 0.035]),
        ("Decider2g_Clean_2009_2024", q3_clean_09[q3_clean_09["final_set_close2"]]),
        ("Decider2g_Clean_Full", q3_clean[q3_clean["final_set_close2"]]),
    ]

    # Baseline descriptive statistics for Primary 2.5% window
    pt25_df = q3_clean[q3_clean["abs_pt_dev"] <= 0.025].copy()
    w25 = pt25_df[pt25_df["won_q3"] == 1]
    arm2_results["baseline_descriptives_primary"] = {
        "n_pairs": int(pt25_df["match_key"].nunique()),
        "n_unique_players": int(pt25_df["pid"].nunique()),
        "median_pre_rank": round(float(pt25_df["base_r"].median()), 1),
        "q25_pre_rank": round(float(pt25_df["base_r"].quantile(0.25)), 1),
        "q75_pre_rank": round(float(pt25_df["base_r"].quantile(0.75)), 1),
        "pct_outside_top100": round(100.0 * float((pt25_df["base_r"] > 100).mean()), 1),
        "winner_r128_exit_pct": round(100.0 * float((w25["md_max_round"] == 1).mean()), 1),
        "winner_r64_plus_pct": round(100.0 * float((w25["md_max_round"] >= 2).mean()), 1),
        "winner_atp_r64_plus_pct": round(100.0 * float((w25[w25["tour"] == "ATP"]["md_max_round"] >= 2).mean()), 1),
        "winner_wta_r64_plus_pct": round(100.0 * float((w25[w25["tour"] == "WTA"]["md_max_round"] >= 2).mean()), 1),
    }

    for w_name, w_df in windows:
        # First stage (main-draw entry compliance rate)
        w_md = float(w_df[w_df["won_q3"] == 1]["in_md"].mean())
        l_md = float(w_df[w_df["won_q3"] == 0]["in_md"].mean())
        fs = w_md - l_md
        arm2_results["first_stage"][w_name] = {
            "p_md_given_win": round(w_md, 4),
            "p_md_given_loss": round(l_md, 4),
            "n_ll_losers": int(w_df[w_df["won_q3"] == 0]["in_md"].sum()),
            "n_losers": int((w_df["won_q3"] == 0).sum()),
            "first_stage_jump": round(fs, 4),
            "first_stage_pct": round(100.0 * fs, 1),
            "late_multiplier": round(1.0 / fs, 2) if fs > 0 else None,
        }

        # Raw r_lag52 skew diagnostic (mean vs median & sign test)
        s_lag = w_df.dropna(subset=["r_lag52"]).copy()
        sv_l = s_lag.groupby("match_key")["won_q3"].nunique()
        s_lag = s_lag[s_lag["match_key"].isin(sv_l[sv_l == 2].index)]
        d_lag = (s_lag[s_lag["won_q3"] == 1].set_index("match_key")["r_lag52"] - s_lag[s_lag["won_q3"] == 0].set_index("match_key")["r_lag52"]).dropna()
        n_pos, n_nz = int((d_lag > 0).sum()), int((d_lag != 0).sum())
        arm2_results["lag_rank_skew_diagnostics"][w_name] = {
            "n_pairs": int(len(d_lag)),
            "mean_diff": round(float(d_lag.mean()), 1),
            "median_diff": round(float(d_lag.median()), 1),
            "max_diff": round(float(d_lag.max()), 1),
            "min_diff": round(float(d_lag.min()), 1),
            "frac_gt_0": round(float((d_lag > 0).mean()), 3),
            "sign_test_p": round(float(stats.binomtest(n_pos, max(n_nz, 1)).pvalue), 3),
        }

        bal = {c: ri_within_stratum(w_df, "won_q3", c, "match_key", n_perm=5000) for c in bal_covs_arm2}
        omni = omnibus_balance_test(w_df, "won_q3", "match_key", ["elo_exp", "log_r0", "log_r_lag52", "age0", "prior_q3_cnt"])
        arm2_results["balance"][w_name] = bal
        arm2_results["omnibus_balance"][w_name] = omni
        p_raw_map = {}
        for y in primary_outcomes + secondary_outcomes:
            df_y = w_df
            if y == "sec_active_36m":
                df_y = w_df[w_df["covid_overlap_36m"] == 0]
            elif y == "sec_active_60m":
                df_y = w_df[w_df["covid_overlap_60m"] == 0]
            res = ri_within_stratum(df_y, "won_q3", y, "match_key", n_perm=10000)
            arm2_results["estimates"][f"{w_name}|{y}"] = res
            if y in primary_outcomes:
                p_raw_map[y] = res.get("p_ri")
        for da_c in ("sec_da_12m", "sec_da_24m"):
            arm2_results["estimates"][f"{w_name}|{da_c}_atp_only"] = ri_within_stratum(w_df[w_df["tour"] == "ATP"], "won_q3", da_c, "match_key", n_perm=10000)
        p_adj_map = {}
        for y in primary_outcomes + ["sec_top100_yr1"]:
            res_adj = ri_within_stratum(w_df, "won_q3", y, "match_key", n_perm=2000, controls=["log_r_lag52", "elo0"])
            arm2_results["estimates_cov_adjusted"][f"{w_name}|{y}"] = res_adj
            if y in primary_outcomes:
                p_adj_map[y] = res_adj.get("p_ri")
        arm2_results["holm_primaries"][w_name] = holm_adjust(p_raw_map)
        arm2_results["holm_primaries_cov_adjusted"][w_name] = holm_adjust(p_adj_map)

        # Mechanical Simulator strictly on 2009-2024 schedules (now including 2024 and net of own LL points!)
        w09 = w_df[w_df["year"] >= 2009]
        obs_100 = ri_within_stratum(w09, "won_q3", "sec_top100_yr1", "match_key", n_perm=10000)
        res_r1_100 = ri_within_stratum(w09, "won_q3", "y_resid_r1_100", "match_key", n_perm=10000)
        res_full_100 = ri_within_stratum(w09, "won_q3", "y_resid_full_100", "match_key", n_perm=10000)
        obs_100_adj = ri_within_stratum(w09, "won_q3", "sec_top100_yr1", "match_key", n_perm=2000, controls=["log_r_lag52", "elo0"])
        res_full_100_adj = ri_within_stratum(w09, "won_q3", "y_resid_full_100", "match_key", n_perm=2000, controls=["log_r_lag52", "elo0"])
        obs_104 = ri_within_stratum(w09, "won_q3", "sec_top104_yr1", "match_key", n_perm=10000)
        res_full_104 = ri_within_stratum(w09, "won_q3", "y_resid_full_104", "match_key", n_perm=10000)
        unc_100 = paired_decomp_uncertainty(w09, "sec_top100_yr1", "y_resid_full_100", n_boot=5000, seed=2026)
        unc_104 = paired_decomp_uncertainty(w09, "sec_top104_yr1", "y_resid_full_104", n_boot=5000, seed=2026)

        o100_raw = obs_100.get("coef_raw")
        r1_100_raw = res_r1_100.get("coef_raw")
        f_100_raw = res_full_100.get("coef_raw")
        o100_adj_raw = obs_100_adj.get("coef_raw")
        f_100_adj_raw = res_full_100_adj.get("coef_raw")
        o104_raw = obs_104.get("coef_raw")
        f_104_raw = res_full_104.get("coef_raw")

        expl_100_raw = (o100_raw - f_100_raw) if (o100_raw is not None and f_100_raw is not None) else None
        r1_expl_raw = (o100_raw - r1_100_raw) if (o100_raw is not None and r1_100_raw is not None) else None
        expl_100_adj_raw = (o100_adj_raw - f_100_adj_raw) if (o100_adj_raw is not None and f_100_adj_raw is not None) else None
        expl_104_raw = (o104_raw - f_104_raw) if (o104_raw is not None and f_104_raw is not None) else None

        arm2_results["mechanical_simulator_2009_2024"][w_name] = {
            "observed_top100_yr1": obs_100, "residual_r1_only_100": res_r1_100, "residual_full_paired_100": res_full_100,
            "observed_top100_yr1_adj": obs_100_adj, "residual_full_paired_100_adj": res_full_100_adj,
            "observed_top104_yr1": obs_104, "residual_full_paired_104": res_full_104,
            "uncertainty_100": unc_100, "uncertainty_104": unc_104,
            "obs_100_raw": o100_raw, "r1_explained_raw": r1_expl_raw, "full_explained_raw": expl_100_raw, "full_residual_100_raw": f_100_raw,
            "obs_100_adj_raw": o100_adj_raw, "full_explained_adj_raw": expl_100_adj_raw, "full_residual_100_adj_raw": f_100_adj_raw,
            "obs_104_raw": o104_raw, "full_explained_104_raw": expl_104_raw, "full_residual_104_raw": f_104_raw,
            "obs_100_pp": round(100 * o100_raw, 2) if o100_raw is not None else None,
            "r1_explained_pp": round(100 * r1_expl_raw, 2) if r1_expl_raw is not None else None,
            "full_explained_pp": round(100 * expl_100_raw, 2) if expl_100_raw is not None else None,
            "full_explained_share_pct": round(100 * expl_100_raw / o100_raw, 1) if (o100_raw and expl_100_raw is not None) else None,
            "full_residual_100_pp": round(100 * f_100_raw, 2) if f_100_raw is not None else None,
            "obs_100_adj_pp": round(100 * o100_adj_raw, 2) if o100_adj_raw is not None else None,
            "full_explained_adj_pp": round(100 * expl_100_adj_raw, 2) if expl_100_adj_raw is not None else None,
            "full_explained_adj_share_pct": round(100 * expl_100_adj_raw / o100_adj_raw, 1) if (o100_adj_raw and expl_100_adj_raw is not None) else None,
            "full_residual_100_adj_pp": round(100 * f_100_adj_raw, 2) if f_100_adj_raw is not None else None,
            "obs_104_pp": round(100 * o104_raw, 2) if o104_raw is not None else None,
            "full_explained_104_pp": round(100 * expl_104_raw, 2) if expl_104_raw is not None else None,
            "full_residual_104_pp": round(100 * f_104_raw, 2) if f_104_raw is not None else None,
        }
        sh_ci_s = f"[{unc_100['share_boot_ci95_pct'][0]:.0f}%, {unc_100['share_boot_ci95_pct'][1]:.0f}%]" if unc_100.get("share_boot_ci95_pct") else "N/A"
        print(f"  [{w_name:30s}] m={w_df['match_key'].nunique():3d}, FS={100*fs:4.1f}% | M={obs_100['n_strata']:3d} Obs={100*o100_raw:+.2f}, Expl={100*expl_100_raw:+.2f} {unc_100['expl_ci95_pp']}, Share={100*expl_100_raw/o100_raw:.1f}% {sh_ci_s}, Res={100*f_100_raw:+.2f} (p={res_full_100.get('p_ri')}) | AdjRes={100*f_100_adj_raw:+.2f} (p={res_full_100_adj.get('p_ri')})")

    # Canonical Tennis Lens: ATP vs. WTA Mechanical Decomposition in Primary 2.5% Window (2009-2024)
    pt25_09 = q3_clean_09[q3_clean_09["abs_pt_dev"] <= 0.025].copy()
    for t_name in ("ATP", "WTA"):
        sub_t = pt25_09[pt25_09["tour"] == t_name]
        o_t = ri_within_stratum(sub_t, "won_q3", "sec_top100_yr1", "match_key", n_perm=10000)
        r1_t = ri_within_stratum(sub_t, "won_q3", "y_resid_r1_100", "match_key", n_perm=10000)
        rf_t = ri_within_stratum(sub_t, "won_q3", "y_resid_full_100", "match_key", n_perm=10000)
        u_t = paired_decomp_uncertainty(sub_t, "sec_top100_yr1", "y_resid_full_100", n_boot=5000, seed=2026)
        o_r, r1_r, rf_r = o_t["coef_raw"], r1_t["coef_raw"], rf_t["coef_raw"]
        arm2_results["tour_split_primary_2009_2024"][t_name] = {
            "observed_top100_yr1": o_t, "residual_r1_only_100": r1_t, "residual_full_paired_100": rf_t,
            "uncertainty_100": u_t,
            "obs_100_raw": o_r, "r1_explained_raw": o_r - r1_r, "full_explained_raw": o_r - rf_r, "full_residual_100_raw": rf_r,
            "share_pct": round(100.0 * (o_r - rf_r) / o_r, 1) if abs(o_r) > 1e-12 else None,
        }
        print(f"  [Primary 2.5% {t_name} split] M={o_t['n_strata']:3d} | Obs={100*o_r:+.2f}pp (p={o_t['p_ri']}), Expl={100*(o_r-rf_r):+.2f}pp, Res={100*rf_r:+.2f}pp (p={rf_t['p_ri']})")

    # Local-linear point-share smoothing across bandwidths (2009-2024 clean sample)
    for y in primary_outcomes + ["sec_top100_yr1", "y_resid_full_100"]:
        arm2_results["local_linear_smooth_2009_2024"][y] = [local_linear_smooth(q3_clean_09, y, bw) for bw in (0.025, 0.035, 0.05, 0.075)]
    ll_shares = []
    for o_rec, r_rec in zip(arm2_results["local_linear_smooth_2009_2024"]["sec_top100_yr1"], arm2_results["local_linear_smooth_2009_2024"]["y_resid_full_100"]):
        if o_rec.get("coef") and r_rec.get("coef") is not None:
            ll_shares.append({"bw": o_rec["bw"], "share_pct": round(100.0 * (o_rec["coef"] - r_rec["coef"]) / o_rec["coef"], 1)})
    arm2_results["local_linear_explained_shares"] = ll_shares

    # All 31 Wimbledon 2022 Q3 pairs (prize money without ranking points)
    w22_all = q3_valid[q3_valid["is_wim22"] == 1].copy()
    arm2_results["wim22_all_31_pairs"] = {
        "n_pairs": int(w22_all["match_key"].nunique()),
        "sec_top100_yr1": ri_within_stratum(w22_all, "won_q3", "sec_top100_yr1", "match_key", n_perm=5000),
        "P1_active_24m": ri_within_stratum(w22_all, "won_q3", "P1_active_24m", "match_key", n_perm=5000),
        "P2_log_pts_24m": ri_within_stratum(w22_all, "won_q3", "P2_log_pts_24m", "match_key", n_perm=5000),
        "P3_top100_yr2": ri_within_stratum(w22_all, "won_q3", "P3_top100_yr2", "match_key", n_perm=5000),
        "P4_elo_adj_win_12m": ri_within_stratum(w22_all, "won_q3", "P4_elo_adj_win_12m", "match_key", n_perm=5000),
    }
    print(f"  Wimbledon 2022 (n={arm2_results['wim22_all_31_pairs']['n_pairs']} pairs): Yr1 Top-100={arm2_results['wim22_all_31_pairs']['sec_top100_yr1']['coef']} (p={arm2_results['wim22_all_31_pairs']['sec_top100_yr1']['p_ri']})")

    # Power table
    power_table = {}
    for arm, d, pref in [
        ("Design2_LL_Lottery_Clean", arm1_results["estimates"], "Clean_ExCOVID|"),
        ("Design1_PtShare2.5_Clean", arm2_results["estimates"], "PtShare_2.5pct_Clean|"),
        ("Design1_Decider2g_2009_2024", arm2_results["estimates"], "Decider2g_Clean_2009_2024|"),
    ]:
        power_table[arm] = {y: {"n": d[pref + y]["n"], "ctrl_mean": d[pref + y].get("ctrl_mean"), "se_pid": d[pref + y].get("se_pid"), "mde_80": d[pref + y].get("mde_80")} for y in primary_outcomes}
    (OUT_DIR / "power.json").write_text(json.dumps(power_table, indent=2) + "\n")

    # =========================================================================
    # PUBLICATION FIGURES (4 PDFs, aligned 1-to-1 with paper figure numbers)
    # =========================================================================
    print("\n=== Generating 4 Publication Figures, 4 LaTeX Tables & numbers.tex ===")
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Design 2 Slot Uniformity + Design 1 Covariate Balance
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1))
    slots = [1, 2, 3, 4]
    ad_pcts = [slot_rates[f"slot_{s}"]["admit_pct"] for s in slots]
    ad_ses = [1.96 * slot_rates[f"slot_{s}"]["se_pct"] for s in slots]
    axes[0].bar(slots, ad_pcts, yerr=ad_ses, capsize=4, color="#2b5c8f", alpha=0.85, width=0.55)
    axes[0].axhline(np.mean(ad_pcts), color="#d95f02", ls="--", lw=1.2, label=f"Mean ({np.mean(ad_pcts):.1f}%)")
    axes[0].set_xticks(slots); axes[0].set_xticklabels([f"Slot {s}" for s in slots])
    axes[0].set_ylim(0, 68); axes[0].set_ylabel("Main-Draw Admission Rate (%)")
    axes[0].set_title(f"Design 2: Top-4 Lucky-Loser Uniformity ($\\chi^2={chi2_val:.2f}$, $p={chi2_p:.2f}$)", pad=24)
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=8.5)

    cov_plot = [
        ("elo_exp", "Elo Win Prob"), ("elo0", "Pre-Q3 Elo"), ("log_r0", "Log Rank"),
        ("log_r_lag52", "Log 52-Wk Lag Rank"), ("age0", "Age"), ("prior_q3_cnt", "Prior Q3 Count"), ("is_home", "Home Player"),
    ]
    y_c = np.arange(len(cov_plot))
    for w_k, lbl_k, col_k, off in [("PtShare_2.5pct_Clean", "2.5% Point Share (Primary)", "#1b9e77", -0.16), ("Decider2g_Clean_2009_2024", "Decider $\\leq 2$g (2009–24)", "#7570b3", +0.16)]:
        smds, ci_lo, ci_hi = [], [], []
        for ck, _ in cov_plot:
            b = arm2_results["balance"][w_k][ck]
            sd = b["ctrl_sd"] if b.get("ctrl_sd") and b["ctrl_sd"] > 0 else 1.0
            smds.append(b["coef_raw"] / sd)
            ci_lo.append((b["coef_raw"] - b["ci95_raw"][0]) / sd)
            ci_hi.append((b["ci95_raw"][1] - b["coef_raw"]) / sd)
        axes[1].errorbar(smds, y_c + off, xerr=[ci_lo, ci_hi], fmt="o", color=col_k, label=lbl_k, capsize=3, ms=4.5)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_yticks(y_c); axes[1].set_yticklabels([l for _, l in cov_plot]); axes[1].invert_yaxis()
    axes[1].set_xlabel("Standardized Difference (Winner $-$ Loser, 95% CI)")
    axes[1].set_title("Design 1: Baseline Covariate Balance", pad=24)
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_balance_and_slots.pdf"); plt.close(fig)

    # Fig 2: Two-Panel Mechanical 52-Week Ranking-Point Decomposition (Panel A: Across Designs; Panel B: ATP Bo5 vs WTA Bo3)
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(10.2, 4.4), sharey=True,
        gridspec_kw={"width_ratios": [1.78, 1.0], "wspace": 0.08}
    )
    decomp_specs = [
        ("2.5% Pt Share\n(Primary)", arm2_results["mechanical_simulator_2009_2024"]["PtShare_2.5pct_Clean_2009_2024"]),
        ("3.5% Pt Share", arm2_results["mechanical_simulator_2009_2024"]["PtShare_3.5pct_Clean_2009_2024"]),
        ("Decider $\\leq 2$g\n(2009–24)", arm2_results["mechanical_simulator_2009_2024"]["Decider2g_Clean_2009_2024"]),
        ("Design 2:\nLL Lottery", None),
    ]
    xd = np.arange(len(decomp_specs))
    obs_bar, obs_lo, obs_hi = [], [], []
    mech_bar, mech_lo, mech_hi = [], [], []
    res_bar, res_lo, res_hi = [], [], []
    for lbl, obj in decomp_specs:
        if obj is not None:
            ov = 100.0 * obj["obs_100_raw"]
            oci = obj["observed_top100_yr1"]["ci95_raw"]
            obs_bar.append(ov); obs_lo.append(ov - 100.0 * oci[0]); obs_hi.append(100.0 * oci[1] - ov)
            ev = 100.0 * obj["full_explained_raw"]
            eci = obj["uncertainty_100"]["expl_ci95_raw"]
            mech_bar.append(ev); mech_lo.append(ev - 100.0 * eci[0]); mech_hi.append(100.0 * eci[1] - ev)
            rv = 100.0 * obj["full_residual_100_raw"]
            rci = obj["residual_full_paired_100"]["ci95_raw"]
            res_bar.append(rv); res_lo.append(rv - 100.0 * rci[0]); res_hi.append(100.0 * rci[1] - rv)
        else:
            a1m = arm1_results["arm1_mechanical_sim_2009_2024"]
            ov = 100.0 * a1m["obs_itt"]["coef_raw"]
            oci = a1m["obs_itt"]["ci95_raw"]
            obs_bar.append(ov); obs_lo.append(ov - 100.0 * oci[0]); obs_hi.append(100.0 * oci[1] - ov)
            ev = a1m["explained_pp"]
            eci = a1m["explained_ci95_raw"]
            mech_bar.append(ev); mech_lo.append(ev - 100.0 * eci[0]); mech_hi.append(100.0 * eci[1] - ev)
            rv = 100.0 * a1m["residual_after_ll_pts"]["coef_raw"]
            rci = a1m["residual_after_ll_pts"]["ci95_raw"]
            res_bar.append(rv); res_lo.append(rv - 100.0 * rci[0]); res_hi.append(100.0 * rci[1] - rv)
    w_b = 0.25
    b1 = axA.bar(xd - w_b, obs_bar, w_b, yerr=[obs_lo, obs_hi], capsize=3.2, label="Observed Year-1 Top-100 ITT (95% CI)", color="#2b5c8f")
    b2 = axA.bar(xd, mech_bar, w_b, yerr=[mech_lo, mech_hi], capsize=3.2, label="Explained by Paired Points (95% CI)", color="#1b9e77")
    b3 = axA.bar(xd + w_b, res_bar, w_b, yerr=[res_lo, res_hi], capsize=3.2, label="Residual (95% CI)", color="#d95f02")
    axA.axhline(0, color="black", lw=0.8)
    axA.set_xticks(xd); axA.set_xticklabels([l for l, _ in decomp_specs], fontsize=8.5)
    axA.set_ylabel("Year-1 Top-100 Probability (pp)")
    axA.set_title("A. Across Designs (2009–2024)", fontsize=10.0, pad=10)

    # Panel B: Primary 2.5% Split by Tour Format (ATP Best-of-5 vs WTA Best-of-3)
    bdp_fig = arm2_results["baseline_descriptives_primary"]
    tour_specs = [
        (f"ATP (Bo5)\n{bdp_fig['winner_atp_r64_plus_pct']:.1f}% reach R64+", arm2_results["tour_split_primary_2009_2024"]["ATP"]),
        (f"WTA (Bo3)\n{bdp_fig['winner_wta_r64_plus_pct']:.1f}% reach R64+", arm2_results["tour_split_primary_2009_2024"]["WTA"]),
    ]
    xt = np.arange(len(tour_specs))
    t_obs, t_obs_lo, t_obs_hi = [], [], []
    t_mec, t_mec_lo, t_mec_hi = [], [], []
    t_res, t_res_lo, t_res_hi = [], [], []
    for _, obj in tour_specs:
        ov = 100.0 * obj["obs_100_raw"]; oci = obj["observed_top100_yr1"]["ci95_raw"]
        t_obs.append(ov); t_obs_lo.append(ov - 100.0 * oci[0]); t_obs_hi.append(100.0 * oci[1] - ov)
        ev = 100.0 * obj["full_explained_raw"]; eci = obj["uncertainty_100"]["expl_ci95_raw"]
        t_mec.append(ev); t_mec_lo.append(ev - 100.0 * eci[0]); t_mec_hi.append(100.0 * eci[1] - ev)
        rv = 100.0 * obj["full_residual_100_raw"]; rci = obj["residual_full_paired_100"]["ci95_raw"]
        t_res.append(rv); t_res_lo.append(rv - 100.0 * rci[0]); t_res_hi.append(100.0 * rci[1] - rv)
    axB.bar(xt - w_b, t_obs, w_b, yerr=[t_obs_lo, t_obs_hi], capsize=3.2, color="#2b5c8f")
    axB.bar(xt, t_mec, w_b, yerr=[t_mec_lo, t_mec_hi], capsize=3.2, color="#1b9e77")
    axB.bar(xt + w_b, t_res, w_b, yerr=[t_res_lo, t_res_hi], capsize=3.2, color="#d95f02")
    axB.axhline(0, color="black", lw=0.8)
    axB.set_xticks(xt); axB.set_xticklabels([l for l, _ in tour_specs], fontsize=8.5)
    axB.set_title("B. Primary 2.5% by Tour Format", fontsize=10.0, pad=10)
    axB.tick_params(axis="y", left=False)

    fig.legend(
        handles=[b1, b2, b3],
        labels=["Observed Year-1 Top-100 ITT (95% CI)", "Explained by Paired Points (95% CI)", "Residual (95% CI)"],
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.4
    )
    fig.subplots_adjust(top=0.84, bottom=0.17, left=0.075, right=0.985)
    fig.savefig(FIG_DIR / "fig2_mechanical_decomposition.pdf"); plt.close(fig)

    # Fig 3: Dynamic Career Effects (Year-1 vs Year-2 vs Survival vs Skill)
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    out_specs = [
        ("sec_top100_yr1", "Top-100\nYear 1"), ("sec_da_12m", "Direct Acc.\nYear 1"),
        ("P3_top100_yr2", "Top-100\nYear 2 (P3)"), ("P1_active_24m", "Active Pro\n24m (P1)"),
        ("P4_elo_adj_win_12m", "Elo-Adj Win\n12m (P4)"),
    ]
    x_o = np.arange(len(out_specs))
    series_cfg = [
        ("Design 1: 2.5% Pt Share (Primary)", arm2_results["estimates"], "PtShare_2.5pct_Clean|", "#1b9e77", -0.22),
        ("Design 1: Decider $\\leq 2$g (2009–24)", arm2_results["estimates"], "Decider2g_Clean_2009_2024|", "#2b5c8f", 0.0),
        ("Design 2: Top-4 LL Lottery", arm1_results["estimates"], "Clean_ExCOVID|", "#d95f02", +0.22),
    ]
    for lbl, src_d, pref, col, off in series_cfg:
        pts_v, lo_v, hi_v = [], [], []
        for ok, _ in out_specs:
            r = src_d[pref + ok]
            pts_v.append(100 * r["coef_raw"])
            lo_v.append(100 * (r["coef_raw"] - r["ci95_raw"][0]))
            hi_v.append(100 * (r["ci95_raw"][1] - r["coef_raw"]))
        ax.errorbar(x_o + off, pts_v, yerr=[lo_v, hi_v], fmt="o", color=col, label=lbl, capsize=3.5, lw=1.6, ms=5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x_o); ax.set_xticklabels([l for _, l in out_specs])
    ax.set_ylabel("Effect Estimate (percentage points, 95% CI)")
    ax.set_title("Grand Slam Main-Draw Entry Effects Across Horizons and Designs")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_dynamic_effects.pdf"); plt.close(fig)

    # Fig 4: Local-Linear Bandwidth Sensitivity (2009-2024 Clean Sample)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.4), sharex=True)
    bws = [0.025, 0.035, 0.05, 0.075]
    panels_f4 = [
        ("sec_top100_yr1", "Observed Year-1 Top-100 (pp)", "#2b5c8f"),
        ("y_resid_full_100", "Residual Year-1 Top-100 after Points (pp)", "#d95f02"),
        ("P3_top100_yr2", "Year-2 Top-100, P3 (pp)", "#1b9e77"),
        ("P4_elo_adj_win_12m", "12m Frozen-Elo Win Rate, P4 (pp)", "#7570b3"),
    ]
    for ax_i, (yk, title_k, col_k) in zip(axes.flat, panels_f4):
        recs = arm2_results["local_linear_smooth_2009_2024"][yk]
        ys = [100 * r["coef"] for r in recs]
        lo = [100 * (r["coef"] - r["ci95"][0]) for r in recs]
        hi = [100 * (r["ci95"][1] - r["coef"]) for r in recs]
        ax_i.axhline(0, color="black", lw=0.8)
        ax_i.errorbar(bws, ys, yerr=[lo, hi], fmt="-o", color=col_k, capsize=4, lw=1.6)
        ax_i.set_title(title_k, fontsize=9.5)
        ax_i.set_xticks(bws); ax_i.set_xticklabels([f"{b:.3f}" for b in bws])
    axes[1, 0].set_xlabel("Point-Share Bandwidth $|s - 0.5| \\leq h$")
    axes[1, 1].set_xlabel("Point-Share Bandwidth $|s - 0.5| \\leq h$")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_bw_sensitivity.pdf"); plt.close(fig)

    # =========================================================================
    # 4 COMPACT LATEX TABLES (ALIGNED 1-TO-1 WITH PAPER TABLE NUMBERS)
    # =========================================================================
    # Table 1: Design Balance & First Stage
    t1 = [
        "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{Baseline covariate balance and first-stage main-draw entry across identification designs (clean non-COVID, non-Wimbledon-2022 samples).}",
        "\\label{tab:balance}",
        "\\begin{tabular}{lrrrrrr}", "\\toprule",
        " & \\multicolumn{2}{c}{Design 1: 2.5\\% Share} & \\multicolumn{2}{c}{Design 1: Decider (09--24)} & \\multicolumn{2}{c}{Design 2: Top-4 Lottery} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "Baseline Covariate & Diff. & $p_{\\text{RI}}$ & Diff. & $p_{\\text{RI}}$ & Diff. & $p_{\\text{RI}}$ \\\\",
        "\\midrule",
    ]
    for ck, lbl, fmt in [
        ("elo_exp", "Pre-Q3 Elo Win Prob.", "+.3f"), ("elo0", "Pre-Q3 All-Level Elo", "+.1f"),
        ("log_r0", "Log Pre-Qualifying Rank", "+.3f"), ("log_r_lag52", "Log 52-Week Lagged Rank", "+.3f"),
        ("r_lag52", "52-Week Lagged Rank (linear)", "+.1f"),
        ("age0", "Player Age (years)", "+.2f"), ("prior_q3_cnt", "Prior Career Q3 Count", "+.2f"),
        ("is_home", "Home-Country Indicator", "+.3f"),
    ]:
        b2p = arm2_results["balance"]["PtShare_2.5pct_Clean"][ck]
        b2d = arm2_results["balance"]["Decider2g_Clean_2009_2024"][ck]
        b1 = arm1_results["balance_clean"].get(ck)
        b1_s = f"{tex_num(b1['coef'], fmt)} & {tex_p(b1['p_ri'])}" if b1 else "--- & ---"
        t1.append(f"{lbl} & {tex_num(b2p['coef'], fmt)} & {tex_p(b2p['p_ri'])} & {tex_num(b2d['coef'], fmt)} & {tex_p(b2d['p_ri'])} & {b1_s} \\\\")
    om2p = arm2_results["omnibus_balance"]["PtShare_2.5pct_Clean"]
    om2d = arm2_results["omnibus_balance"]["Decider2g_Clean_2009_2024"]
    om1 = arm1_results["omnibus_balance_clean"]
    fs2p = arm2_results["first_stage"]["PtShare_2.5pct_Clean"]
    fs2d = arm2_results["first_stage"]["Decider2g_Clean_2009_2024"]
    t1 += [
        "\\midrule",
        f"Omnibus Joint Balance $F$ ($p$) & \\multicolumn{{2}}{{c}}{{$F={om2p['f_stat']:.2f}$ ($p={om2p['p_joint']:.3f}$)}} & \\multicolumn{{2}}{{c}}{{$F={om2d['f_stat']:.2f}$ ($p={om2d['p_joint']:.3f}$)}} & \\multicolumn{{2}}{{c}}{{$F={om1['f_stat']:.2f}$ ($p={om1['p_joint']:.3f}$)}} \\\\",
        f"First-Stage Main-Draw Jump & \\multicolumn{{2}}{{c}}{{$+${fs2p['first_stage_pct']:.1f}\\,pp ({100*fs2p['p_md_given_loss']:.1f}\\% LL)}} & \\multicolumn{{2}}{{c}}{{$+${fs2d['first_stage_pct']:.1f}\\,pp ({100*fs2d['p_md_given_loss']:.1f}\\% LL)}} & \\multicolumn{{2}}{{c}}{{$+$100.0\\,pp (exact)}} \\\\",
        f"Strata (ATP / WTA obs.) & \\multicolumn{{2}}{{c}}{{{arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_strata']} ({arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_atp']} / {arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_wta']})}} & \\multicolumn{{2}}{{c}}{{{arm2_results['balance']['Decider2g_Clean_2009_2024']['elo0']['n_strata']} ({arm2_results['balance']['Decider2g_Clean_2009_2024']['elo0']['n_atp']} / {arm2_results['balance']['Decider2g_Clean_2009_2024']['elo0']['n_wta']})}} & \\multicolumn{{2}}{{c}}{{{arm1_results['balance_clean']['elo0']['n_strata']} ({arm1_results['balance_clean']['elo0']['n_atp']} / {arm1_results['balance_clean']['elo0']['n_wta']})}} \\\\",
        "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{3pt}",
        "\\parbox{0.96\\textwidth}{\\scriptsize Note: Within-stratum differences (winner minus loser in Design~1; admitted minus non-admitted top-4 loser in Design~2) with 5,000-permutation RI $p$-values. Omnibus $F$-test uses log lagged rank alongside Elo, log current rank, age, and prior Q3 appearances (plus Q3 game margin in Design~2). First-stage jump is $P(\\text{Main Draw}\\mid W) - P(\\text{Main Draw}\\mid L)$; the parenthetical percentage is the share of Q3 losers admitted as lucky losers.}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab1_design_balance.tex").write_text("\n".join(t1) + "\n")

    # Table 2: Mechanical 52-Week Ranking-Point Decomposition (incl. Panel D: ATP vs WTA Split!)
    t2 = [
        "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.1pt}",
        "\\caption{Full paired 52-week ranking-point counterfactual decomposition (2009--2024 ATP/WTA schedules, net of lucky-loser points), covariate-adjusted residuals, tour split, and Wimbledon 2022 zero-points check.}",
        "\\label{tab:simulator}",
        "\\begin{tabular}{lrrrrrrr}", "\\toprule",
        "Specification (2009--2024) & $M$ & Obs. & R1 & Full Pts (95\\% CI) & Share [Boot CI] & Residual (95\\% CI) & $p_{\\text{RI}}$ \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel A: Year-1 Top-100 Probability, Unadjusted (pp)}} \\\\",
    ]
    for lbl, wk in [
        ("Design 1: 2.5\\% Share (Primary)", "PtShare_2.5pct_Clean_2009_2024"),
        ("Design 1: 3.5\\% Share", "PtShare_3.5pct_Clean_2009_2024"),
        ("Design 1: Decider $\\le 2$g", "Decider2g_Clean_2009_2024"),
    ]:
        m = arm2_results["mechanical_simulator_2009_2024"][wk]
        rf = m["residual_full_paired_100"]
        u = m["uncertainty_100"]
        sh_s = f"{100*u['share_raw']:.0f}\\% [{100*u['share_boot_ci95_raw'][0]:.0f}\\%, {100*u['share_boot_ci95_raw'][1]:.0f}\\%]"
        t2.append(
            f"{lbl} & {m['observed_top100_yr1']['n_strata']} & {tex_num(100*m['obs_100_raw'], '+.1f')} & "
            f"{tex_num(100*m['r1_explained_raw'], '+.1f')} & {tex_num(100*m['full_explained_raw'], '+.1f')} {tex_ci(u['expl_ci95_raw'])} & "
            f"{sh_s} & {tex_num(100*m['full_residual_100_raw'], '+.1f')} {tex_ci(rf['ci95_raw'])} & {tex_p(rf['p_ri'])} \\\\"
        )
    a1s = arm1_results["arm1_mechanical_sim_2009_2024"]
    t2.append(
        f"Design 2: Top-4 LL Lottery & {a1s['obs_itt']['n_strata']} & {tex_num(100*a1s['obs_itt']['coef_raw'], '+.1f')} & --- & "
        f"{tex_num(a1s['explained_pp'], '+.1f')} {tex_ci(a1s['explained_ci95_raw'])} & --- & "
        f"{tex_num(100*a1s['residual_after_ll_pts']['coef_raw'], '+.1f')} {tex_ci(a1s['residual_after_ll_pts']['ci95_raw'])} & {tex_p(a1s['residual_after_ll_pts']['p_ri'])} \\\\"
    )
    w22_y1 = arm2_results["wim22_all_31_pairs"]["sec_top100_yr1"]
    t2.append(
        f"Wimbledon 2022 (0 pts) & {w22_y1['n_strata']} & {tex_num(100*w22_y1['coef_raw'], '+.1f')} & 0.0 & 0.0 & --- & "
        f"{tex_num(100*w22_y1['coef_raw'], '+.1f')} {tex_ci(w22_y1['ci95_raw'])} & {tex_p(w22_y1['p_ri'])} \\\\"
    )
    t2 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel B: Year-1 Top-100 Probability, Covariate-Adjusted for Log Lagged Rank \\& Pre-Q3 Elo (pp)}} \\\\",
    ]
    for lbl, wk in [
        ("Design 1: 2.5\\% Share (Primary)", "PtShare_2.5pct_Clean_2009_2024"),
        ("Design 1: 3.5\\% Share", "PtShare_3.5pct_Clean_2009_2024"),
        ("Design 1: Decider $\\le 2$g", "Decider2g_Clean_2009_2024"),
    ]:
        m = arm2_results["mechanical_simulator_2009_2024"][wk]
        oa = m["observed_top100_yr1_adj"]
        ra = m["residual_full_paired_100_adj"]
        sh_a = f"{100*m['full_explained_adj_raw']/m['obs_100_adj_raw']:.0f}\\%"
        t2.append(
            f"{lbl} & {oa['n_strata']} & {tex_num(100*m['obs_100_adj_raw'], '+.1f')} & --- & "
            f"{tex_num(100*m['full_explained_adj_raw'], '+.1f')} & {sh_a} & "
            f"{tex_num(100*m['full_residual_100_adj_raw'], '+.1f')} {tex_ci(ra['ci95_raw'])} & {tex_p(ra['p_ri'])} \\\\"
        )
    t2 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel C: Year-1 Top-104 Direct-Acceptance Threshold, Unadjusted (pp)}} \\\\",
    ]
    for lbl, wk in [("Design 1: 2.5\\% Share (Primary)", "PtShare_2.5pct_Clean_2009_2024"), ("Design 1: Decider $\\le 2$g", "Decider2g_Clean_2009_2024")]:
        m = arm2_results["mechanical_simulator_2009_2024"][wk]
        rf = m["residual_full_paired_104"]
        u4 = m["uncertainty_104"]
        sh4 = f"{100*u4['share_raw']:.0f}\\%"
        t2.append(
            f"{lbl} & {m['observed_top104_yr1']['n_strata']} & {tex_num(100*m['obs_104_raw'], '+.1f')} & --- & "
            f"{tex_num(100*m['full_explained_104_raw'], '+.1f')} {tex_ci(u4['expl_ci95_raw'])} & {sh4} & "
            f"{tex_num(100*m['full_residual_104_raw'], '+.1f')} {tex_ci(rf['ci95_raw'])} & {tex_p(rf['p_ri'])} \\\\"
        )
    t2 += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Panel D: Tour Split in Primary 2.5\\% Window, Year-1 Top-100 Unadjusted (pp)}} \\\\",
    ]
    for t_lbl, t_key in [("ATP Only (Best-of-5 Main Draw)", "ATP"), ("WTA Only (Best-of-3 Main Draw)", "WTA")]:
        mt = arm2_results["tour_split_primary_2009_2024"][t_key]
        rft = mt["residual_full_paired_100"]
        ut = mt["uncertainty_100"]
        sht = f"{mt['share_pct']:.0f}\\%" if mt["share_pct"] is not None else "---"
        t2.append(
            f"{t_lbl} & {mt['observed_top100_yr1']['n_strata']} & {tex_num(100*mt['obs_100_raw'], '+.1f')} & "
            f"{tex_num(100*mt['r1_explained_raw'], '+.1f')} & {tex_num(100*mt['full_explained_raw'], '+.1f')} {tex_ci(ut['expl_ci95_raw'])} & "
            f"{sht} & {tex_num(100*mt['full_residual_100_raw'], '+.1f')} {tex_ci(rft['ci95_raw'])} & {tex_p(rft['p_ri'])} \\\\"
        )
    t2 += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{3pt}",
        "\\parbox{0.98\\textwidth}{\\scriptsize Note: $M$ is pairs (Design~1, Wimbledon 2022) or strata (Design~2); R1 is first-round-only points explained; Full Pts 95\\% CIs are clustered by player; Share [Boot CI] uses 5,000 paired bootstrap resamples conditional on positive observed ITT (for Primary 2.5\\%, \\SimPrimarySharePctDenomLeZero\\% of draws have $\\le 0$ ITT, \\SimPrimarySharePctResidLeZero\\% have residual $\\le 0$, and \\SimPrimarySharePctShareGeHundred\\% have positive ITT with share $\\ge 100$\\%). In Design~1, losers admitted as lucky losers receive the net increment (opponent's qualifier points minus their own lucky-loser points). Panel~B partials out log 52-week lagged rank and pre-Q3 Elo within pairs; its $p$-values are approximate residualized RI (2,000 permutations).}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab2_mechanical_simulator.tex").write_text("\n".join(t2) + "\n")

    # Table 3: Primary Outcomes P1-P4
    t3 = [
        "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}",
        "\\caption{Primary persistence and skill outcomes (P1--P4) across identification designs and windows with unadjusted Monte Carlo randomization-inference ($10{,}000$ permutations) and Holm FWER $p$-values.}",
        "\\label{tab:primaries}",
        "\\begin{tabular}{lrrrrrrr}", "\\toprule",
        "Outcome & $N$ & Ctrl & Est. & 95\\% CI & $p_{\\text{RI}}$ & $p_{\\text{Holm}}$ & MDE \\\\",
        "\\midrule",
    ]
    p_meta = [
        ("P1_active_24m", "P1: Active at 24m (pp)", 100.0, "+.1f", ".1f"),
        ("P2_log_pts_24m", "P2: Log Points at 24m", 1.0, "+.2f", ".2f"),
        ("P3_top100_yr2", "P3: Top-100 Yr 2 (pp)", 100.0, "+.1f", ".1f"),
        ("P4_elo_adj_win_12m", "P4: Elo-Adj Win 12m (pp)", 100.0, "+.1f", ".1f"),
    ]
    for panel_lbl, src_d, holm_d, pref in [
        ("\\textbf{Panel A: Design 1 Primary --- 2.5\\% Point-Share Matched Pairs (Clean)}", arm2_results["estimates"], arm2_results["holm_primaries"]["PtShare_2.5pct_Clean"], "PtShare_2.5pct_Clean|"),
        ("\\textbf{Panel B: Design 1 Precision --- Decider $\\le 2$g Matched Pairs (2009--2024 Clean)}", arm2_results["estimates"], arm2_results["holm_primaries"]["Decider2g_Clean_2009_2024"], "Decider2g_Clean_2009_2024|"),
        ("\\textbf{Panel C: Design 1 Full-Span --- Decider $\\le 2$g Matched Pairs (All Clean Seasons)}", arm2_results["estimates"], arm2_results["holm_primaries"]["Decider2g_Clean_Full"], "Decider2g_Clean_Full|"),
        ("\\textbf{Panel D: Design 2 Corroboration --- Top-4 Lucky-Loser Lottery (Clean)}", arm1_results["estimates"], arm1_results["holm_primaries"]["Clean_ExCOVID"], "Clean_ExCOVID|"),
    ]:
        t3.append(f"\\multicolumn{{8}}{{l}}{{{panel_lbl}}} \\\\")
        for yk, ylbl, sc, f_est, f_c in p_meta:
            r = src_d[pref + yk]
            t3.append(f"{ylbl} & {r['n']} & {tex_num(r['ctrl_mean_raw']*sc, f_c)} & {tex_num(r['coef_raw']*sc, f_est)} & {tex_ci(r['ci95_raw'], sc, f_est)} & {tex_p(r['p_ri'])} & {tex_p(holm_d[yk])} & {format(r['mde_80_raw']*sc, f_c)} \\\\")
        t3.append("\\midrule")
    t3[-1] = "\\bottomrule"
    t3 += [
        "\\end{tabular}",
        "\\par\\vspace{3pt}",
        "\\parbox{0.96\\textwidth}{\\scriptsize Note: Binary outcomes and win rates scaled to percentage points (pp); P2 is in $\\ln(1+\\text{points})$. Standard errors clustered by player; RI uses 10,000 within-stratum permutations with $p=(b+1)/(N+1)$ and Holm step-down across P1--P4 within each panel. No unadjusted primary outcome survives Holm correction in any panel. After within-pair covariate adjustment for log 52-week lagged rank and pre-Q3 Elo, Panel~C yields a positive P4 estimate ($\\PFourDecFullAdj$~pp, 95\\% CI $[\\PFourDecFullAdjLo, \\PFourDecFullAdjHi]$, approximate $p_{\\text{RI}} = \\PFourDecFullAdjP$, Holm $p = \\PFourDecFullAdjHolm$), while Panel~A remains null ($\\PFourPrimaryAdj$~pp, approximate $p_{\\text{RI}} = \\PFourPrimaryAdjP$).}",
        "\\end{table}",
    ]
    (TAB_DIR / "tab3_primary_outcomes.tex").write_text("\n".join(t3) + "\n")

    # Table 4: Point Schedules + Secondary Career-Ladder & Robustness Outcomes
    t4 = [
        "\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{1.5pt}",
        "\\caption{Grand Slam ranking-point schedules for 2009--2024 (Panel~A) and secondary career-ladder and robustness outcomes (Panel~B).}",
        "\\label{tab:schedules_ladder}",
        "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
        "\\multicolumn{7}{@{}l@{}}{\\textbf{Panel A: Total Grand Slam Points by Round Reached (2009--2024 Schedules)}} \\\\",
        "Tour & Era & Q3 & Q-R128 & Q-R64 & Q-R32 & LL-128/64 \\\\",
        "\\midrule",
        "ATP & 2009--2023 & 16 & 35 & 70 & 115 & 26/61 \\\\",
        "ATP & 2024 & 16 & 40 & 80 & 130 & 26/66 \\\\",
        "WTA & 2009--2013 & 50 & 60 & 160 & 220 & 50/150 \\\\",
        "WTA & 2014--2024 & 30 & 40 & 110 & 170 & 30/100 \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l@{}}{\\textbf{Panel B: Secondary Career-Ladder \\& Robustness Outcomes (Clean Samples)}} \\\\",
        "Outcome & \\multicolumn{2}{c}{Design 1 (2.5\\%)} & \\multicolumn{2}{c}{Design 1 (Decider)} & \\multicolumn{2}{c}{Design 2 (Lottery)} \\\\",
        " & Est. [95\\% CI] & $p_{\\text{RI}}$ & Est. [95\\% CI] & $p_{\\text{RI}}$ & Est. [95\\% CI] & $p_{\\text{RI}}$ \\\\",
        "\\midrule",
    ]
    def fmt_cell(rec: dict, sc: float, fmt: str) -> str:
        if rec.get("coef_raw") is None:
            return "--- & ---"
        ci = rec.get("ci95_raw")
        ci_s = f"[{tex_num(ci[0]*sc, fmt)},{tex_num(ci[1]*sc, fmt)}]" if ci else "---"
        return f"{tex_num(rec['coef_raw']*sc, fmt)} {ci_s} & {tex_p(rec.get('p_ri'))}"

    sec_rows = [
        ("sec_main_sh_12m", "Main-Draw Sh. 12m (pp)", 100.0, "+.1f"),
        ("sec_da_12m_atp_only", "Direct Acc. Y1, ATP (pp)", 100.0, "+.1f"),
        ("sec_da_24m_atp_only", "Direct Acc. Y2, ATP (pp)", 100.0, "+.1f"),
        ("P2_log_pts_24m_cond_active", "Log Pts 24m (Active)", 1.0, "+.2f"),
        ("sec_elo_delta_12m", "12m Elo Change (pts)", 1.0, "+.1f"),
        ("sec_active_36m", "Active Pro at 36m (pp)", 100.0, "+.1f"),
    ]
    for yk, ylbl, sc, fmt in sec_rows:
        r2p = arm2_results["estimates"][f"PtShare_2.5pct_Clean|{yk}"]
        r2d = arm2_results["estimates"][f"Decider2g_Clean_2009_2024|{yk}"]
        a1_key = f"Clean_ATP_Only|{yk.replace('_atp_only', '')}" if "_atp_only" in yk else f"Clean_ExCOVID|{yk}"
        r1 = arm1_results["estimates"][a1_key]
        t4.append(f"{ylbl} & {fmt_cell(r2p, sc, fmt)} & {fmt_cell(r2d, sc, fmt)} & {fmt_cell(r1, sc, fmt)} \\\\")
    t4 += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TAB_DIR / "tab4_schedules_and_ladder.tex").write_text("\n".join(t4) + "\n")

    # =========================================================================
    # DETERMINISTIC MACROS (paper/numbers.tex) — formatted ONCE from unrounded floats!
    # =========================================================================
    a2p = lambda k: arm2_results["estimates"][f"PtShare_2.5pct_Clean|{k}"]
    a2p_adj = lambda k: arm2_results["estimates_cov_adjusted"][f"PtShare_2.5pct_Clean|{k}"]
    a2d09 = lambda k: arm2_results["estimates"][f"Decider2g_Clean_2009_2024|{k}"]
    a2df = lambda k: arm2_results["estimates"][f"Decider2g_Clean_Full|{k}"]
    a2df_adj = lambda k: arm2_results["estimates_cov_adjusted"][f"Decider2g_Clean_Full|{k}"]
    a1c = lambda k: arm1_results["estimates"][f"Clean_ExCOVID|{k}"]
    sim25 = arm2_results["mechanical_simulator_2009_2024"]["PtShare_2.5pct_Clean_2009_2024"]
    sim35 = arm2_results["mechanical_simulator_2009_2024"]["PtShare_3.5pct_Clean_2009_2024"]
    simdec = arm2_results["mechanical_simulator_2009_2024"]["Decider2g_Clean_2009_2024"]
    sim_atp = arm2_results["tour_split_primary_2009_2024"]["ATP"]
    sim_wta = arm2_results["tour_split_primary_2009_2024"]["WTA"]
    u25 = sim25["uncertainty_100"]
    u35 = sim35["uncertainty_100"]
    udec = simdec["uncertainty_100"]
    bdp = arm2_results["baseline_descriptives_primary"]
    fs_p = arm2_results["first_stage"]["PtShare_2.5pct_Clean"]
    fs_d = arm2_results["first_stage"]["Decider2g_Clean_2009_2024"]
    sk_p = arm2_results["lag_rank_skew_diagnostics"]["PtShare_2.5pct_Clean"]
    ll_sh_vals = [x["share_pct"] for x in arm2_results["local_linear_explained_shares"]]
    a1_v1_min_holm = min(v for v in arm1_results["holm_primaries"]["Clean_v1Def_k4_1to3"].values() if v is not None)
    e06 = slot_rates_by_era["2006_2017"]
    e18 = slot_rates_by_era["2018_2024"]

    macros = {
        "SackmannShaShort": sha[:7],
        "TotalQThreeRows": f"{len(panel):,}",
        "AtpQThreeRows": f"{diag_atp['total_q3_rows']:,}",
        "WtaQThreeRows": f"{diag_wta['total_q3_rows']:,}",
        "RetWoDropped": f"{diag_atp['ret_wo_q3_rows'] + diag_wta['ret_wo_q3_rows']:,}",
        "TotalStrataSixToTwentyFour": f"{arm1_strata_funnel['total_2006_2024_strata']:,}",
        "ArmOneAllStrata": f"{arm1_strata_funnel['pure_all_K1to3_k4_1to3']:,}",
        "ArmOneCleanStrata": f"{arm1_strata_funnel['pure_clean_ex_covid_wim22']:,}",
        "ArmOneCleanObs": f"{a1c('P4_elo_adj_win_12m')['n']:,}",
        "ArmOneCleanLLs": f"{a1c('P4_elo_adj_win_12m')['n_treated']:,}",
        "ArmOneDroppedKGeFour": f"{arm1_strata_funnel['K_tot_ge_4_and_k4_1to3_dropped_from_pure']:,}",
        "ArmOneKZeroStrata": f"{arm1_strata_funnel['K_tot_ge_1_and_k4_eq_0']:,}",
        "ArmOneVOneMinHolm": f"{a1_v1_min_holm:.3f}",
        "SlotOnePct": f"{slot_rates['slot_1']['admit_pct']:.1f}",
        "SlotTwoPct": f"{slot_rates['slot_2']['admit_pct']:.1f}",
        "SlotThreePct": f"{slot_rates['slot_3']['admit_pct']:.1f}",
        "SlotFourPct": f"{slot_rates['slot_4']['admit_pct']:.1f}",
        "SlotChiSq": f"{slot_uniformity['chi2']:.2f}",
        "SlotChiP": f"{slot_uniformity['p_value']:.2f}",
        "SlotEarlyChiSq": f"{e06['chi2']:.2f}",
        "SlotEarlyChiP": f"{e06['p_value']:.2f}",
        "SlotEarlyStrata": f"{e06['n_strata']:,}",
        "SlotLateChiSq": f"{e18['chi2']:.2f}",
        "SlotLateChiP": f"{e18['p_value']:.2f}",
        "SlotLateStrata": f"{e18['n_strata']:,}",
        "SlotGeFiveTotal": f"{slot_audit['ll_at_slot_ge5_total']:,}",
        "ArmOneOmnibusP": f"{arm1_omnibus['p_joint']:.3f}",
        "ArmOneLagRankDiff": f"{arm1_balance['r_lag52']['coef_raw']:+.1f}",
        "ArmOneLagRankP": f"{arm1_balance['r_lag52']['p_ri']:.3f}",
        "ArmOneLogLagDiff": f"{arm1_balance['log_r_lag52']['coef_raw']:+.3f}",
        "ArmOneLogLagP": f"{arm1_balance['log_r_lag52']['p_ri']:.3f}",
        "ArmOneAgeDiff": f"{arm1_balance['age0']['coef_raw']:+.2f}",
        "ArmOneAgeP": f"{arm1_balance['age0']['p_ri']:.3f}",
        "ArmTwoPrimaryPairs": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_strata']:,}",
        "ArmTwoPrimaryAtp": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_atp'] // 2:,}",
        "ArmTwoPrimaryWta": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['n_wta'] // 2:,}",
        "PrimaryUniquePlayers": f"{bdp['n_unique_players']:,}",
        "PrimaryMedianRank": f"{int(round(bdp['median_pre_rank']))}",
        "PrimaryRankQTwoFive": f"{int(round(bdp['q25_pre_rank']))}",
        "PrimaryRankQSevenFive": f"{int(round(bdp['q75_pre_rank']))}",
        "PrimaryOutsideTopHundredPct": f"{bdp['pct_outside_top100']:.1f}",
        "PrimaryWinnerROneTwoEightPct": f"{bdp['winner_r128_exit_pct']:.1f}",
        "PrimaryWinnerRSixFourPlusPct": f"{bdp['winner_r64_plus_pct']:.1f}",
        "PrimaryAtpRSixFourPlusPct": f"{bdp['winner_atp_r64_plus_pct']:.1f}",
        "PrimaryWtaRSixFourPlusPct": f"{bdp['winner_wta_r64_plus_pct']:.1f}",
        "PrimaryFirstStagePct": f"{fs_p['first_stage_pct']:.1f}",
        "PrimaryLoserLLPct": f"{100.0 * fs_p['p_md_given_loss']:.1f}",
        "PrimaryLoserLLCount": f"{fs_p['n_ll_losers']:,}",
        "PrimaryLateMult": f"{fs_p['late_multiplier']:.2f}",
        "DecZeroNineFirstStagePct": f"{fs_d['first_stage_pct']:.1f}",
        "DecZeroNineLoserLLPct": f"{100.0 * fs_d['p_md_given_loss']:.1f}",
        "ArmTwoPrimaryEloExpP": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['elo_exp']['p_ri']:.3f}",
        "ArmTwoPrimaryEloDiff": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['elo0']['coef_raw']:+.1f}",
        "ArmTwoPrimaryOmniP": f"{arm2_results['omnibus_balance']['PtShare_2.5pct_Clean']['p_joint']:.3f}",
        "ArmTwoPrimaryLagDiff": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['r_lag52']['coef_raw']:+.1f}",
        "ArmTwoPrimaryLagP": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['r_lag52']['p_ri']:.3f}",
        "PrimaryLogLagDiff": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['log_r_lag52']['coef_raw']:+.3f}",
        "PrimaryLogLagP": f"{arm2_results['balance']['PtShare_2.5pct_Clean']['log_r_lag52']['p_ri']:.3f}",
        "PrimaryLagMedian": f"{sk_p['median_diff']:+.1f}",
        "PrimaryLagSignP": f"{sk_p['sign_test_p']:.3f}",
        "PrimaryLagMaxDiff": f"{int(round(sk_p['max_diff'])):,}",
        "ArmTwoDecPairsZeroNine": f"{arm2_results['balance']['Decider2g_Clean_2009_2024']['elo0']['n_strata']:,}",
        "ArmTwoDecOmniP": f"{arm2_results['omnibus_balance']['Decider2g_Clean_2009_2024']['p_joint']:.3f}",
        "ArmTwoFullDecPairs": f"{arm2_results['balance']['Decider2g_Clean_Full']['elo0']['n_strata']:,}",
        # Headline outcomes (formatted once from exact unrounded floats)
        "YrOneTopHundredPrimary": f"{100*a2p('sec_top100_yr1')['coef_raw']:+.1f}",
        "YrOneTopHundredPrimaryLo": f"{100*a2p('sec_top100_yr1')['ci95_raw'][0]:+.1f}",
        "YrOneTopHundredPrimaryHi": f"{100*a2p('sec_top100_yr1')['ci95_raw'][1]:+.1f}",
        "YrOneTopHundredPrimaryP": f"{a2p('sec_top100_yr1')['p_ri']:.3f}",
        "YrOneTopHundredPrimaryPairs": f"{sim25['observed_top100_yr1']['n_strata']:,}",
        "YrOneTopHundredPrimaryAdj": f"{100*sim25['obs_100_adj_raw']:+.1f}",
        "YrOneTopHundredPrimaryAdjP": f"{sim25['observed_top100_yr1_adj']['p_ri']:.3f}",
        "YrOneTopHundredDec": f"{100*simdec['obs_100_raw']:+.1f}",
        "YrOneTopHundredDecLo": f"{100*a2d09('sec_top100_yr1')['ci95_raw'][0]:+.1f}",
        "YrOneTopHundredDecHi": f"{100*a2d09('sec_top100_yr1')['ci95_raw'][1]:+.1f}",
        "YrOneTopHundredDecP": f"{a2d09('sec_top100_yr1')['p_ri']:.3f}",
        "SimPrimaryObs": f"{100*sim25['obs_100_raw']:+.1f}",
        "SimPrimaryROne": f"{100*sim25['r1_explained_raw']:+.1f}",
        "SimPrimaryExpl": f"{100*sim25['full_explained_raw']:+.1f}",
        "SimPrimaryExplLo": f"{100*u25['expl_ci95_raw'][0]:+.1f}",
        "SimPrimaryExplHi": f"{100*u25['expl_ci95_raw'][1]:+.1f}",
        "SimPrimaryShare": f"{100*u25['share_raw']:.0f}",
        "SimPrimaryShareBootLo": f"{100*u25['share_boot_ci95_raw'][0]:.0f}",
        "SimPrimaryShareBootHi": f"{100*u25['share_boot_ci95_raw'][1]:.0f}",
        "SimPrimarySharePctResidLeZero": f"{u25['share_boot_pct_resid_le0']:.1f}",
        "SimPrimarySharePctShareGeHundred": f"{u25['share_boot_pct_share_ge100']:.1f}",
        "SimPrimarySharePctDenomLeZero": f"{u25['share_boot_pct_obs_le0']:.1f}",
        "SimPrimaryResid": f"{100*sim25['full_residual_100_raw']:+.1f}",
        "SimPrimaryResidLo": f"{100*sim25['residual_full_paired_100']['ci95_raw'][0]:+.1f}",
        "SimPrimaryResidHi": f"{100*sim25['residual_full_paired_100']['ci95_raw'][1]:+.1f}",
        "SimPrimaryResidHiAbs": f"{100*sim25['residual_full_paired_100']['ci95_raw'][1]:.1f}",
        "SimPrimaryResidP": f"{sim25['residual_full_paired_100']['p_ri']:.2f}",
        "SimPrimaryResidMde": f"{100*sim25['residual_full_paired_100']['mde_80_raw']:.1f}",
        "SimPrimaryResidAdj": f"{100*sim25['full_residual_100_adj_raw']:+.1f}",
        "SimPrimaryResidAdjLo": f"{100*sim25['residual_full_paired_100_adj']['ci95_raw'][0]:+.1f}",
        "SimPrimaryResidAdjHi": f"{100*sim25['residual_full_paired_100_adj']['ci95_raw'][1]:+.1f}",
        "SimPrimaryResidAdjHiAbs": f"{100*sim25['residual_full_paired_100_adj']['ci95_raw'][1]:.1f}",
        "SimPrimaryResidAdjP": f"{sim25['residual_full_paired_100_adj']['p_ri']:.3f}",
        "SimPrimaryResidAdjMde": f"{100*sim25['residual_full_paired_100_adj']['mde_80_raw']:.1f}",
        "SimPrimaryExplAdj": f"{100*sim25['full_explained_adj_raw']:+.1f}",
        "SimPrimaryShareAdj": f"{100*sim25['full_explained_adj_raw']/sim25['obs_100_adj_raw']:.0f}",
        "SimThreeFivePairs": f"{sim35['observed_top100_yr1']['n_strata']:,}",
        "SimThreeFiveObs": f"{100*sim35['obs_100_raw']:+.1f}",
        "SimThreeFiveShare": f"{100*u35['share_raw']:.0f}",
        "SimThreeFiveShareBootLo": f"{100*u35['share_boot_ci95_raw'][0]:.0f}",
        "SimThreeFiveShareBootHi": f"{100*u35['share_boot_ci95_raw'][1]:.0f}",
        "SimThreeFiveResid": f"{100*sim35['full_residual_100_raw']:+.1f}",
        "SimThreeFiveResidP": f"{sim35['residual_full_paired_100']['p_ri']:.2f}",
        "SimThreeFiveResidAdj": f"{100*sim35['full_residual_100_adj_raw']:+.1f}",
        "SimThreeFiveResidAdjP": f"{sim35['residual_full_paired_100_adj']['p_ri']:.3f}",
        "SimDecPairs": f"{simdec['observed_top100_yr1']['n_strata']:,}",
        "SimDecObs": f"{100*simdec['obs_100_raw']:+.1f}",
        "SimDecRone": f"{100*simdec['r1_explained_raw']:+.1f}",
        "SimDecExpl": f"{100*simdec['full_explained_raw']:+.1f}",
        "SimDecExplLo": f"{100*udec['expl_ci95_raw'][0]:+.1f}",
        "SimDecExplHi": f"{100*udec['expl_ci95_raw'][1]:+.1f}",
        "SimDecShare": f"{100*udec['share_raw']:.0f}",
        "SimDecShareBootLo": f"{100*udec['share_boot_ci95_raw'][0]:.0f}",
        "SimDecShareBootHi": f"{100*udec['share_boot_ci95_raw'][1]:.0f}",
        "SimDecResid": f"{100*simdec['full_residual_100_raw']:+.1f}",
        "SimDecResidP": f"{simdec['residual_full_paired_100']['p_ri']:.3f}",
        "SimDecResidAdj": f"{100*simdec['full_residual_100_adj_raw']:+.1f}",
        "SimDecResidAdjP": f"{simdec['residual_full_paired_100_adj']['p_ri']:.3f}",
        "AtpSimPairs": f"{sim_atp['observed_top100_yr1']['n_strata']:,}",
        "AtpSimObs": f"{100*sim_atp['obs_100_raw']:+.1f}",
        "AtpSimObsP": f"{sim_atp['observed_top100_yr1']['p_ri']:.2f}",
        "AtpSimExpl": f"{100*sim_atp['full_explained_raw']:+.1f}",
        "AtpSimResid": f"{100*sim_atp['full_residual_100_raw']:+.1f}",
        "AtpSimResidP": f"{sim_atp['residual_full_paired_100']['p_ri']:.2f}",
        "WtaSimPairs": f"{sim_wta['observed_top100_yr1']['n_strata']:,}",
        "WtaSimObs": f"{100*sim_wta['obs_100_raw']:+.1f}",
        "WtaSimObsP": f"{sim_wta['observed_top100_yr1']['p_ri']:.2f}",
        "WtaSimExpl": f"{100*sim_wta['full_explained_raw']:+.1f}",
        "WtaSimShare": f"{sim_wta['share_pct']:.0f}",
        "WtaSimResid": f"{100*sim_wta['full_residual_100_raw']:+.1f}",
        "WtaSimResidP": f"{sim_wta['residual_full_paired_100']['p_ri']:.2f}",
        "LlShareMin": f"{min(ll_sh_vals):.0f}",
        "LlShareMax": f"{max(ll_sh_vals):.0f}",
        "SimArmOneObs": f"{100*a1s['obs_itt']['coef_raw']:+.1f}",
        "SimArmOneObsP": f"{a1s['obs_itt']['p_ri']:.2f}",
        "SimArmOneExpl": f"{a1s['explained_pp']:+.1f}",
        "SimArmOneResid": f"{100*a1s['residual_after_ll_pts']['coef_raw']:+.1f}",
        "SimArmOneResidLo": f"{100*a1s['residual_after_ll_pts']['ci95_raw'][0]:+.1f}",
        "SimArmOneResidHi": f"{100*a1s['residual_after_ll_pts']['ci95_raw'][1]:+.1f}",
        "WimTwentyTwoPairs": f"{arm2_results['wim22_all_31_pairs']['n_pairs']:,}",
        "WimTwentyTwoEligiblePairs": f"{w22_y1['n_strata']:,}",
        "WimTwentyTwoTopHundred": f"{100*w22_y1['coef_raw']:+.1f}" if w22_y1.get("coef_raw") is not None else "0.0",
        "WimTwentyTwoTopHundredLo": f"{100*w22_y1['ci95_raw'][0]:+.1f}" if w22_y1.get("ci95_raw") is not None else "0.0",
        "WimTwentyTwoTopHundredHi": f"{100*w22_y1['ci95_raw'][1]:+.1f}" if w22_y1.get("ci95_raw") is not None else "0.0",
        "WimTwentyTwoTopHundredP": f"{w22_y1['p_ri']:.2f}" if w22_y1.get("p_ri") is not None else "1.00",
        "POnePrimary": f"{100*a2p('P1_active_24m')['coef_raw']:+.1f}",
        "POnePrimaryLo": f"{100*a2p('P1_active_24m')['ci95_raw'][0]:+.1f}",
        "POnePrimaryHi": f"{100*a2p('P1_active_24m')['ci95_raw'][1]:+.1f}",
        "POneDecZeroNineLo": f"{100*a2d09('P1_active_24m')['ci95_raw'][0]:+.1f}",
        "POneDecZeroNineHi": f"{100*a2d09('P1_active_24m')['ci95_raw'][1]:+.1f}",
        "POneDecFull": f"{100*a2df('P1_active_24m')['coef_raw']:+.1f}",
        "POneDecFullLo": f"{100*a2df('P1_active_24m')['ci95_raw'][0]:+.1f}",
        "POneDecFullHi": f"{100*a2df('P1_active_24m')['ci95_raw'][1]:+.1f}",
        "POneDecFullTost": f"{a2df('P1_active_24m')['tost_5pp_p']:.3f}",
        "PThreePrimary": f"{100*a2p('P3_top100_yr2')['coef_raw']:+.1f}",
        "PThreePrimaryLo": f"{100*a2p('P3_top100_yr2')['ci95_raw'][0]:+.1f}",
        "PThreePrimaryHi": f"{100*a2p('P3_top100_yr2')['ci95_raw'][1]:+.1f}",
        "PFourPrimary": f"{100*a2p('P4_elo_adj_win_12m')['coef_raw']:+.1f}",
        "PFourPrimaryLo": f"{100*a2p('P4_elo_adj_win_12m')['ci95_raw'][0]:+.1f}",
        "PFourPrimaryHi": f"{100*a2p('P4_elo_adj_win_12m')['ci95_raw'][1]:+.1f}",
        "PFourPrimaryP": f"{a2p('P4_elo_adj_win_12m')['p_ri']:.2f}",
        "PFourPrimaryAdj": f"{100*a2p_adj('P4_elo_adj_win_12m')['coef_raw']:+.1f}",
        "PFourPrimaryAdjP": f"{a2p_adj('P4_elo_adj_win_12m')['p_ri']:.2f}",
        "PFourDecFull": f"{100*a2df('P4_elo_adj_win_12m')['coef_raw']:+.1f}",
        "PFourDecFullLo": f"{100*a2df('P4_elo_adj_win_12m')['ci95_raw'][0]:+.2f}",
        "PFourDecFullHi": f"{100*a2df('P4_elo_adj_win_12m')['ci95_raw'][1]:+.2f}",
        "PFourDecFullP": f"{a2df('P4_elo_adj_win_12m')['p_ri']:.3f}",
        "PFourDecFullHolm": f"{arm2_results['holm_primaries']['Decider2g_Clean_Full']['P4_elo_adj_win_12m']:.3f}",
        "PFourDecFullAdj": f"{100*a2df_adj('P4_elo_adj_win_12m')['coef_raw']:+.1f}",
        "PFourDecFullAdjLo": f"{100*a2df_adj('P4_elo_adj_win_12m')['ci95_raw'][0]:+.1f}",
        "PFourDecFullAdjHi": f"{100*a2df_adj('P4_elo_adj_win_12m')['ci95_raw'][1]:+.1f}",
        "PFourDecFullAdjP": f"{a2df_adj('P4_elo_adj_win_12m')['p_ri']:.3f}",
        "PFourDecFullAdjHolm": f"{arm2_results['holm_primaries_cov_adjusted']['Decider2g_Clean_Full']['P4_elo_adj_win_12m']:.3f}",
        "ArmOnePTwo": f"{a1c('P2_log_pts_24m')['coef_raw']:+.2f}",
        "ArmOnePTwoP": f"{a1c('P2_log_pts_24m')['p_ri']:.3f}",
        "ArmOnePTwoHolm": f"{arm1_results['holm_primaries']['Clean_ExCOVID']['P2_log_pts_24m']:.3f}",
        "ArmOnePTwoAdj": f"{arm1_results['estimates_cov_adjusted']['Clean_ExCOVID|P2_log_pts_24m']['coef_raw']:+.2f}",
        "ArmOnePTwoAdjP": f"{arm1_results['estimates_cov_adjusted']['Clean_ExCOVID|P2_log_pts_24m']['p_ri']:.3f}",
        "ArmOneMainShare": f"{100*a1c('sec_main_sh_12m')['coef_raw']:+.1f}",
        "ArmOneMainShareP": f"{a1c('sec_main_sh_12m')['p_ri']:.3f}",
        "ArmOneMdePThree": f"{100*a1c('P3_top100_yr2')['mde_80_raw']:.1f}",
        "UntaggedInMdTotal": f"{sum(v for k, v in diag_atp['in_md_losers_audit']['by_entry_tag'].items() if k != 'LL') + sum(v for k, v in diag_wta['in_md_losers_audit']['by_entry_tag'].items() if k != 'LL'):,}",
        "UntaggedInMdWta": f"{sum(v for k, v in diag_wta['in_md_losers_audit']['by_entry_tag'].items() if k != 'LL'):,}",
    }
    macro_lines = ["% Auto-generated by src/01_q3_engine.py (v3.2) — do not edit by hand"] + [
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()
    ]
    (PAPER_DIR / "paper" / "numbers.tex").write_text("\n".join(macro_lines) + "\n")

    full_out = {
        "version": "v3.2",
        "pinned_sackmann_sha": sha,
        "point_schedules_2009_2024": {"ATP_QUAL": ATP_TOTAL_PTS_QUAL, "ATP_LL": ATP_TOTAL_PTS_LL, "WTA_QUAL": WTA_TOTAL_PTS_QUAL, "WTA_LL": WTA_TOTAL_PTS_LL},
        "diagnostics": {"atp": diag_atp, "wta": diag_wta},
        "slot_audit": slot_audit,
        "arm1_lottery": arm1_results,
        "arm2_q3_itt": arm2_results,
        "power": power_table,
        "macros": macros,
    }
    (OUT_DIR / "engine_results.json").write_text(json.dumps(full_out, indent=2) + "\n")

    # Append output file checksums to MANIFEST.json
    for rel in ("data/engine_results.json", "data/power.json", "data/slot_audit.json", "paper/numbers.tex"):
        op = PAPER_DIR / rel
        manifest["output_files"].append({"file": rel, "bytes": op.stat().st_size, "sha256": sha256_file(op)})
    (OUT_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("COMPLETE (v3.2): Wrote engine_results.json, MANIFEST.json, expected_input_hashes.json, numbers.tex, 4 tables, 4 PDFs.")


if __name__ == "__main__":
    main()
