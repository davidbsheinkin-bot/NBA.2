import os
import re
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import norm

IMPORTANT_STATUSES = {"out", "doubtful", "o", "d"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

def get_auto_espn_injuries(event_id, home_abbr, away_abbr, session, inj_damp=0.65):
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={event_id}"
    try:
        resp = session.get(url, timeout=5)
        if resp.status_code != 200:
            return "", 0.0
        data = resp.json()
        injuries_by_team = {home_abbr: [], away_abbr: []}
        out_weight = {home_abbr: 0.0, away_abbr: 0.0}
        for team_block in data.get("injuries", []):
            abbr = team_block.get("team", {}).get("abbreviation", "")
            if abbr not in injuries_by_team:
                continue
            for inj in team_block.get("injuries", []):
                name = inj.get("athlete", {}).get("displayName", "").strip()
                status = (inj.get("status") or "").strip()
                status_l = status.lower()
                if not name:
                    continue
                injuries_by_team[abbr].append(f"{name} - {status}" if status else name)
                if status_l in IMPORTANT_STATUSES or any(k in status_l for k in ["out", "doubtful"]):
                    out_weight[abbr] += 1.8 if ("out" in status_l or status_l == "o") else 0.9

        raw_adj = -(min(out_weight[home_abbr], 5.4) + min(out_weight[away_abbr], 5.4))
        auto_total_adj = round(float(np.clip(raw_adj * inj_damp, -8.0, 0.0)), 1)
        all_parts = [f"{a}: {', '.join(injuries_by_team[a][:4])}" for a in [home_abbr, away_abbr] if injuries_by_team[a]]
        return " | ".join(all_parts), auto_total_adj
    except Exception:
        return "", 0.0

def get_target_nba_slate(session):
    us_now = datetime.now(ZoneInfo("America/New_York"))
    for offset in [0, 1, 2]:
        d_str = (us_now + timedelta(days=offset)).strftime("%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d_str}"
        try:
            r = session.get(url, timeout=8)
            if r.status_code == 200:
                evs = [ev for ev in r.json().get("events", []) if ev["competitions"][0]["status"]["type"]["state"] in ("pre", "in")]
                if evs:
                    return d_str, evs
        except Exception:
            continue
    return us_now.strftime("%Y%m%d"), []

def build_team_stats(session):
    r_teams = session.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams?limit=40", timeout=8)
    team_ids = [t["team"]["id"] for t in r_teams.json()["sports"][0]["leagues"][0]["teams"]]
    us_now = datetime.now(ZoneInfo("America/New_York"))
    espn_season = us_now.year + 1 if us_now.month >= 10 else us_now.year

    def fetch_one(t_id):
        try:
            res = session.get(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{t_id}/schedule?season={espn_season}", timeout=6)
            return res.json().get("events", []) if res.status_code == 200 else []
        except Exception:
            return []

    rows = []
    with ThreadPoolExecutor(max_workers=16) as ex:
        for events in ex.map(fetch_one, team_ids):
            for ev in events:
                comp = ev["competitions"][0]
                if comp["status"]["type"]["completed"]:
                    home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
                    away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
                    h_s, a_s = home.get("score", {}), away.get("score", {})
                    h_pts = float(h_s.get("value", 0) if isinstance(h_s, dict) else h_s or 0)
                    a_pts = float(a_s.get("value", 0) if isinstance(a_s, dict) else a_s or 0)
                    if h_pts > 0 and a_pts > 0:
                        rows.append({
                            "GAME_ID": ev["id"],
                            "GAME_DATE": pd.to_datetime(ev["date"], utc=True).tz_convert(None),
                            "HOME_TEAM": home["team"]["abbreviation"],
                            "AWAY_TEAM": away["team"]["abbreviation"],
                            "HOME_PTS": h_pts,
                            "AWAY_PTS": a_pts,
                        })

    stats = {}
    if rows:
        df_raw = pd.DataFrame(rows).drop_duplicates(subset=["GAME_ID"]).sort_values("GAME_DATE")
        for _, r in df_raw.iterrows():
            for t, pf, pa in [(r["HOME_TEAM"], r["HOME_PTS"], r["AWAY_PTS"]), (r["AWAY_TEAM"], r["AWAY_PTS"], r["HOME_PTS"])]:
                stats.setdefault(t, {"pf": [], "pa": [], "margin": []})
                stats[t]["pf"].append(pf)
                stats[t]["pa"].append(pa)
                stats[t]["margin"].append(pf - pa)
    return stats

def calibrate_prob(raw_prob, shrinkage=0.25, cap_max=0.76):
    adj = 0.50 + (float(raw_prob) - 0.50) * (1.0 - float(shrinkage))
    return float(np.clip(adj, 0.50, cap_max))

def calc_kelly(bankroll, prob, odds, kelly_fraction=0.25, max_stake_pct=0.05):
    b = float(odds) - 1.0
    if b <= 0:
        return 0.0
    raw_k = ((b * prob) - (1.0 - prob)) / b
    return round(float(min(bankroll * max(0.0, raw_k * kelly_fraction), bankroll * max_stake_pct)), 1)

def main():
    bankroll = 1000.0
    kelly_fraction = 0.25
    spread_odds = 1.80
    ou_odds = 1.75
    min_ev = 0.02
    total_std, spread_std = 14.0, 12.5

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    slate_raw, events = get_target_nba_slate(session)
    if not events:
        print("No upcoming games found.")
        return

    slate_date = f"{slate_raw[:4]}-{slate_raw[4:6]}-{slate_raw[6:]}"
    team_stats = build_team_stats(session)
    picks = []

    for ev in events:
        comp = ev["competitions"][0]
        home = next(c for c in comp["competitors"] if c["homeAway"] == "home")["team"]["abbreviation"]
        away = next(c for c in comp["competitors"] if c["homeAway"] == "away")["team"]["abbreviation"]

        odds_list = comp.get("odds", [])
        cur_spread, cur_total = 0.0, None
        if odds_list:
            o0 = odds_list[0]
            try:
                cur_spread = float(o0.get("spread")) if o0.get("spread") is not None else 0.0
            except ValueError:
                cur_spread = 0.0
            raw_ou = o0.get("overUnder")
            if isinstance(raw_ou, dict):
                raw_ou = raw_ou.get("total") or raw_ou.get("line")
            try:
                cur_total = float(raw_ou) if raw_ou is not None else None
            except ValueError:
                cur_total = None

        if cur_total is None:
            continue

        h_pf = float(np.mean(team_stats.get(home, {}).get("pf", [114.5])[-10:]))
        h_pa = float(np.mean(team_stats.get(home, {}).get("pa", [114.5])[-10:]))
        a_pf = float(np.mean(team_stats.get(away, {}).get("pf", [114.5])[-10:]))
        a_pa = float(np.mean(team_stats.get(away, {}).get("pa", [114.5])[-10:]))
        h_net = float(np.mean(team_stats.get(home, {}).get("margin", [0.0])[-10:]))
        a_net = float(np.mean(team_stats.get(away, {}).get("margin", [0.0])[-10:]))

        event_id = str(ev.get("id", ""))
        inj_summary, auto_adj = get_auto_espn_injuries(event_id, home, away, session) if event_id else ("", 0.0)

        proj_margin = round((h_net - a_net) + 2.0 + (0.25 * auto_adj), 1)
        ml_winner = home if proj_margin >= 0 else away
        ml_prob = round(calibrate_prob(norm.cdf(abs(proj_margin) / spread_std), shrinkage=0.20), 4)

        adj_total = round(0.5 * ((h_pf + a_pa) + (a_pf + h_pa)) + auto_adj, 1)

        cover_diff = proj_margin + cur_spread
        sp_team = home if cover_diff >= 0 else away
        sp_prob = round(calibrate_prob(norm.cdf(abs(cover_diff) / spread_std), shrinkage=0.25), 4)
        sp_line = cur_spread if sp_team == home else -cur_spread
        sp_ev = round((sp_prob * spread_odds) - 1.0, 4)
        sp_kelly = calc_kelly(bankroll, sp_prob, spread_odds, kelly_fraction)
        sp_val = bool(sp_ev >= min_ev and sp_kelly > 0.0)

        raw_p_over = float(norm.cdf((adj_total - cur_total) / total_std))
        ou_side = "OVER" if raw_p_over >= 0.5 else "UNDER"
        ou_prob = round(calibrate_prob(max(raw_p_over, 1.0 - raw_p_over), shrinkage=0.25), 4)
        ou_ev = round((ou_prob * ou_odds) - 1.0, 4)
        ou_kelly = calc_kelly(bankroll, ou_prob, ou_odds, kelly_fraction)
        ou_val = bool(ou_ev >= min_ev and ou_kelly > 0.0)

        composite_score = round((0.65 * max(sp_prob, ou_prob, ml_prob)) + (0.35 * max(sp_ev, ou_ev, -0.10)), 4)

        picks.append({
            "slate_date": slate_date,
            "generated_at": datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%Y-%m-%d %H:%M:%S"),
            "event_id": event_id,
            "matchup": f"{home} נגד {away}",
            "home_team": home,
            "away_team": away,
            "ml_winner": ml_winner,
            "ml_prob": ml_prob,
            "spread_pick": f"{sp_team} ({sp_line:+.1f})",
            "spread_prob": sp_prob,
            "spread_odds": spread_odds,
            "spread_ev": sp_ev,
            "spread_kelly": sp_kelly,
            "spread_is_value": sp_val,
            "total_line": cur_total,
            "projected_total": adj_total,
            "injury_adj": auto_adj,
            "ou_side": ou_side,
            "ou_pick": f"{'אובר' if ou_side == 'OVER' else 'אנדר'} ({cur_total:.1f})",
            "ou_prob": ou_prob,
            "ou_odds": ou_odds,
            "ou_ev": ou_ev,
            "ou_kelly": ou_kelly,
            "ou_is_value": ou_val,
            "composite_score": composite_score,
            "injuries": inj_summary,
        })

    if not picks:
        print("No games with published O/U lines yet.")
        return

    os.makedirs("data", exist_ok=True)
    df_new = pd.DataFrame(picks).sort_values("composite_score", ascending=False).reset_index(drop=True)
    top4 = df_new.head(4)

    csv_path = "data/nba_unified_history.csv"
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        existing = existing[existing["slate_date"].astype(str).apply(lambda s: bool(DATE_RE.match(s.strip())))]
        existing = existing[existing["slate_date"].astype(str) != slate_date]
        combined = pd.concat([existing, df_new], ignore_index=True)
    else:
        combined = df_new.copy()

    combined = combined.drop_duplicates(subset=["slate_date", "home_team", "away_team"], keep="last")
    combined.to_csv(csv_path, index=False, encoding="utf-8-sig")

    payload = {
        "meta": {
            "slate_date": slate_date,
            "updated_at": datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%Y-%m-%d %H:%M:%S"),
            "total_games": int(len(df_new)),
        },
        "top4": top4.to_dict(orient="records"),
        "games": df_new.to_dict(orient="records"),
    }
    with open("data/nba_latest_slate.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(df_new)} games for {slate_date}.")

if __name__ == "__main__":
    main()
