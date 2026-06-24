import pickle
import math
import json
from collections import Counter
from main_1 import load_roles_csv, macro_f1, average_precision
from agent_1 import SolverAgent

with open("public_features.pkl", "rb") as f:
    all_features = pickle.load(f)

from pathlib import Path
gt_file = Path("Werewolf_Prediction_Dataset/public/roles_with_gt.csv")
gt_rows = load_roles_csv(gt_file)
gt_map = {row["id"]: row for row in gt_rows}

solver = SolverAgent()

baseline_w = {
    "s_cl": 13.698105711421931, "s_n_cl": -1.1055999791306474, "s_rep": 2.7051123864988558, "s_kw_s": 0.32, "s_kw_a": -2.6480340591411577e-05, "s_kw_v": 0.4322604539230309, "s_act": 0.08, "s_sb": -2.5, "s_sw": -0.06629412379411992,
    "m_cl": 5.066432316475943, "m_n_cl": -1.4236487882536277, "m_rep": 2.498830266638336, "m_rep_bw": 0.2, "m_kw_m": 0.65, "m_kw_v": 0.14, "m_kw_a": 0.08, "m_act": 0.28389497607067127, "m_sb": -2.997071972969422, "m_sw": 0.3,
    "h_cl": 5.4, "h_n_cl": -1.15, "h_kw_h": 0.6919151904876318, "h_kw_v": -0.2574492385860917, "h_act": 0.05834314362595268, "h_sb": -2.5, "h_sw": 0.2991781463093856,
    "ma_cl": 3.234348460453633, "ma_n_cl": -0.6527073892125237, "ma_conf": 1.15, "ma_men": 0.40863651320891653, "ma_kw_w": 0.08, "ma_act": 0.06, "ma_sb": -1.0, "ma_cl_s": 2.0, "ma_cl_m": 0.9970230853822846, "ma_cl_h": 0.5, "ma_sw": 0.3944932007903862,
    "w_kw_w": 0.5, "w_kw_a": 0.22, "w_kw_v": -0.015063617334155982, "w_conf": 0.7201603188957275, "w_cl_s": 0.65, "w_cl_m": 0.46403310641302636, "w_cl_h": 0.35, "w_cl_ma": 1.4111867057573684, "w_rep_b": 0.3, "w_n_cl_s": -0.55, "w_n_cl_m": -0.55, "w_act": 0.06, "w_sb": 3.962597402452083, "w_sw": -2.0, "w_acc": 2.3587793680159654, "w_vote": 0.6166796348110871,
    "v_n_cl_s": 0.35, "v_n_cl_m": 0.35, "v_act": 0.1, "v_cl_s": -0.35, "v_cl_m": -0.3, "v_cl_h": -0.25, "v_cl_ma": -0.2, "v_sb": -4.0, "v_sw": 1.5, "v_acc": -0.8,
    "wr_acc": 0.842283747275437, "wr_vote": 1.007673359812985, "wr_sb": 0.16198376239911563, "wr_sw": -3.139123488065334, "wr_exec": 9.010904167403417, "wr_att": -58.42889909392319, "wr_cl_sum": -0.37300959984786236, "wr_kw_w": -0.08476132498496348
}

def compute_scores(features_obj, player_count, w):
    features = features_obj["features"]
    msg = features.message_count
    chars = features.total_chars
    claims = features.claim_counts
    neg = features.negated_claim_counts
    kw = features.keyword_counts
    mentions = features.role_mentions

    active = math.log1p(msg) + 0.35 * math.log1p(chars / 40 if chars else 0)
    ambiguity = sum(1 for role in ("Seer", "Medium", "Hunter", "Madman") if claims[role] > 0)
    conflict = max(0, ambiguity - 1)

    seer_black = features.seer_black
    seer_white = features.seer_white

    seer = (
        w['s_cl'] * claims["Seer"]
        + w['s_n_cl'] * neg["Seer"]
        + w['s_rep'] * (features.reported_black_results + features.reported_white_results)
        + w['s_kw_s'] * kw["seer_terms"]
        + w['s_kw_a'] * kw["alignment_terms"]
        + w['s_kw_v'] * kw["vote_terms"]
        + w['s_act'] * active
        + w['s_sb'] * seer_black   
        + w['s_sw'] * seer_white
    )
    medium = (
        w['m_cl'] * claims["Medium"]
        + w['m_n_cl'] * neg["Medium"]
        + w['m_rep'] * features.medium_result_reports
        + w['m_rep_bw'] * (features.reported_black_results + features.reported_white_results)
        + w['m_kw_m'] * kw["medium_terms"]
        + w['m_kw_v'] * kw["vote_terms"]
        + w['m_kw_a'] * kw["alignment_terms"]
        + w['m_act'] * active
        + w['m_sb'] * seer_black
        + w['m_sw'] * seer_white
    )
    hunter = (
        w['h_cl'] * claims["Hunter"]
        + w['h_n_cl'] * neg["Hunter"]
        + w['h_kw_h'] * kw["hunter_terms"]
        + w['h_kw_v'] * kw["vote_terms"]
        + w['h_act'] * active
        + w['h_sb'] * seer_black
        + w['h_sw'] * seer_white
    )
    madman = (
        w['ma_cl'] * claims["Madman"]
        + w['ma_n_cl'] * neg["Madman"]
        + w['ma_conf'] * conflict
        + w['ma_men'] * mentions["Madman"]
        + w['ma_kw_w'] * kw["wolf_terms"]
        + w['ma_act'] * active
        + w['ma_sb'] * seer_black
        + w['ma_cl_s'] * claims["Seer"]
        + w['ma_cl_m'] * claims["Medium"]
        + w['ma_cl_h'] * claims["Hunter"]
        + w['ma_sw'] * seer_white
    )
    wolf = (
        w['w_kw_w'] * kw["wolf_terms"]
        + w['w_kw_a'] * kw["alignment_terms"]
        + w['w_kw_v'] * kw["vote_terms"]
        + w['w_conf'] * conflict
        + w['w_cl_s'] * claims["Seer"]
        + w['w_cl_m'] * claims["Medium"]
        + w['w_cl_h'] * claims["Hunter"]
        + w['w_cl_ma'] * claims["Madman"]
        + w['w_rep_b'] * features.reported_black_results
        + w['w_n_cl_s'] * neg["Seer"]
        + w['w_n_cl_m'] * neg["Medium"]
        + w['w_act'] * active
        + w['w_sb'] * seer_black        
        + w['w_sw'] * seer_white        
        + w['w_acc'] * features.accused_as_wolf
        + w['w_vote'] * features.voted_against
    )

    if features.attacked_by_wolf:
        wolf -= 500.0
        madman -= 500.0
        if claims["Seer"] > 0:
            seer += 4.0
        if claims["Medium"] > 0 or features.medium_result_reports > 0:
            medium += 3.5
        if claims["Hunter"] > 0:
            hunter += 2.0
        
    if features.executed_by_villagers:
        wolf += 3.0
        madman += 1.0
        
    if player_count < 11:
        hunter = -999.0
        madman = -999.0

    villager = (
        w['v_n_cl_s'] * neg["Seer"]
        + w['v_n_cl_m'] * neg["Medium"]
        + w['v_act'] * active
        + w['v_cl_s'] * claims["Seer"]
        + w['v_cl_m'] * claims["Medium"]
        + w['v_cl_h'] * claims["Hunter"]
        + w['v_cl_ma'] * claims["Madman"]
        + w['v_sb'] * seer_black        
        + w['v_sw'] * seer_white
        + w['v_acc'] * features.accused_as_wolf
    )

    wolf_rank = (
        w['wr_acc'] * features.accused_as_wolf
        + w['wr_vote'] * features.voted_against
        + w['wr_sb'] * features.seer_black
        + w['wr_sw'] * features.seer_white
        + w['wr_exec'] * int(features.executed_by_villagers)
        + w['wr_att'] * int(features.attacked_by_wolf)
        + w['wr_cl_sum'] * sum(claims[role] for role in ("Seer", "Medium", "Hunter", "Madman"))
        + w['wr_kw_w'] * kw["wolf_terms"]
    )

    return {
        "Seer": seer,
        "Medium": medium,
        "Hunter": hunter,
        "Madman": madman,
        "Werewolf": wolf,
        "Villager": villager,
        "_WolfRank": wolf_rank,
    }

def evaluate_weights(w):
    y_true_role = []
    y_pred_role = []
    y_true_wolf = []
    y_pred_wolf = []

    for game_idx, data in all_features.items():
        player_count = data["player_count"]
        game_scores = {}
        for pid, player_data in data["players"].items():
            scores = compute_scores(player_data, player_count, w)
            game_scores[player_data["resolved_name"]] = scores
        
        assignment, wolf_scores = solver.run(game_scores, player_count)
        
        for pid, player_data in data["players"].items():
            if pid in gt_map:
                y_true_role.append(gt_map[pid]["role"])
                y_pred_role.append(assignment[player_data["resolved_name"]])
                y_true_wolf.append(int(float(gt_map[pid]["wolf_score"]) >= 0.5))
                y_pred_wolf.append(float(wolf_scores[player_data["resolved_name"]]))

    mf1 = macro_f1(y_true_role, y_pred_role)
    ap = average_precision(y_true_wolf, y_pred_wolf)
    return mf1, ap

print(f"Baseline Score: {evaluate_weights(baseline_w)}")

import random
best_w = baseline_w.copy()
best_mf1, best_ap = evaluate_weights(best_w)

for i in range(100000):
    w = best_w.copy()
    
    # Change 1 to 3 weights at once
    for _ in range(random.randint(1, 3)):
        key = random.choice(list(w.keys()))
        w[key] += random.gauss(0, max(0.1, abs(w[key]) * 0.2))
    
    mf1, ap = evaluate_weights(w)
    score = mf1 * 0.7 + ap * 0.3
    best_score = best_mf1 * 0.7 + best_ap * 0.3
    
    if score > best_score:
        best_w = w
        best_mf1, best_ap = mf1, ap
        print(f"Update at step {i}: Macro F1: {best_mf1:.4f}, AP: {best_ap:.4f}")
        with open("best_w.json", "w") as f:
            json.dump(best_w, f, indent=4)
    elif i % 10 == 0:
        print(f"Step {i}: Best Macro F1: {best_mf1:.4f}, AP: {best_ap:.4f}")

print(f"Final Score: Macro F1: {best_mf1:.4f}, AP: {best_ap:.4f}")
print("Best weights:")
print(repr(best_w))
