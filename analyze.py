import csv
from collections import defaultdict

pred_file = "public_predictions.csv"
gt_file = "Werewolf_Prediction_Dataset/public/roles_with_gt.csv"

gt = {}
with open(gt_file) as f:
    for row in csv.DictReader(f):
        gt[row["id"]] = row["role"]

pred = {}
with open(pred_file) as f:
    for row in csv.DictReader(f):
        pred[row["id"]] = row["role"]

roles = ["Seer", "Medium", "Hunter", "Madman", "Werewolf", "Villager"]
matrix = {r1: {r2: 0 for r2 in roles} for r1 in roles}

for pid, role_gt in gt.items():
    if pid in pred:
        matrix[role_gt][pred[pid]] += 1

print("Rows: GT, Cols: Pred")
print(" " * 10 + "".join([f"{r:>10}" for r in roles]))
for r1 in roles:
    print(f"{r1:>10}" + "".join([f"{matrix[r1][r2]:>10}" for r2 in roles]))
