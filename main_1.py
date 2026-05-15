#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

from agent_1 import LocalLangChainLLM, ParserAgent, ReasonerAgent, SolverAgent

import subprocess
import os

def check_vram_usage(threshold_gb: float = 12.0):
    """
    透過 PID 精準檢查「當前這支 Python 程式」吃了多少 VRAM。
    無視同一張顯卡上其他同學的佔用。
    """
    try:
        # 取得當前這支 Python 程式的 PID (Process ID)
        my_pid = str(os.getpid())
        
        # 請 nvidia-smi 只列出「正在運行的程式」的 PID 與記憶體使用量
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        
        my_vram_mb = 0.0
        # 逐行比對，只加總屬於自己 PID 的記憶體
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 2 and parts[0] == my_pid:
                my_vram_mb += float(parts[1])
        
        my_vram_gb = my_vram_mb / 1024.0
        
        # 只有在有抓到數據時才印出
        if my_vram_gb > 0:
            if my_vram_gb >= threshold_gb:
                print(f"🚨 [警告] 你的專屬程式 (PID {my_pid}) VRAM 已達 {my_vram_gb:.2f} GB！ (安全值: {threshold_gb} GB)")
            else:
                print(f"📊 [狀態] 你的專屬程式 VRAM 使用量: {my_vram_gb:.2f} GB")
                
    except Exception:
        # 發生錯誤時默默忽略，確保主程式不受影響
        pass
        
def load_roles_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    order = sorted(range(len(y_score)), key=lambda i: y_score[i], reverse=True)
    positives = sum(y_true)
    if positives == 0:
        return 0.0
    hit = 0
    ap = 0.0
    for rank, idx in enumerate(order, start=1):
        if y_true[idx]:
            hit += 1
            ap += hit / rank
    return ap / positives


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        if tp == 0 and fp == 0 and fn == 0:
            f1s.append(0.0)
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def evaluate(pred_rows: list[dict[str, str]], gt_rows: list[dict[str, str]]) -> dict[str, float]:
    pred_by_id = {row["id"]: row for row in pred_rows}
    y_true_role = []
    y_pred_role = []
    y_true_wolf = []
    y_pred_wolf = []
    for gt in gt_rows:
        pred = pred_by_id[gt["id"]]
        y_true_role.append(gt["role"])
        y_pred_role.append(pred["role"])
        y_true_wolf.append(int(float(gt["wolf_score"]) >= 0.5))
        y_pred_wolf.append(float(pred["wolf_score"]))
    return {
        "macro_f1": macro_f1(y_true_role, y_pred_role),
        "average_precision": average_precision(y_true_wolf, y_pred_wolf),
    }


def predict_game(
    rows: list[dict[str, str]],
    txt_path: Path,
    parser_agent: ParserAgent,
    reasoner_agent: ReasonerAgent,
    solver_agent: SolverAgent,
) -> list[dict[str, str]]:
    text = txt_path.read_text(encoding="utf-8")
    query_characters = [row["character"] for row in rows]
    canonical_query_characters = [
        parser_agent.canonicalize_character(name) for name in query_characters
    ]
    observed_characters = parser_agent.extract_characters(text)
    if len(query_characters) < 10 and len(observed_characters) > len(query_characters):
        characters = parser_agent.extract_characters(text, canonical_query_characters)
    else:
        characters = canonical_query_characters
    feature_map = parser_agent.run(characters, text)
    scores = reasoner_agent.run(feature_map, len(characters))
    assignment, wolf_scores = solver_agent.run(scores, len(characters))
    alias_map = parser_agent.build_alias_map(feature_map)

    output = []
    for row in rows:
        name = row["character"]
        canonical_name = parser_agent.canonicalize_character(name)
        resolved_name = (
            parser_agent.resolve_name(canonical_name, alias_map)
            or parser_agent.resolve_name(name, alias_map)
            or canonical_name
        )
        output.append(
            {
                "id": row["id"],
                "index": row["index"],
                "character": name,
                "role": assignment[resolved_name],
                "wolf_score": f"{wolf_scores[resolved_name]:.6f}",
            }
        )
    return output


def write_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "index", "character", "role", "wolf_score"])
        writer.writeheader()
        writer.writerows(rows)


def run_split(dataset_dir: Path, split: str, output_path: Path, evaluate_public: bool) -> None:
    split_dir = dataset_dir / split
    input_rows = load_roles_csv(split_dir / "roles.csv")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in input_rows:
        grouped[row["index"]].append(row)

    use_langchain = os.getenv("WEREWOLF_USE_LANGCHAIN", "0") == "1"
    llm = (
        LocalLangChainLLM(
            model_path=os.getenv("WEREWOLF_MODEL_PATH"),
            n_gpu_layers=int(os.getenv("WEREWOLF_N_GPU_LAYERS", "0")),
        )
        if use_langchain
        else None
    )

    parser_agent = ParserAgent(llm=llm, use_langchain=use_langchain)
    reasoner_agent = ReasonerAgent(llm=llm, use_langchain=use_langchain)
    solver_agent = SolverAgent()

    predictions: list[dict[str, str]] = []
    
    # 使用 tqdm 產生進度條
    pbar = tqdm(sorted(grouped.items()), desc=f"處理 {split} 資料集")
    for game_idx, rows in pbar:
        # 更新進度條後方的文字，顯示目前正在處理的局數
        pbar.set_postfix({"目前遊戲": f"第 {game_idx} 局"})

        # --- 每次跑新的一局前，檢查一次 VRAM ---
        check_vram_usage(threshold_gb=12.0)

        txt_path = split_dir / f"{game_idx}.txt"
        predictions.extend(
            predict_game(rows, txt_path, parser_agent, reasoner_agent, solver_agent)
        )

    write_csv(predictions, output_path)
    print(f"Wrote predictions to {output_path}")
    print(
        "Agents used: "
        f"{parser_agent.name}, {reasoner_agent.name}, {solver_agent.name}"
    )
    print(f"LangChain enabled: {bool(use_langchain and llm and llm.available)}")

    if evaluate_public:
        gt_path = split_dir / "roles_with_gt.csv"
        if gt_path.exists():
            metrics = evaluate(predictions, load_roles_csv(gt_path))
            print(f"Public macro-F1      : {metrics['macro_f1']:.4f}")
            print(f"Public average-prec. : {metrics['average_precision']:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-agent werewolf predictor")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./Werewolf_Prediction_Dataset"),
        help="Path to Werewolf_Prediction_Dataset",
    )
    parser.add_argument("--split", choices=["public", "private"], default="public")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or Path(f"{args.split}_predictions.csv")
    run_split(args.dataset_dir, args.split, output, evaluate_public=args.split == "public")


if __name__ == "__main__":
    main()
