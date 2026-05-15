import pickle
from pathlib import Path
from agent_1 import ParserAgent
from main_1 import load_roles_csv
from collections import defaultdict
import sys

dataset_dir = Path("Werewolf_Prediction_Dataset")

def dump_split(split):
    split_dir = dataset_dir / split
    input_rows = load_roles_csv(split_dir / "roles.csv")
    grouped = defaultdict(list)
    for row in input_rows:
        grouped[row["index"]].append(row)
        
    parser_agent = ParserAgent()
    
    all_features = {}
    for game_idx, rows in sorted(grouped.items()):
        print(f"Processing {split} game {game_idx}")
        txt_path = split_dir / f"{game_idx}.txt"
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
        alias_map = parser_agent.build_alias_map(feature_map)
        
        game_features = {}
        for row in rows:
            name = row["character"]
            canonical_name = parser_agent.canonicalize_character(name)
            resolved_name = (
                parser_agent.resolve_name(canonical_name, alias_map)
                or parser_agent.resolve_name(name, alias_map)
                or canonical_name
            )
            game_features[row["id"]] = {
                "features": feature_map[resolved_name],
                "resolved_name": resolved_name,
                "character": name
            }
        
        all_features[game_idx] = {
            "player_count": len(characters),
            "players": game_features
        }
        
    with open(f"{split}_features.pkl", "wb") as f:
        pickle.dump(all_features, f)

dump_split("public")
dump_split("private")
print("Done dumping features")
