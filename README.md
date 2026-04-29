# Multi-Agent Werewolf Prediction

本說明文件整合了專案的環境建置、模型下載與預測執行步驟。
請確保您的終端機目前位於專案根目錄（例如：`/tmp2/b12902005/AI/hw2`），並依序執行以下指令。

## 1. 環境設定 (Environment Setup)

首先，建立一個 Python 虛擬環境並安裝所有必要的相依套件：

```bash
# 建立並啟動虛擬環境
python3 -m venv .venv
source .venv/bin/activate

# 升級基礎套件以避免安裝錯誤
python -m pip install --upgrade pip setuptools wheel

# 安裝專案所需套件
python -m pip install -r requirements.txt

echo "環境建置完成！"
```
*(注意：之後每次開啟新的終端機視窗要跑專案時，都必須先執行 `source .venv/bin/activate` 來啟動環境。)*

## 2. 下載模型與設定環境變數

本次預測使用 Qwen 2.5 7B 的量化模型。請執行以下指令將模型下載至專案目錄，並設定必要的環境變數供 Langchain 與 LlamaCPP 讀取：

```bash
# 如果模型尚未下載，則使用 wget 下載
pip install -U huggingface_hub

hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q5_k_m*.gguf" --local-dir .


# 設定執行所需的環境變數
export WEREWOLF_MODEL_PATH="$(pwd)/qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf"
export WEREWOLF_USE_LANGCHAIN="1"
export WEREWOLF_N_GPU_LAYERS="-1"
```
# 確保你在虛擬環境內 (.venv)
python -m pip uninstall -y llama-cpp-python
# 注意助教的 gpu 是什麼
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86;89" python -m pip install llama-cpp-python==0.2.90 --no-cache-dir

MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86;89" python -m pip install llama-cpp-python==0.2.90 --no-cache-dir

## 3. 執行預測 (Running Predictions)

在確認虛擬環境已啟動且環境變數已設定後，您可以根據需求執行 Public (驗證用) 或 Private (最終繳交用) 資料集的預測。

### 測試與評估：Public 資料集
執行 Public 預測並立刻利用真實解答進行成效評分（Macro-F1 與 Wolf AP）：

```bash
# 產生預測結果
CUDA_VISIBLE_DEVICES=2 python main.py --split public --output public_predictions.csv

# 評估預測分數
python eval_public.py --pred public_predictions.csv
```

### 產生最終上傳檔：Private 資料集
執行 Private 預測，這會產生 Kaggle 競賽最終需要上傳的預測檔案：

```bash
# 產生最終繳交結果
CUDA_VISIBLE_DEVICES=2 python main.py --split private --output private_predictions.csv

kaggle competitions submit -c ntu-ai-2026-hw-2 -f private_predictions.csv  -m "Public macro-F1      : 0.2314, Public average-prec. : 0.2438"

echo "Submission written to private_predictions.csv"
```