#!/usr/bin/env bash
# =========================================================
# ScholarLens AI - One-Click Launcher for Linux / macOS
# =========================================================

echo "========================================================="
echo "🔬 ScholarLens AI: Final-Year Capstone System"
echo "========================================================="

# 1. Check for Virtual Environment
if [ ! -d "venv" ]; then
    echo "[*] Creating Python Virtual Environment 'venv'..."
    python3 -m venv venv
fi

# 2. Activate Virtual Environment
source venv/bin/activate

# 3. Upgrade Pip & Install Dependencies
echo "[*] Checking & Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# 4. Pre-flight Check
python3 setup_check.py

echo ""
echo "Select Action:"
echo "1) Train Custom Embedding Neural Network (python train_model.py)"
echo "2) Launch Streamlit Web Dashboard (streamlit run app.py)"
echo "3) Run Academic Benchmark (python benchmark.py)"
echo "4) Generate Publication Figures (python generate_charts.py)"
echo ""
read -p "Enter choice [1-4, default=2]: " choice
choice=${choice:-2}

case $choice in
    1) python3 train_model.py ;;
    2) streamlit run app.py ;;
    3) python3 benchmark.py ;;
    4) python3 generate_charts.py ;;
    *) streamlit run app.py ;;
esac
