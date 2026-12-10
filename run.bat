@echo off
REM =========================================================
REM ScholarLens AI - One-Click Launcher for Windows
REM =========================================================

echo =========================================================
echo 🔬 ScholarLens AI: Final-Year Capstone System (Windows)
echo =========================================================

REM 1. Check for Virtual Environment
if not exist "venv" (
    echo [*] Creating Python Virtual Environment 'venv'...
    python -m venv venv
)

REM 2. Activate Virtual Environment
call venv\Scripts\activate

REM 3. Upgrade Pip & Install Dependencies
echo [*] Checking and Installing dependencies...
python -m pip install --upgrade pip

REM 3a. PyTorch: the PyPI build on Windows is CPU-only, so on NVIDIA machines install the
REM     CUDA 12.8 build first (cu128 also covers RTX 50-series / Blackwell GPUs).
REM     requirements.txt then sees torch as already satisfied and keeps this build.
where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo [*] No NVIDIA GPU detected - using the CPU build of PyTorch.
) else (
    python -c "import torch, sys; sys.exit(0 if torch.version.cuda else 1)" >nul 2>nul
    if errorlevel 1 (
        echo [*] NVIDIA GPU detected - installing the CUDA 12.8 build of PyTorch ^(about 3 GB^)...
        pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
    ) else (
        echo [*] NVIDIA GPU detected - CUDA build of PyTorch already installed.
    )
)

pip install -r requirements.txt

REM 4. Pre-flight Check
python setup_check.py

echo.
echo Select Action:
echo 1) Train Custom Embedding Neural Network (python train_model.py)
echo 2) Launch Streamlit Web Dashboard (streamlit run app.py)
echo 3) Run Academic Benchmark (python benchmark.py)
echo 4) Generate Publication Figures (python generate_charts.py)
echo.
set /p choice="Enter choice [1-4, default=2]: "
if "%choice%"=="" set choice=2

if "%choice%"=="1" (
    python train_model.py
) else if "%choice%"=="2" (
    streamlit run app.py
) else if "%choice%"=="3" (
    python benchmark.py
) else if "%choice%"=="4" (
    python generate_charts.py
) else (
    streamlit run app.py
)

pause
