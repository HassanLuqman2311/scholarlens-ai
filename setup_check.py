"""
ScholarLens AI - Environment & GPU Diagnostic Pre-flight Script (Final-Year Edition)
Run this script on any PC to check if your hardware, CUDA, and dependencies are ready.
"""

import sys
import os

def check_environment():
    print("=" * 70)
    print("🔬 SCHOLARLENS AI - FINAL-YEAR CAPSTONE HARDWARE & DIAGNOSTICS")
    print("=" * 70)

    # 1. Python Check
    py_ver = sys.version_info
    print(f"\n[1] Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")
    if py_ver.major < 3 or (py_ver.major == 3 and py_ver.minor < 10):
        print("    ⚠️ WARNING: Python 3.10 or higher is strongly recommended.")
    else:
        print("    ✅ Python version is fully compatible.")

    # 2. PyTorch & GPU Check
    print("\n[2] Deep Learning Acceleration & Hardware Check:")
    try:
        import torch
        print(f"    - PyTorch Version: {torch.__version__}")
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            cuda_ver = torch.version.cuda
            print(f"    🚀 GPU DETECTED: {gpu_name} ({gpu_count} device)")
            print(f"    🚀 VRAM Available: {vram_gb} GB")
            print(f"    🚀 CUDA Runtime Version: {cuda_ver}")
            print("    ✅ System will execute with full GPU hardware acceleration!")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("    🍎 Apple Silicon GPU (Metal Performance Shaders) detected.")
            print("    ✅ System will execute with Apple Silicon GPU acceleration.")
        else:
            print("    💻 PyTorch cannot see an NVIDIA GPU. Running in multi-core CPU mode.")
            if torch.version.cuda is None:
                print(f"    💡 This is the CPU-only PyTorch build ({torch.__version__}). On a GPU machine run:")
                print("       pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128")
            else:
                print(f"    💡 PyTorch has CUDA {torch.version.cuda} but no usable GPU: update the NVIDIA driver.")
    except ImportError:
        print("    ❌ PyTorch is not installed yet. Run: pip install -r requirements.txt")

    # 3. Core Dependencies Check
    print("\n[3] Final-Year Capstone Libraries Check:")
    required_libs = [
        ("streamlit", "Streamlit UI"),
        ("chromadb", "ChromaDB Vector Store"),
        ("sentence_transformers", "Dense Embeddings"),
        ("rank_bm25", "BM25 Sparse Search"),
        ("pdfplumber", "PDF Parser"),
        ("docx", "Word DOCX Parser (python-docx)"),
        ("transformers", "HuggingFace Local Inference"),
        ("accelerate", "Model Quantization & Offloading"),
        ("matplotlib", "IEEE Publication Charts"),
        ("PIL", "Pillow Image Processing"),
        ("sklearn", "RAGAS & Scikit-Learn Metrics")
    ]

    all_installed = True
    for mod_name, desc in required_libs:
        try:
            __import__(mod_name)
            print(f"    ✅ {desc:<30} : Installed")
        except ImportError:
            print(f"    ❌ {desc:<30} : Missing (pip install {mod_name})")
            all_installed = False

    print("\n" + "=" * 70)
    if all_installed:
        print("🎉 ALL SYSTEMS READY FOR FINAL-YEAR CAPSTONE DEMO!")
        print("   Launch app: streamlit run app.py")
        print("   Generate thesis charts: python generate_charts.py")
    else:
        print("⚠️ Some dependencies are missing. Run:")
        print("   pip install -r requirements.txt")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    check_environment()
