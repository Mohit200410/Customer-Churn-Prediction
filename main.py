"""
main.py
Run entire project in one command:
    python main.py
"""
import os, sys, subprocess

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

def step(msg):
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")

def run(label, path):
    step(label)
    result = subprocess.run([sys.executable, path])
    if result.returncode != 0:
        print(f"\n❌ Failed at: {label}")
        sys.exit(1)
    print(f"✅ Done: {label}")

def launch():
    step("Launching Dashboard...")
    print("  Opening at → http://localhost:8501")
    print("  Press Ctrl+C to stop\n")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "app/dashboard.py",
        "--server.headless", "false"
    ])

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════╗
║     Customer Churn Prediction Dashboard          ║
║     Full Pipeline Runner                         ║
╚══════════════════════════════════════════════════╝
    """)

    model_exists = (
        os.path.exists("models/churn_model.pkl") and
        os.path.exists("outputs/training_report.json")
    )

    if model_exists:
        print("⚡ Model already trained. Skipping training.")
        print("   Delete models/ folder to retrain.\n")
    else:
        run("Step 1 — Generating Dataset",  "src/generate_dataset.py")
        run("Step 2 — Training XGBoost",    "src/train_model.py")

    launch()