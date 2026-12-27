"""End-to-end click-through of the real app in a browser (uses a throw-away ECOCAST_HOME)."""
import os, signal, subprocess, sys, time
from playwright.sync_api import sync_playwright
home = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
env = dict(os.environ, ECOCAST_HOME=home)
proc = subprocess.Popen(["VENV_PATH_EDIT_ME/bin/streamlit","run","app.py","--server.port","8598","--server.headless","true"],
                        stdout=subprocess.DEVNULL, stderr=open(out+"/e2e_server.log","w"), env=env)
def idle(pg, t=60000):
    pg.wait_for_timeout(1500)
    try: pg.wait_for_selector("[data-testid=stStatusWidget]", state="detached", timeout=t)
    except Exception: pass
    pg.wait_for_timeout(1000)
def exc(pg): return pg.locator("[data-testid=stException]").count()
try:
    time.sleep(7)
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width":1400,"height":1000})
        pg.goto("http://localhost:8598/"); idle(pg, 120000)   # land on home first (cold-start deep links show a harmless notice)
        # 1 upload CSV
        pg.goto("http://localhost:8598/datasets"); idle(pg, 90000)
        pg.get_by_role("tab", name="Upload CSV").click(); idle(pg)
        pg.locator("input[type=file]").last.set_input_files("/tmp/claude-0/upload_test.csv"); idle(pg)
        print("after upload: exceptions", exc(pg), "| mapping visible:", pg.get_by_text("Choose columns").count())
        pg.screenshot(path=out+"/e2e_upload_mapping.png", full_page=True)
        pg.get_by_role("button", name="Validate, clean and import").click(); idle(pg, 90000)
        print("import: exceptions", exc(pg), "| quality card:", pg.get_by_text("Last import").count())
        # 2 add building via UI
        pg.goto("http://localhost:8598/buildings"); idle(pg, 60000)
        pg.get_by_role("tab", name="Add building").click(); idle(pg)
        pg.get_by_label("Building name *").first.fill("E2E Lab"); 
        pg.get_by_role("button", name="Add building").click(); idle(pg)
        pg.wait_for_timeout(1500)
        print("add building: exceptions", exc(pg))
        pg.get_by_role("tab", name="Buildings & tracking").click(); idle(pg)
        print("E2E Lab listed:", pg.get_by_text("E2E Lab").count() > 0)
        # duplicate -> friendly error
        pg.get_by_role("tab", name="Add building").click(); idle(pg)
        pg.get_by_label("Building name *").first.fill("E2E Lab"); pg.get_by_role("button", name="Add building").click(); idle(pg)
        print("duplicate error shown:", pg.get_by_text("already exists").count() > 0)
        # 3 train from UI
        pg.goto("http://localhost:8598/forecast"); idle(pg, 60000)
        print("train CTA:", pg.get_by_role("button", name="Train models now").count())
        pg.get_by_role("button", name="Train models now").click(); idle(pg, 240000)
        pg.wait_for_selector("text=Predicted consumption", timeout=240000); idle(pg)
        print("forecast after training: exceptions", exc(pg))
        pg.screenshot(path=out+"/e2e_forecast_trained.png", full_page=True)
        pg.get_by_role("tab", name="Model comparison").click(); idle(pg)
        print("model comparison: exceptions", exc(pg)); pg.screenshot(path=out+"/e2e_models.png", full_page=True)
        # 4 financial what-if
        pg.goto("http://localhost:8598/financial"); idle(pg, 60000)
        print("financial: exceptions", exc(pg))
        # 5 reports
        pg.goto("http://localhost:8598/reports"); idle(pg, 60000)
        pg.get_by_role("button", name="Generate monthly report").click(); idle(pg, 120000)
        print("report ready:", pg.get_by_text("Report ready").count(), "exceptions", exc(pg))
        b.close()
finally:
    proc.send_signal(signal.SIGTERM); time.sleep(1)
