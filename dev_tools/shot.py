"""Dev helper: start the app, screenshot given page paths. usage: shot.py out_dir width path1 path2 ..."""
import subprocess, sys, time, os, signal
from playwright.sync_api import sync_playwright
out, width, *paths = sys.argv[1], int(sys.argv[2]), *sys.argv[3:]
os.makedirs(out, exist_ok=True)
env = dict(os.environ, ECOCAST_ROOT=os.environ.get("ECOCAST_ROOT", ""))
proc = subprocess.Popen(["VENV_PATH_EDIT_ME/bin/streamlit","run","app.py","--server.port","8599","--server.headless","true"],
                        stdout=subprocess.DEVNULL, stderr=open(out+"/server.log","w"), env=env)
try:
    time.sleep(6)
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width":width,"height":900}, device_scale_factor=1)
        for path in paths:
            pg.goto(f"http://localhost:8599/{path}"); pg.wait_for_timeout(5000)
            try: pg.wait_for_selector("[data-testid=stSpinner]", state="detached", timeout=60000)
            except Exception: pass
            pg.wait_for_timeout(2500)
            name = path.strip("/") or "home"
            pg.screenshot(path=f"{out}/{name}_{width}.png", full_page=True)
            exc = pg.locator("[data-testid=stException]").count()
            print(path, "exceptions:", exc)
        b.close()
finally:
    proc.send_signal(signal.SIGTERM); time.sleep(1)
