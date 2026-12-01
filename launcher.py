"""Lanceur « application » : démarre (si besoin) l'agent et le tableau de bord en arrière-plan, sans fenêtre,
puis ouvre le tableau de bord dans une fenêtre d'application (Chrome/Edge --app, comme une PWA).

  pythonw launcher.py               -> lance tout + ouvre la fenêtre
  pythonw launcher.py --background  -> lance tout sans ouvrir de fenêtre (démarrage de Windows)
Journal : cache/launcher.log
"""
import ctypes
import datetime as dt
import pathlib
import socket
import subprocess
import sys
import time
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parent
PYW = ROOT / ".venv" / "Scripts" / "pythonw.exe"
LOG = ROOT / "cache" / "launcher.log"
PID = ROOT / "cache" / "agent.pid"
URL = "http://localhost:8501"
NO_WINDOW = 0x08000000 | 0x00000008     # CREATE_NO_WINDOW | DETACHED_PROCESS
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


def log(msg):
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def pid_alive(pid: int) -> bool:
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259                                     # STILL_ACTIVE


def agent_running() -> bool:
    try:
        return pid_alive(int(PID.read_text().strip()))
    except Exception:
        return False


def port_open(port=8501) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


TAILSCALE = pathlib.Path(r"C:\Program Files\Tailscale\tailscale.exe")


def tailscale_serve():
    """Si Tailscale est connecté : publie le tableau de bord (localhost:8501) sur le réseau privé Tailscale,
    en https -> accessible depuis le téléphone partout (4G compris), invisible pour le reste d'Internet."""
    if not TAILSCALE.exists():
        return
    try:
        st = subprocess.run([str(TAILSCALE), "status"], capture_output=True, text=True, timeout=10,
                            creationflags=0x08000000)
        if "Logged out" in st.stdout + st.stderr or st.returncode != 0:
            log("Tailscale non connecté : accès téléphone indisponible")
            return
        r = subprocess.run([str(TAILSCALE), "serve", "--bg", "8501"], capture_output=True, text=True, timeout=20,
                           creationflags=0x08000000)
        log("tailscale serve : " + (r.stdout + r.stderr).strip().replace("\n", " | ")[:400])
    except Exception as e:
        log(f"tailscale serve KO {e!r}")


def main():
    background = "--background" in sys.argv
    if agent_running():
        log("agent déjà actif")
    else:
        subprocess.Popen([str(PYW), str(ROOT / "agent.py")], cwd=ROOT, creationflags=NO_WINDOW)
        log("agent lancé")
    if port_open():
        log("tableau de bord déjà actif")
    else:
        # 127.0.0.1 : invisible depuis le Wi-Fi (école, etc.). Le téléphone passe par Tailscale (réseau privé).
        subprocess.Popen([str(PYW), "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true",
                          "--server.address", "127.0.0.1", "--server.port", "8501",
                          "--browser.gatherUsageStats", "false"],
                         cwd=ROOT, creationflags=NO_WINDOW)
        log("tableau de bord lancé")
        for _ in range(60):
            if port_open():
                break
            time.sleep(0.5)
    tailscale_serve()
    if background:
        return
    for b in BROWSERS:
        if pathlib.Path(b).exists():
            subprocess.Popen([b, f"--app={URL}", "--window-size=1500,950"], creationflags=NO_WINDOW)
            log(f"fenêtre ouverte avec {pathlib.Path(b).name}")
            return
    webbrowser.open(URL)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"ERREUR {e!r}")
