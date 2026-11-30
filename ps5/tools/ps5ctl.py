#!/usr/bin/env python3
"""XPS360: drive the console from the PC without anyone at it.

  python ps5ctl.py launch|close|restart     (as the XPS360 Remote buttons)
      launch/restart boot GTA IV directly when /data/xps360/boot.txt is absent
      (one-shot launch.txt "games/GTAIV", 5m); add --launcher to get the game
      launcher instead. With boot.txt, that game boots as always.
  python ps5ctl.py tid                       (prints TITLE_ID, for shell scripts)
  python ps5ctl.py upload <local eboot.bin>  (closes the app first, checks size)
  python ps5ctl.py wait <regex> [seconds]    (polls xps360.log until it matches
                                              or the app crashed/timeout)
  python ps5ctl.py log <local path>          (downloads xps360.log)
  python ps5ctl.py logs                      (lists the per-session game logs,
                                              /data/xps360/logs, 6i)
  python ps5ctl.py getlog <name|N> <local>   (downloads one: a name from
                                              "logs", or N = Nth newest, 1 = last)

Same mechanism as remote/remote.py: /data/xps360/remote.cmd over FTP, then
remote/remote.elf to the payload loader on port 9021.
"""
import ftplib
import io
import os
import re
import socket
import sys
import time

HOST = "192.168.1.100"  # your PS5 IP
FTP_PORT = 2121
ELF_PORT = 9021
# XPS360's PS5 title id: THE one place for tools and scripts. Python imports it
# (import ps5ctl; ps5ctl.TITLE_ID); shell scripts read it with
#   TID=$(sed -n 's/^TITLE_ID = "\([A-Z0-9]*\)".*/\1/p' tools/ps5ctl.py)
# or `python ps5ctl.py tid`. PPSA36001 until 2026-11-26.
TITLE_ID = "PPSA93442"
TID = TITLE_ID  # old name, kept for helpers that import it
APP_DIR = f"/data/homebrew/{TITLE_ID}"
HERE = os.path.dirname(os.path.abspath(__file__))
ELF = os.path.join(HERE, "..", "remote", "remote.elf")
KLOGCAT = os.path.join(HERE, "..", "remote", "klogcat.elf")


def ftp():
    f = ftplib.FTP()
    f.connect(HOST, FTP_PORT, timeout=15)
    f.login()
    return f


def ftp_put(path, data):
    f = ftp()
    try:
        f.storbinary(f"STOR {path}", io.BytesIO(data))
    finally:
        f.quit()


def ftp_get(path):
    f = ftp()
    buf = io.BytesIO()
    try:
        f.retrbinary(f"RETR {path}", buf.write)
    finally:
        f.quit()
    return buf.getvalue()


def ftp_size(path):
    f = ftp()
    try:
        f.voidcmd("TYPE I")
        return f.size(path)
    finally:
        f.quit()


def action(name):
    ftp_put("/data/xps360/remote.cmd", f"{name} {TID}\n".encode())
    try:
        f = ftp()
        try:
            f.delete("/data/xps360/remote.result")
        finally:
            f.quit()
    except ftplib.all_errors:
        pass
    with socket.create_connection((HOST, ELF_PORT), timeout=10) as s:
        s.sendall(open(ELF, "rb").read())
    for _ in range(30):
        time.sleep(0.3)
        try:
            r = ftp_get("/data/xps360/remote.result").decode(errors="replace")
            if "done" in r:
                return r.strip()
        except ftplib.all_errors:
            pass
    return "no answer"


def direct_boot(show_launcher):
    """5m: the app shows its game launcher when it has no boot.txt. Tools want
    a game: with no boot.txt, a one-shot /data/xps360/launch.txt names GTA IV
    (read and deleted by the app at start). --launcher: no launch.txt."""
    f = ftp()
    try:
        try:
            f.voidcmd("TYPE I")
            f.size("/data/xps360/boot.txt")
            has_boot = True
        except ftplib.all_errors:
            has_boot = False
        if show_launcher or has_boot:
            try:
                f.delete("/data/xps360/launch.txt")
            except ftplib.all_errors:
                pass
            return
        f.storbinary("STOR /data/xps360/launch.txt", io.BytesIO(b"games/GTAIV\n"))
    finally:
        f.quit()


def main():
    cmd = sys.argv[1]
    if cmd == "tid":
        print(TITLE_ID)
        return
    if cmd == "pad":
        # pad "A:200 _:500 START:200 LB+RB+UP:300 LYUP:1000 RT:2000"
        # bug clip: pad "BUG:800"
        bits = {"UP": 1, "DOWN": 2, "LEFT": 4, "RIGHT": 8, "START": 0x10, "BACK": 0x20,
                "L3": 0x40, "R3": 0x80, "LB": 0x100, "RB": 0x200, "A": 0x1000,
                "B": 0x2000, "X": 0x4000, "Y": 0x8000,
                # 6a: the bug button (two fingers on the touchpad), hold 600+
                "BUG": 0x0400}
        lines = []
        for tok in sys.argv[2].split():
            names, ms = tok.split(":")
            b = 0
            st = [0, 0, 0, 0, 0, 0]
            for n in names.split("+"):
                if n == "_":
                    continue
                if n in bits:
                    b |= bits[n]
                elif n == "LT":
                    st[4] = 255
                elif n == "RT":
                    st[5] = 255
                elif n[:2] in ("LX", "LY", "RX", "RY"):
                    i = ("LX", "LY", "RX", "RY").index(n[:2])
                    st[i] = 32767 if n[2:] in ("UP", "RIGHT", "+") else -32767
                else:
                    raise SystemExit("unknown pad name " + n)
            lines.append(f"{b:x} {st[0]} {st[1]} {st[2]} {st[3]} {st[4]} {st[5]} {int(ms)}")
        # Written under another name, then renamed: the app polls the file
        # every 100 ms and must never see it half written.
        ftp_put("/data/xps360/pad.tmp", ("\n".join(lines) + "\n").encode())
        f = ftp()
        try:
            try:
                f.delete("/data/xps360/pad.cmd")
            except ftplib.all_errors:
                pass
            f.rename("/data/xps360/pad.tmp", "/data/xps360/pad.cmd")
        finally:
            f.quit()
        print("pad:", len(lines), "steps")
    elif cmd == "live":
        ftp_put("/data/xps360/live.on", b"1")
        time.sleep(float(sys.argv[3]) if len(sys.argv) > 3 else 2.2)
        open(sys.argv[2], "wb").write(ftp_get("/data/xps360/live.png"))
        print("saved", sys.argv[2])
    elif cmd == "klog":
        with socket.create_connection((HOST, ELF_PORT), timeout=10) as s:
            s.sendall(open(KLOGCAT, "rb").read())
        print("klogcat started")
    elif cmd in ("launch", "close", "restart"):
        if cmd != "close":
            direct_boot("--launcher" in sys.argv)
        print(action(cmd))
    elif cmd == "upload":
        local = sys.argv[2]
        print("close:", action("close"))
        time.sleep(1.5)
        data = open(local, "rb").read()
        ftp_put(f"{APP_DIR}/eboot.bin", data)
        remote_size = ftp_size(f"{APP_DIR}/eboot.bin")
        print(f"uploaded {len(data)} bytes, console has {remote_size}",
              "OK" if remote_size == len(data) else "SIZE MISMATCH")
    elif cmd == "wait":
        pattern = re.compile(sys.argv[2])
        limit = float(sys.argv[3]) if len(sys.argv) > 3 else 180
        start = time.time()
        while time.time() - start < limit:
            time.sleep(3)
            try:
                text = ftp_get("/data/xps360/xps360.log").decode(errors="replace")
            except ftplib.all_errors:
                continue
            if pattern.search(text):
                print("MATCHED after", int(time.time() - start), "s")
                return
            if "X> CRASH" in text:
                print("CRASHED after", int(time.time() - start), "s")
                return
        print("TIMEOUT")
    elif cmd == "log":
        open(sys.argv[2], "wb").write(ftp_get("/data/xps360/xps360.log"))
        print("saved", sys.argv[2])
    elif cmd in ("logs", "getlog"):
        # XPS360 6i: per-session logs <game>-<YYYYMMDD-HHMMSS>.log, newest last.
        f = ftp()
        try:
            names = [n.rsplit("/", 1)[-1] for n in f.nlst("/data/xps360/logs")]
        except ftplib.error_perm:
            names = []
        finally:
            f.quit()
        names = [n for n in names if n.endswith(".log") and not n.startswith(".")]
        names.sort(key=lambda n: n[-19:-4])  # by the stamp
        if cmd == "logs":
            for n in names:
                print(n)
            return
        want = sys.argv[2]
        if want.isdigit():
            want = names[-int(want)]
        open(sys.argv[3], "wb").write(ftp_get("/data/xps360/logs/" + want))
        print("saved", want, "->", sys.argv[3])


if __name__ == "__main__":
    main()
