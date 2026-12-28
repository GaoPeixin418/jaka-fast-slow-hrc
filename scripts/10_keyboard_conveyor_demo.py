"""Keyboard operator for the Phase 4 conveyor controller and URDF model."""
from __future__ import annotations

import argparse
import sys
import time
import tkinter as tk
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_hrc.paper_closed_loop_v2 import HUMAN_DROP_WP_GOAL, MovingConveyorHRCEnv, OperatorInput

ACTION = {
    "continue_robot_grasp": "继续抓取", "wait_for_target": "等待",
    "delegate_to_human": "建议委派", "carry_to_place": "搬运",
}
MOVEMENT = {
    "Left": (-1, 0, 0), "Right": (1, 0, 0), "Up": (0, 1, 0), "Down": (0, -1, 0),
    "q": (0, 0, 1), "e": (0, 0, -1),
}
INITIAL = np.array([.42,-1.53,.28])
LOWER = np.array([-.15,-1.57,.13])
UPPER = np.array([.76,-.73,.62])


class KeyboardDemo:
    def __init__(self, window, env):
        self.window = window
        self.env = env
        self.position = INITIAL.copy()
        self.keys = set()
        self.action = None
        self.closed = False
        self.reset = False
        self.group = "M6_ours_full"
        window.title("传送带人机协作 · 键盘仿真")
        window.configure(bg="#edf2f6")
        window.protocol("WM_DELETE_WINDOW", self.close)
        window.bind("<KeyPress>", self.press)
        window.bind("<KeyRelease>", lambda event: self.keys.discard(event.keysym))
        window.bind("<FocusOut>", lambda event: self.keys.clear())
        tk.Label(window, text="传送带人机协作", anchor="w", padx=18,
                 font=("Microsoft YaHei UI", 18, "bold"), bg="#edf2f6").pack(fill="x")
        tk.Label(window, text="方向键移动    Q / E 升降    空格接受邀约    G 就近抓取    C 拒绝或取消预留\n"
                 "R 重开    1 完整配置    2 仅快系统    3 仅等待    Esc 退出",
                 font=("Microsoft YaHei UI", 10), justify="left", anchor="w",
                 padx=18, bg="#edf2f6").pack(fill="x")
        self.canvas = tk.Canvas(window, width=970, height=390, highlightthickness=0, bg="white")
        self.canvas.pack(padx=15, pady=10)
        self.status = tk.StringVar(window)
        tk.Label(window, textvariable=self.status, font=("Microsoft YaHei UI", 10),
                 justify="left", anchor="w", padx=18, pady=8, bg="#edf2f6").pack(fill="x")

    def close(self):
        self.closed = True

    def press(self, event):
        key = event.keysym
        if key in self.keys:
            return
        self.keys.add(key)
        if key in ("space", "g", "c"):
            self.action = {"space":"accept", "g":"grasp", "c":"cancel"}[key]
        elif key == "Escape":
            self.close()
        elif key in ("r","1","2","3"):
            self.group = {"1":"M6_ours_full", "2":"M1_fast_only", "3":"M2_slow_wait_only"}.get(key,self.group)
            self.reset = True

    def read_input(self, t):
        self.window.update()
        if self.closed or self.reset:
            return None
        direction = sum((np.asarray(v) for k,v in MOVEMENT.items() if k in self.keys), np.zeros(3))
        speed = .25 / max(1.,float(np.linalg.norm(direction)))
        next_position = np.clip(self.position + self.env.dt * speed * direction, LOWER, UPPER)
        frame = OperatorInput(next_position, (next_position-self.position)/self.env.dt, self.action)
        self.position, self.action = next_position, None
        return frame

    @staticmethod
    def xy(p):
        return 50+540*(p[0]+.19), 333-315*(p[1]+1.59)

    @staticmethod
    def xz(p):
        return 592+340*(p[0]+.19), 332-390*p[2]

    def draw_panel(self,state,project,title,left):
        cv=self.canvas
        cv.create_text(left,22,text=title,anchor="w",fill="#17354d",font=("Microsoft YaHei UI",12,"bold"))
        belt_a = project((-.16,-.97,.15))
        belt_b = project((.77,-1.07,.12))
        cv.create_rectangle(*belt_a,*belt_b,fill="#e1eaf2",outline="#a5b6c7")
        x,y=project(HUMAN_DROP_WP_GOAL)
        cv.create_rectangle(x-18,y-13,x+18,y+13,fill="#d4eee8",outline="#138374",dash=(3,2))
        cv.create_text(x+24,y+14,text="归仓区",anchor="w",fill="#136553")
        coords=[project(p) for p in state["robot"]]
        cv.create_line(*[c for pair in coords for c in pair],fill="#325e8a",width=5)
        for x,y in coords:
            cv.create_oval(x-4,y-4,x+4,y+4,fill="#284256",outline="")
        x0,y0=project(state["operator"])
        x1,y1=project(state["workpoint"])
        cv.create_line(x0,y0,x1,y1,fill="#c48a28",width=12)
        cv.create_oval(x1-7,y1-7,x1+7,y1+7,outline="#695016",width=2,fill="#ffcd63")
        for tid,record in state["targets"].items():
            if not record["visible"]:
                continue
            x,y=project(record["position"])
            cv.create_oval(x-7,y-7,x+7,y+7,fill={"red":"#ca4a4a","blue":"#4282bc"}[tid],
                           outline="#303c4a",width=2 if tid in state["offers"] else 1)

    def show(self,state):
        self.canvas.delete("all")
        self.draw_panel(state,self.xy,"俯视  X–Y",24)
        self.draw_panel(state,self.xz,"侧视  X–Z",570)
        mode={"M6_ours_full":"完整配置","M1_fast_only":"仅快系统","M2_slow_wait_only":"仅等待"}[self.group]
        offer="、".join({"red":"红球", "blue":"蓝球"}[tid] for tid in state["offers"]) or "无"
        phases="  ".join(f"{tid} {rec['phase']}" for tid,rec in state["targets"].items())
        score="  ".join(f"{label} {v:.2f}" for label,v in zip(
            ("继续","搬运","等待","委派"), state["probabilities"]))
        self.status.set(
            f"{mode}  {state['t']:.1f} s      净空 {state['clearance']:.3f} m"
            f"      安全层 {state['safety']}   关节复核 {state['joint_check']}\n"
            f"慢层 {ACTION[state['suggestion']]}   授权 {ACTION[state['authorized']]}   "
            f"裁决 {state['gate_reason']}   待接受邀约 {offer}\n"
            f"{score}     {phases}"
        )
        self.window.update_idletasks()
        remaining=self.deadline+self.env.dt-time.perf_counter()
        if remaining>0:
            time.sleep(remaining)
        self.deadline=max(self.deadline+self.env.dt,time.perf_counter())

    def run(self):
        while not self.closed:
            self.reset=False
            self.position=INITIAL.copy()
            self.action=None
            self.deadline=time.perf_counter()
            result=self.env.run_episode("clear_moving",21000,group=self.group,
                                        operator_input=self.read_input,on_step=self.show)
            if not self.reset and not self.closed:
                self.status.set(self.status.get()+f"\n本局归仓 {result['team_completed']}/2。按 R 重开。")
                while not self.reset and not self.closed:
                    self.window.update()
                    time.sleep(.02)
        self.window.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true",help="Run a short keyboard-path check without opening a window.")
    args=parser.parse_args()
    env=MovingConveyorHRCEnv(ROOT/"configs/paper_base.yaml",ROOT/"models")
    if args.smoke:
        frames=[]
        velocity=np.array([0.,.25,0.])
        env.run_episode("clear_moving",21000,
            operator_input=lambda t: OperatorInput(INITIAL+t*velocity,velocity) if t<2 else None,
            on_step=frames.append)
        assert len(frames)==61 or len(frames)==60
        assert frames[-1]["operator"][1]>frames[0]["operator"][1]+.4
        assert all(np.isfinite(f["clearance"]) for f in frames)
        assert any(f["safety"]!="none" or f["joint_check"]!="none" for f in frames)
        print("Interactive control path OK", len(frames), "ticks",
              {f["authorized"] for f in frames}, {f["safety"] for f in frames})
        return
    KeyboardDemo(tk.Tk(),env).run()


if __name__=="__main__":
    main()

