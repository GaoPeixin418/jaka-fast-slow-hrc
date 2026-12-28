@echo off
chcp 65001 >nul
echo 正在启动人机协作实时键鼠交互 Demo（http://127.0.0.1:8765）...
start "" http://127.0.0.1:8765
python "D:\jaka_vla_paper\scripts\10_interactive_hrc_demo.py"
pause
