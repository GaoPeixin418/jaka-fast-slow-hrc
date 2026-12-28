@echo off
chcp 65001 >nul
set "CACHE=D:\jaka_vla_paper\runtime_cache_gui"
if not exist "%CACHE%\data" mkdir "%CACHE%\data"
if not exist "%CACHE%\cache" mkdir "%CACHE%\cache"
if not exist "%CACHE%\logs" mkdir "%CACHE%\logs"
if not exist "%CACHE%\localappdata" mkdir "%CACHE%\localappdata"

set "OMNI_USER_DATA_DIR=%CACHE%\data"
set "OMNI_USER_CACHE_DIR=%CACHE%\cache"
set "OMNI_USER_LOGS_DIR=%CACHE%\logs"
set "LOCALAPPDATA=%CACHE%\localappdata"

echo ========================================================================
echo   正在启动 NVIDIA Isaac Sim 6.0.1 真实动力学人机协作交互 Demo
echo   首次加载 3D 光追窗口约需 20-40 秒，请耐心等待窗口弹出...
echo   伴随控手与 HUD 面板地址：http://127.0.0.1:8766
echo ========================================================================
start "" http://127.0.0.1:8766
call "D:\isaacsim\python.bat" "D:\jaka_vla_paper\scripts\11_isaac_interactive_pd_demo.py"
pause
