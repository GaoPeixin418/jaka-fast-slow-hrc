@echo off
chcp 65001 >nul
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "CACHE=D:\jaka_vla_paper\runtime_cache"
for %%D in (LocalAppData RoamingAppData Temp OptixCache CudaCache NvShaderCache) do mkdir "%CACHE%\%%D" >nul 2>nul
set "LOCALAPPDATA=%CACHE%\LocalAppData"
set "APPDATA=%CACHE%\RoamingAppData"
set "TEMP=%CACHE%\Temp"
set "TMP=%CACHE%\Temp"
set "OPTIX_CACHE_PATH=%CACHE%\OptixCache"
set "CUDA_CACHE_PATH=%CACHE%\CudaCache"
set "NV_SHADER_DISK_CACHE_PATH=%CACHE%\NvShaderCache"
echo [INFO] 启动真实 Isaac Sim 3D 实时演示：运动传送带 + 共享放置区 + 人机协作抓放 + 控制台慢系统思考流...
call "D:\isaacsim\python.bat" -u "D:\jaka_vla_paper\scripts\04b_isaac_render_240_and_demo.py" --mode gui
pause
