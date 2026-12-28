@echo off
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
echo [INFO] Launching REAL Isaac Sim 3D GUI with Residual PPO v2 + TargetLedger + Safety Shield...
call "D:\isaacsim\python.bat" -u "D:\jaka_vla_paper\scripts\02b_real_isaac_closed_loop.py" --mode gui
pause
