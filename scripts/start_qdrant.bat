@echo off
REM 启动 Qdrant server（DocMind 的 server 模式依赖它）
REM
REM 用法：双击本文件，或在终端里跑 scripts\start_qdrant.bat
REM
REM ⚠️ 前提：
REM   1. .env 里配了 QDRANT_URL 和 QDRANT_API_KEY
REM   2. data\qdrant_server\qdrant.exe 已放好（官方 Windows 二进制，免 Docker 免注册）
REM      下载：https://github.com/qdrant/qdrant/releases
REM      找 qdrant-x86_64-pc-windows-msvc.zip，解压出 qdrant.exe 放到 data\qdrant_server\
REM
REM ⚠️ key 的处理：
REM   本脚本从 .env 读出 QDRANT_API_KEY，用环境变量 QDRANT__SERVICE__API_KEY
REM   传给 server —— key【只存在于 .env】，不写进任何配置文件。
REM   （QDRANT__ 前缀 + 双下划线 = Qdrant 的环境变量覆盖规则，优先级高于 config 文件）

setlocal
cd /d "%~dp0.."

REM ── 从 .env 读 QDRANT_API_KEY（不打印）──
set "QDRANT_API_KEY="
for /f "usebackq tokens=1,* delims==" %%A in (`findstr /b /i "QDRANT_API_KEY=" ".env"`) do (
    set "QDRANT_API_KEY=%%B"
)
if not defined QDRANT_API_KEY (
    echo [错误] .env 里没有 QDRANT_API_KEY
    echo.
    echo Qdrant 开源版不签发 key —— 这是你自己设的共享口令，随便设一个：
    echo   QDRANT_API_KEY=你的口令
    echo 加到 .env 里再跑本脚本。
    pause
    exit /b 1
)

REM ── 已经在跑就别重复起（端口会冲突）──
tasklist /FI "IMAGENAME eq qdrant.exe" 2>nul | find /I "qdrant.exe" >nul
if not errorlevel 1 (
    echo Qdrant server 已经在跑了 —— 不重复启动。
    echo 面板：http://127.0.0.1:6333/dashboard
    pause
    exit /b 0
)

if not exist "data\qdrant_server\qdrant.exe" (
    echo [错误] 找不到 data\qdrant_server\qdrant.exe
    echo.
    echo 下载：https://github.com/qdrant/qdrant/releases
    echo 找 qdrant-x86_64-pc-windows-msvc.zip，解压后把 qdrant.exe 放到 data\qdrant_server\
    pause
    exit /b 1
)

REM ── server 端的 key：环境变量覆盖 config（config 里故意没写 key）──
set "QDRANT__SERVICE__API_KEY=%QDRANT_API_KEY%"
set "QDRANT__TELEMETRY_DISABLED=true"

echo 启动 Qdrant server ...
echo     数据目录：data\qdrant_server\storage
echo     面板    ：http://127.0.0.1:6333/dashboard
echo     按 Ctrl+C 停止
echo.
cd /d "data\qdrant_server"
qdrant.exe --config-path "..\..\scripts\qdrant_server_config.yaml"
endlocal
