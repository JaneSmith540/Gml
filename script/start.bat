@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "GML_PROJECT="
if not "%~1"=="" set "GML_PROJECT=%~f1\."
pushd "%~dp0.." || goto error
set "PYTHONUTF8=1"
set "GML_PYTHON=%CD%\.venv\Scripts\python.exe"

if exist "package\frontend\dist\index.html" goto python
if not exist "package\frontend\package.json" (
    echo 找不到画布。请完整解压 GML 工作台。
    goto failed
)
where npm.cmd >nul 2>&1 || (
    echo 从源码构建画布需要 Node.js 24。请安装后重新双击 start.bat。
    goto failed
)

:python
if exist "%GML_PYTHON%" (
    "%GML_PYTHON%" -c "import sys; sys.exit(sys.version_info < (3, 11))" && goto dependencies
    echo 项目中的 .venv 无法运行 Python 3.11 或更高版本。请检查虚拟环境。
    goto failed
)
echo 正在创建 GML 虚拟环境……
for %%P in ("py -3.11" "py -3" "python") do (
    %%~P -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
    if not errorlevel 1 (
        %%~P -m venv .venv || goto failed
        goto dependencies
    )
)
echo 找不到可用的 Python。请安装 Python 3.11 后重新双击 start.bat。
goto failed

:dependencies
rem 仅在安装成功后记录依赖清单，安装中断后可以直接重试。
fc /b pyproject.toml .venv\gml-deps.toml >nul 2>&1 && goto canvas
echo 正在安装 GML 和 sklearn 依赖，请保持联网……
if not exist ".venv\Scripts\pip.exe" (
    "%GML_PYTHON%" -m ensurepip --default-pip || goto failed
)
"%GML_PYTHON%" -m pip install -e ".[sklearn]" || goto failed
copy /y pyproject.toml .venv\gml-deps.toml >nul || goto failed

:canvas
if exist "package\frontend\dist\index.html" goto start
echo 正在构建工作流画布……
call npm.cmd --prefix package/frontend ci --ignore-scripts --no-audit --no-fund || goto failed
call npm.cmd --prefix package/frontend run build -- --manifest || goto failed

:start
echo 正在启动 GML，请保留此窗口。
set "PORT=8769"
"%GML_PYTHON%" -c "import socket; socket.socket().bind(('127.0.0.1', %PORT%))" 2>nul || (
    echo 端口 8769 不可用，将使用其他端口。
    if not defined GML_PROJECT echo 要查看浏览器中的草稿，请回到原地址。
    set "PORT=0"
)
if defined GML_PROJECT (
    "%GML_PYTHON%" -m package.runtime --open --port %PORT% --project-dir "%GML_PROJECT%" || goto failed
) else (
    "%GML_PYTHON%" -m package.runtime --open --port %PORT% || goto failed
)
popd
exit /b 0

:failed
popd
:error
echo GML 启动失败。请检查上面的提示后重试。
pause
exit /b 1
