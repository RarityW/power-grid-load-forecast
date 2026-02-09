@echo off
chcp 65001 >nul
echo ================================================
echo   配电网负荷预测与优化调度软件 - 启动中...
echo ================================================
echo.
echo 正在启动服务，请稍候...
echo 启动后请在浏览器打开: http://localhost:8501
echo.
python -m streamlit run app.py --server.headless true
pause
