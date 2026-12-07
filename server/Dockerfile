# A100 inference API only. Model weights are cached on the /workspace mount.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn-runtime
WORKDIR /opt/hopeharvest
COPY backend/requirements*.txt ./backend/
RUN python -m pip install --no-cache-dir -r backend/requirements-gpu.txt
COPY backend/__init__.py backend/domain.py backend/scanner.py backend/server.py backend/overrides.py ./backend/
COPY backend/fixtures ./backend/fixtures
COPY scripts/start.sh ./scripts/start.sh
ENV HF_HOME=/workspace/.cache/huggingface PYTHON_BIN=python PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["bash", "scripts/start.sh"]
