FROM python:3.11-slim

# Hugging Face Spaces runs containers as a non-root user with ID 1000
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

ENV CYRAX_MODEL=Qwen/Qwen2.5-0.5B-Instruct

WORKDIR /home/user/app

# Copy requirements first so Docker can cache the slow install step
COPY --chown=user requirements.txt .

# CPU-only PyTorch first (small), then everything else
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Application code and Streamlit settings
COPY --chown=user src ./src
COPY --chown=user .streamlit ./.streamlit

EXPOSE 7860

CMD ["streamlit", "run", "src/app.py", "--server.port=7860", "--server.address=0.0.0.0"]