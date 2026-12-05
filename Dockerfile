# tiny-gpt public demo: the dashboard + a pretrained model, explore-only (CPU).
#   docker build -t tiny-gpt .
#   docker run -p 8000:8000 tiny-gpt            # then open http://localhost:8000
#
# The container runs in demo mode: it never trains, resets or writes files, so
# visitors can't change the model or affect each other. To train, run the
# project directly with `python serve.py` (see README). 
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# PyTorch's CPU build is much smaller than the default CUDA one. Installing it
# in its own layer means code changes don't trigger a re-download.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY gpt/ gpt/
COPY web/ web/
COPY models/ models/
COPY serve.py generate.py ./

# Run as an unprivileged user with read-only access to the app.
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/state', timeout=4)"

# Hosting platforms set $PORT; set TINYGPT_REPO_URL to show a "Source on GitHub" link.
CMD python serve.py --demo --load models/stories.pt --host 0.0.0.0 --port "$PORT"
