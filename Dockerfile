FROM python:3.13-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY my_submission/requirements.txt .
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

COPY my_submission /app/my_submission
COPY check_submission.py /app/check_submission.py

EXPOSE 8510

CMD ["streamlit", "run", "my_submission/app.py", "--server.address=0.0.0.0", "--server.port=8510"]