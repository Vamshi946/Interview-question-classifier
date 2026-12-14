# 1. Use Python 3.10
FROM python:3.10-slim

# 2. Set working directory inside container
WORKDIR /app

# 3. Copy dependencies
COPY requirements.txt .

# 4. Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy project files
COPY . .

# 6. Train and save ML model
RUN python train.py

# 7. Document application port
EXPOSE 8000

# 8. Start FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]