# Docker configuration for containerized deployment

FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY task2_dashboard/ ./task2_dashboard/
COPY task1_prompt_engineering/ ./task1_prompt_engineering/
COPY .env .env

# Expose port
EXPOSE 8501

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV STREAMLIT_SERVER_PORT=8501

# Create data directory
RUN mkdir -p /app/data

# Run Streamlit app
CMD ["streamlit", "run", "task2_dashboard/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
