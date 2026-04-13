# Dockerfile
# IIT Kottayam - ML DevOps Lab
# Roll No: batch2_2022BCS0101

# Use Python base image
FROM python:3.10-slim

# Build argument for roll number label
ARG ROLL_NO=batch2_2022BCS0101
LABEL maintainer="${ROLL_NO}"
LABEL roll_no="${ROLL_NO}"

# Set working directory
WORKDIR /app

# Copy application files
COPY requirements.txt .
COPY app.py .
COPY train.py .
COPY evaluate.py .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Train model at build time so it's baked into the image
RUN python3 train.py --rollno ${ROLL_NO}

# Generate and print metrics at build time
RUN python3 evaluate.py --rollno ${ROLL_NO}

# Expose FastAPI port
EXPOSE 8000

# Run FastAPI application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]