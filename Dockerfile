FROM python:3.10-slim

# Install system dependencies (needed for compiling certain packages if necessary)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# Copy and install Python requirements
COPY requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt

# Copy all project files
COPY . /code

# Expose port 7860 (Hugging Face Spaces requirement)
EXPOSE 7860

# Run Flask using gunicorn on port 7860
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app", "--timeout", "120"]
