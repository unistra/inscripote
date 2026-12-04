# Use an official Python runtime as a parent image
FROM python:3.13-slim-bookworm

# Add curl for health checks
RUN apt-get update -y && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Set the working directory in the container
WORKDIR /app

# Install runtime dependencies from the lockfile (dev group excluded)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

# Copy the current directory contents into /app
COPY . .

# Allow OpenShift's arbitrary UID (group 0) to write Streamlit user files.
ENV HOME=/opt/chatbot-home
RUN install -d -o 0 -g 0 -m 0770 "$HOME"

# Expose the port that FastAPI runs on
EXPOSE 8000

# Define environment variables for the application
# These can be overridden at runtime with -e or --env-file
ENV CORS_ORIGINS=*
ENV CHATBOT_PROXY_URL=http://0.0.0.0:8000/api/chat
ENV CHATBOT_OPEN_BY_DEFAULT=false
ENV CHATBOT_MAX_CONVERSATION_LENGTH=50
ENV CHATBOT_WELCOME_MESSAGE="Bonjour, comment puis-je vous aider ?"


# Run the uvicorn server when the container launches
CMD [".venv/bin/uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
