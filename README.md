# LLM Summarization Service

## Overview

The LLM Summarization Service is a FastAPI-based microservice designed to generate text summaries from input text using a configurable large language model (LLM) provider. The service includes a fallback mechanism to ensure high availability and reliability.

## Features

- **Summarization Endpoint**: A POST endpoint (`/v1/summarize`) for generating summaries from input text.
- **Health Check Endpoint**: A GET endpoint (`/v1/healthz`) to check the operational status of the service.
- **Configurable LLM Provider**: Supports integration with various LLM providers.
- **Fallback Logic**: Implements extractive summarization using TextRank or TF-IDF in case of LLM provider failure.
- **Authentication**: Secured with API key authentication.
- **Structured Logging**: Logs are output in a machine-readable JSON format.

## Project Structure

```
llm-summarization-service
├── app
│   ├── __init__.py
│   ├── main.py
│   ├── api
│   │   ├── __init__.py
│   │   └── v1
│   │       ├── __init__.py
│   │       ├── endpoints.py
│   │       └── schemas.py
│   ├── core
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── auth.py
│   │   └── logging.py
│   └── services
│       ├── __init__.py
│       ├── summarizer.py
│       ├── llm_client.py
│       └── fallback.py
├── tests
│   ├── __init__.py
│   ├── test_api.py
│   └── test_services.py
├── .github
│   └── workflows
│       └── ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup Instructions

1. **Clone the Repository**:
   ```
   git clone <repository-url>
   cd llm-summarization-service
   ```

2. **Create a Virtual Environment**:
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the root directory and set the required environment variables as specified in the `app/core/config.py`.

5. **Run the Application**:
   ```
   uvicorn app.main:app --reload
   ```

## Usage Examples

### Summarization

To generate a summary, send a POST request to `/v1/summarize` with the following JSON body:

```json
{
  "text": "Your input text here.",
  "lang": "en",
  "max_tokens": 100,
  "tone": "neutral"
}
```

### Health Check

To check the service status, send a GET request to `/v1/healthz`.

## Testing

Run the tests using:

```
pytest
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.