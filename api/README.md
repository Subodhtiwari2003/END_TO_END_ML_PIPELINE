# API module

## Run

1. Install FastAPI and Uvicorn:
   ```bash
   pip install fastapi uvicorn
   ```

2. Start server:
   ```bash
   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
   ```

3. Open docs at:
   - http://localhost:8000/docs
   - http://localhost:8000/redoc

## API

- `GET /health` - status check
- `GET /predict?value=1.23` - example prediction endpoint
