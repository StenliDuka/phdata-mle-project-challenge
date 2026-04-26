# FastAPI Machine Learning Model Deployment

This project implements a RESTful API using FastAPI to deploy a machine learning model for predicting home prices based on various features. The model is trained on real estate data and can provide predictions based on user input.

## Improvements

### Performance
Model artifacts (`model.pkl`, `model_features.json`) and demographic data (`zipcode_demographics.csv`) are loaded once at application startup using FastAPI's lifespan context. Previously these were read from disk on every request, causing significant latency under load.

### Missing Data Handling
The API now accepts requests with missing values for any field except `zipcode`. Missing values are filled using a **KNN imputer** (`n_neighbors=5, weights="distance"`) fitted on the King County training data at startup. This approach was selected based on experiments in `notebooks/imputation_experiment.ipynb`, which showed KNN outperforms mean/median imputation on the features most correlated with house price (sqft_living, grade, bathrooms, sqft_above, etc.).

The notebook fits the imputer across all numeric columns in the dataset. In the API we fit only on the 7 house feature columns the endpoint accepts (`bedrooms`, `bathrooms`, `sqft_living`, `sqft_lot`, `floors`, `sqft_above`, `sqft_basement`). The remaining columns in the model (demographics) are always fully populated via the zipcode lookup, so there is nothing to impute for them.

### Code Quality
- **Input validation**: zipcode must be a 5-digit string; numeric fields must be non-negative
- **Error handling**: unknown zipcodes return a `404` with a descriptive message instead of a `500`
- **Logging**: startup events, imputation usage, predictions, and warnings are logged
- **Dockerfile**: removed `--reload` flag (development-only, not appropriate for production)

## Project Structure

```
mle-project-challenge-2026
├── src
│   ├── main.py                # FastAPI app + startup lifespan (loads model, imputer, demographics)
│   ├── api
│   │   └── endpoints.py       # /health and /predict endpoints
│   ├── model
│   │   ├── model.pkl          # Serialized machine learning model
│   │   └── model_features.json # Features required for predictions
│   ├── data
│   │   ├── kc_house_data.csv  # Training data (used to fit KNN imputer)
│   │   ├── zipcode_demographics.csv # Demographic data joined by zipcode
│   │   └── future_unseen_examples.csv # Examples for testing the API
│   └── utils
│       └── loader.py          # Utility functions for loading the model
├── notebooks
│   └── imputation_experiment.ipynb # DS research comparing imputation methods
├── requirements.txt            # Project dependencies
├── Dockerfile                  # Docker instructions for deployment
├── README.md                   # Project documentation
└── test
    ├── unit/                  # Unit tests using FastAPI TestClient
    └── integration/           # Integration tests against a running container
```

## Setup Instructions

### Prerequisites

- Docker installed on your system
- Git (for cloning the repository)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd mle-project-challenge-2026
```

### Local Development (without Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd src && uvicorn main:app --host 0.0.0.0 --port 8000
```

### Step 2: Generate Model Artifacts (First Time Only)

Before running the API, you need to generate the model files. This only needs to be done once, or when you want to retrain the model.

**Build the model creation Docker image:**
```bash
docker build -f src/model/Dockerfile -t create-model .
```

**Run the container to generate model artifacts:**
```bash
docker run --rm -v "$(pwd)/src/model:/app/model" create-model
```

This will create `model.pkl` and `model_features.json` in the `src/model/` directory.

### Step 3: Build and Run the API

**Build the API Docker image:**
```bash
docker build -t mle-project-challenge-2026 .
```

**Run the API container:**
```bash
docker run -d -p 8000:8000 --name housing-api mle-project-challenge-2026
```

### Step 4: Access the API

Open your browser and go to `http://127.0.0.1:8000/docs` to view the interactive API documentation.

### Managing the Container

**Stop the container:**
```bash
docker stop housing-api
```

**Start the container again:**
```bash
docker start housing-api
```

**Remove the container:**
```bash
docker rm housing-api
```

**View container logs:**
```bash
docker logs housing-api
```

## Usage

Send a POST request to `/predict` with home features. All fields except `zipcode` are optional — missing values are imputed using KNN.

**Full request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "bathrooms": 2.5,
    "sqft_living": 2000,
    "sqft_lot": 5000,
    "floors": 2,
    "sqft_above": 1500,
    "sqft_basement": 500,
    "zipcode": "98125"
  }'
```

**Request with missing fields (KNN imputation applied):**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bedrooms": 3,
    "zipcode": "98125"
  }'
```

**Response:**
```json
{"predicted_price": 518190.0}
```

**Validation rules:**
- `zipcode` is required and must be a 5-digit string
- All other fields are optional; `null` or omitted fields are imputed
- Numeric fields must be non-negative when provided
- Unknown zipcodes return a `404`

## Testing

This project uses Docker-based testing to ensure environment consistency between testing and production. All tests run inside Docker containers, eliminating "works on my machine" issues.

### Quick Start

Run unit tests (fast, recommended for development):
```bash
make test-unit
```

Run integration tests (full environment):
```bash
make test-integration
```

Run all tests:
```bash
make test-all
```

### Test Types

**Unit Tests** (`test/unit/`)
- Use FastAPI TestClient for in-process testing
- No external dependencies or containers required
- Fast execution (typically under 30 seconds)
- Ideal for rapid development iteration

**Integration Tests** (`test/integration/`)
- Test against a real running API container
- Verify end-to-end functionality via HTTP requests
- Ensure Docker networking and orchestration work correctly
- More comprehensive but slower execution

### Running Tests

#### Unit Tests Only

```bash
make test-unit
```

This command:
- Builds the test Docker image
- Runs only tests in `test/unit/` directory
- Generates coverage reports
- Completes quickly without starting the full API container

#### Integration Tests Only

```bash
make test-integration
```

This command:
- Builds both API and test containers using Docker Compose
- Starts the API container and waits for health check
- Runs tests in `test/integration/` directory
- Automatically stops and removes containers when complete

#### All Tests

```bash
make test-all
```

Runs both integration and unit tests for comprehensive validation.

### Viewing Coverage Reports

After running tests, coverage reports are generated in the `test-results/` directory:

**HTML Coverage Report:**
```bash
open test-results/coverage/index.html
```

**Terminal Coverage Summary:**
Coverage is automatically displayed in the terminal after test execution.

### Running Specific Tests

Run a specific test file:
```bash
docker run --rm ml-api-test pytest test/unit/test_api_unit.py -v
```

Run a specific test function:
```bash
docker run --rm ml-api-test pytest test/unit/test_api_unit.py::test_predict_endpoint -v
```

Run tests matching a pattern:
```bash
docker run --rm ml-api-test pytest -k "predict" -v
```

### Troubleshooting

**Issue: "Cannot connect to the Docker daemon"**

Solution: Ensure Docker is running on your system.
```bash
docker ps  # Should list running containers without error
```

**Issue: Integration tests fail with connection errors**

Solution: Check if the API container is healthy.
```bash
docker-compose -f docker-compose.test.yml up
# In another terminal:
docker-compose -f docker-compose.test.yml ps
docker-compose -f docker-compose.test.yml logs api
```

**Issue: Tests pass locally but fail in Docker**

Solution: This usually indicates environment differences. Check:
- Model artifacts exist in `model/` directory
- Data files exist in `data/` directory
- All dependencies are listed in `requirements.txt`

**Issue: "Port 8000 already in use"**

Solution: Stop any running containers or services using port 8000.
```bash
docker-compose -f docker-compose.test.yml down
docker stop housing-api  # If the main API is running
```

**Issue: Test results not appearing in `test-results/` directory**

Solution: Ensure the directory exists and has proper permissions.
```bash
mkdir -p test-results
chmod 755 test-results
```

**Issue: Tests are very slow**

Solution: Run unit tests only for faster feedback during development.
```bash
make test-unit  # Much faster than integration tests
```

**Issue: "Image not found" errors**

Solution: Build the test image explicitly.
```bash
make test-build
```

### Cleaning Up

Remove test containers and artifacts:
```bash
make clean
```

This removes:
- All Docker containers created by docker-compose.test.yml
- All test result files and coverage reports

### Development Workflow

For rapid development iteration:

1. Make code changes in `src/` or test changes in `test/`
2. Run unit tests: `make test-unit`
3. Fix any issues and repeat
4. Before committing, run full suite: `make test-all`

The Docker setup mounts source code as volumes, so you don't need to rebuild containers for every change during integration testing.

## Feedback

We welcome any feedback regarding the project or the interview process. Your insights are valuable to us as we strive to improve the experience for future candidates.