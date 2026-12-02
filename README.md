# DeepSeek QA Service

A small FastAPI service with two routes. Ask a free-text question, or submit a CSV and ask for a numerical summary of one column. The model selects a column, Python computes the numbers, and the model receives the result to explain it. The JSON response includes the computed statistics alongside the prose.

## Run the tests

Use Python 3.11 and a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests use the real OpenAI Python client with an HTTPX mock transport. They need no network connection or API key after installation. The same tests can be collected with `python -m pytest` if pytest is installed.

## Run the service

Set `DEEPSEEK_API_KEY` in your shell or secret manager and `DEEPSEEK_MODEL` to a model available to your account that supports function calls, for example `deepseek-flash`. Run `python app.py` and visit `http://127.0.0.1:8000/docs` for the interactive forms. The server reads these variables at startup. Live model requests may incur provider charges.

```sh
curl http://127.0.0.1:8000/
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"question":"What is precision?"}'
curl -X POST http://127.0.0.1:8000/analyze -H "Content-Type: application/json" --data-binary @examples/price-summary.json
```

The sample has two numeric prices, 12 and 3, and one blank. Its `statistics` object contains `count: 2`, `missing: 1`, `minimum: 3`, `maximum: 12` and `mean: 7.5`. `/analyze` sends the question, column headers and computed summary to DeepSeek. CSV rows stay in the process. The sample code accepts up to 16,384 characters, 200 rows and 12 columns. It rejects duplicate headers, uneven rows, nonnumeric entries in the chosen column, nonfinite numbers and all-empty numeric columns. Empty cells do not contribute to the mean.

## Design and learning history

The original exercise wrapped one chat completion in a FastAPI route and injected the SDK client so its behavior could be tested offline. The 16 original route cases remain in `test_app.py`, with English fixtures. This release extends that code with a single registered tool and eight regression cases. The second provider message includes the original function-call ID and its computed result. Unknown functions or malformed arguments stop the flow. Live configuration allows one SDK retry per completion with a 15-second HTTP timeout. `/analyze` uses two completions. Timeouts apply per attempt and do not cap end-to-end latency.

The application logs route, status, elapsed time and request ID. Validation failures, upstream errors, rate limits and timeouts have separate HTTP responses. The tests exercise protocol handling and local statistics. No live-model answer quality, deployment traffic or latency benchmark is claimed.

## Docker

```sh
docker build -t deepseek-qa .
docker run --rm -p 127.0.0.1:8000:8000 -e DEEPSEEK_API_KEY -e DEEPSEEK_MODEL deepseek-qa
```

## References and license

[DeepSeek Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/) · [DeepSeek tool calls](https://api-docs.deepseek.com/guides/tool_calls/) · [MIT license](LICENSE)
