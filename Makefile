.PHONY: docker-up docker-down

docker-up:
	@echo "Starting docker..."
	docker compose -f infra/docker-compose.infra.yaml up -d

docker-down:
	@echo "Stopping docker..."
	docker compose -f infra/docker-compose.infra.yaml down

docker-rm:
	@echo "Removing docker..."
	docker compose -f infra/docker-compose.infra.yaml down -v

# reranking:
# 	cd services/reranking && uvicorn src.reranking.main:app --reload --port 8002 --host [IP_ADDRESS]
