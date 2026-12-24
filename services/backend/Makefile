include .env

.PHONY: run migrate-up migrate-down

DOCKER_POSTGRES_SERVICE_NAME = postgres
DOCKER_NETWORK_NAME          = $(SERVICE_NAME)-network
MIGRATE_CMD                  := docker run --rm -v  $(shell pwd)/internals/db/migrations:/migrations --network $(DOCKER_NETWORK_NAME) migrate/migrate:v4.20.1
DB_DSN                       := postgres://$(DB_USER):$(DB_PASSWORD)@$(DOCKER_POSTGRES_SERVICE_NAME):$(DB_PORT)/$(DB_NAME)?sslmode=$(SSL_MODE)
MAIN                         := cmd/server/main.go
DOCKER_COMPOSE_INFRA_PATH    := ../../infra/docker-compose.infra.yaml
SQLC_FILE                    := internals/db/sqlc.yaml
SQLC                         := $(shell command -v sqlc 2>/dev/null)

run:
	@echo "Starting the server ..."
	@go run $(MAIN)

# ----------------DATABASE----------------

db-init:
	@echo "Initializing database ..."
	$(MAKE) migrate-up
	@echo "Database initialized successfully ..."

migrate-up:
	@echo "Running migrations ..."
	@$(MIGRATE_CMD) -path=/migrations -database "$(DB_DSN)" up
	@echo "Migration applied successfully"

migrate-down:
	@echo "Rolling back migrations..."
	@$(MIGRATE_CMD) -path=/migrations -database "$(DB_DSN)" down 1
	@echo "Migration rolled back successfully"

# Full database reset (drops DB)
reset-db:
	@echo "Resetting entire database (all schemas)..."
	@echo "Terminating active connections..."
	docker compose -f $(DOCKER_COMPOSE_INFRA_PATH) --env-file .env exec -T ${DOCKER_POSTGRES_SERVICE_NAME} psql -U postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '${DB_NAME}' AND pid <> pg_backend_pid();"
	docker compose -f $(DOCKER_COMPOSE_INFRA_PATH) --env-file .env exec -T ${DOCKER_POSTGRES_SERVICE_NAME} psql -U postgres -c "DROP DATABASE IF EXISTS \"${DB_NAME}\";"
	docker compose -f $(DOCKER_COMPOSE_INFRA_PATH) --env-file .env exec -T ${DOCKER_POSTGRES_SERVICE_NAME} psql -U postgres -c "CREATE DATABASE \"${DB_NAME}\";"
	$(MAKE) db-init
	@echo "Full database reset complete."

# backward compatible alias
db-reset: reset-db

sqlc:
	@echo "Generating sqlc queries..."
	@if [ -n "$(SQLC)" ]; then \
	  $(SQLC) generate -f ${SQLC_FILE}; \
	else \
	  go run github.com/sqlc-dev/sqlc/cmd/sqlc@v1.31.1 generate -f ${SQLC_FILE}; \
	fi
	@echo "SQLC queries generated!"
