-- Runs once on first start of the postgres container.
-- The default database (modelwatch) is created by POSTGRES_DB;
-- MLflow gets its own database on the same server.
CREATE DATABASE mlflow;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO modelwatch;
