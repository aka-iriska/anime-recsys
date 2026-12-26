SELECT 'CREATE ROLE dataset_loader LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE'
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'dataset_loader')
\gexec

SELECT 'CREATE DATABASE shikimori OWNER dataset_loader'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'shikimori')
\gexec

REVOKE ALL ON DATABASE shikimori FROM PUBLIC;
