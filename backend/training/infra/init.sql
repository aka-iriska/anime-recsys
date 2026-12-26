-- создаём базу mlflow и роль tracker
\set password `cat /run/secrets/tracker_password`

CREATE ROLE tracker LOGIN PASSWORD :'password'
NOSUPERUSER
NOCREATEDB
NOCREATEROLE;

CREATE DATABASE mlflow OWNER tracker;

REVOKE ALL ON DATABASE mlflow FROM PUBLIC;
