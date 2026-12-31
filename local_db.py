"""Create or restart a separate loopback-only PostgreSQL cluster on Windows."""

import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BIN = Path(os.environ.get("PG_BIN", "C:/Program Files/PostgreSQL/18/bin"))
cluster = ROOT / "data" / "postgres"
port = "55438"


def pg(name, *args, **kwargs):
    return subprocess.run([BIN / name, *args], check=True, text=True, **kwargs)


def start():
    if subprocess.run(
        [BIN / "pg_ctl", "-D", cluster, "status"], capture_output=True, check=False
    ).returncode:
        pg(
            "pg_ctl",
            "-D",
            cluster,
            "-l",
            cluster.parent / "postgres.log",
            "-w",
            "start",
        )


def init():
    env = ROOT / ".env"
    reader = ROOT / "sql-agent.env"
    if env.exists() or reader.exists() or cluster.exists():
        raise SystemExit(
            "Local files exist. Use local_db.py start for an initialized cluster."
        )
    cluster.parent.mkdir(exist_ok=True)
    owner_key, read_key = secrets.token_hex(24), secrets.token_hex(24)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=cluster.parent, delete=False
    ) as file:
        file.write(owner_key + "\n")
    try:
        pg(
            "initdb",
            "-D",
            cluster,
            "-U",
            "local_admin",
            "-A",
            "scram-sha-256",
            "--encoding=UTF8",
            "--locale=C",
            "--pwfile=" + file.name,
        )
    finally:
        Path(file.name).unlink()
    with (cluster / "postgresql.conf").open("a") as file:
        file.write(f"\nlisten_addresses = '127.0.0.1'\nport = {port}\n")
    writer_key = secrets.token_hex(24)
    (cluster.parent / "admin.env").write_text(f"PGPASSWORD={owner_key}\n")
    start()
    pg(
        "psql",
        "-X",
        "-v",
        "ON_ERROR_STOP=1",
        "-h",
        "127.0.0.1",
        "-p",
        port,
        "-U",
        "local_admin",
        "-d",
        "postgres",
        env={**os.environ, "PGPASSWORD": owner_key},
        input=f"""
CREATE ROLE discharge_writer LOGIN PASSWORD '{writer_key}';
CREATE ROLE discharge_reader LOGIN PASSWORD '{read_key}';
CREATE DATABASE discharge OWNER discharge_writer;
ALTER ROLE discharge_reader SET default_transaction_read_only = on;
ALTER ROLE discharge_reader SET search_path = medical;
""",
    )
    suffix = f"@127.0.0.1:{port}/discharge"
    env.write_text(
        f"DISCHARGE_DATABASE_URL=postgresql+psycopg://discharge_writer:{writer_key}{suffix}\n"
    )
    reader.write_text(
        f'DATABASE_URL=postgresql+psycopg://discharge_reader:{read_key}{suffix}\nALLOWED_SCHEMAS=["medical"]\n'
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["init"]:
        init()
    elif sys.argv[1:] == ["start"]:
        start()
    elif sys.argv[1:] == ["stop"]:
        pg("pg_ctl", "-D", cluster, "-w", "stop")
    else:
        raise SystemExit("Use local_db.py init | start | stop")
