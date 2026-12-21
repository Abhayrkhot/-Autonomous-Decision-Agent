# Sourced by job scripts after env.sh and serve.sh: PostgreSQL 17 + pgvector from an
# Apptainer image, with its data directory on node-local /tmp. Sets DSN.
#   start_postgres     initdb, start, create database `agent`; stopped on exit
# PostgreSQL runs in the foreground of a long-lived `apptainer exec`: with `pg_ctl start`
# it would daemonize, Apptainer would unmount the image (squashfuse) after the command
# returned, and the server would die with SIGBUS on its next code page fault.
PGSIF=$ADA_ROOT/pgvector.sif
PGDATA=/tmp/$USER-pg-${SLURM_JOB_ID:-local}
PGPORT=$(( ADA_PORT_BASE + 5 ))
PG_PID=
pg() { apptainer exec --bind "/scratch/$USER" "$PGSIF" "$@"; }
stop_postgres() {
  if [ -n "$PG_PID" ]; then
    kill -TERM "$PG_PID" 2>/dev/null || true
    for _ in $(seq 15); do kill -0 "$PG_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL "$PG_PID" 2>/dev/null || true
  fi
  rm -rf "$PGDATA"
}
start_postgres() {
  pg initdb -D "$PGDATA" -U postgres --auth=trust >/dev/null
  pg postgres -D "$PGDATA" -p "$PGPORT" -k /tmp -c listen_addresses=127.0.0.1 \
    -c shared_buffers=2GB -c maintenance_work_mem=4GB -c max_parallel_maintenance_workers=8 \
    -c work_mem=64MB > "$ADA_ROOT/logs/pg-${SLURM_JOB_ID:-local}.log" 2>&1 &
  PG_PID=$!
  until pg pg_isready -q -h 127.0.0.1 -p "$PGPORT"; do
    kill -0 "$PG_PID" 2>/dev/null || { echo "postgres exited during startup" >&2; tail -20 "$ADA_ROOT/logs/pg-${SLURM_JOB_ID:-local}.log" >&2; return 1; }
    sleep 1
  done
  pg createdb -h 127.0.0.1 -p "$PGPORT" -U postgres agent
  pg postgres --version
  export DSN=postgresql://postgres@127.0.0.1:$PGPORT/agent
}
trap 'stop_postgres; stop_vllms' EXIT
